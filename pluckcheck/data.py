"""Deterministic acoustic probes and sample-accurate digital fault injection."""

import warnings
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from numpy.random import Generator
from scipy.io import wavfile
from scipy.signal import lfilter, resample_poly

from . import HOP, RATE

SEEDS = {
    "train": 101,
    "validation": 211,
    "calibration": 223,
    "development": 307,
    "test": 359,
    "probe": 401,
}
LEVELS = (-6, 0, 6, 12)


@dataclass
class Clip:
    audio: np.ndarray
    samples: np.ndarray
    levels: np.ndarray


def read_wav(path: Path) -> np.ndarray:
    """Decode PCM/float WAV, mix down in float, then resample the whole file."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Chunk .non-data.", wavfile.WavFileWarning)
        sr, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128) / 128
    elif x.dtype.kind == "i":
        x = x.astype(np.float32) / float(-np.iinfo(x.dtype).min)
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite, non-empty audio")
    if sr != RATE:
        factor = gcd(sr, RATE)
        x = resample_poly(x, RATE // factor, sr // factor)
    return np.ascontiguousarray(x, dtype=np.float32)


def excitation(rng: Generator, n: int, bright: bool = False) -> np.ndarray:
    """A decaying resonator plus a short, noisy pick attack."""
    f = rng.uniform(85, 880)
    k = np.arange(1, min(22, int(7300 / f)) + 1)
    harmonics = f * k * np.sqrt(1 + rng.uniform(0, 4e-5) * k**2)
    amplitude = k ** -rng.uniform(0.4, 1.8) * np.sin(k * rng.uniform(0.15, 1.5))
    t = np.arange(n) / RATE
    phase = 2 * np.pi * t[:, None] * harmonics + rng.uniform(-0.2, 0.2, len(k))
    body = np.sin(phase) @ amplitude
    body *= np.exp(-t / rng.uniform(0.025, 0.32))
    pick = rng.standard_normal(n) * np.exp(-t / rng.uniform(0.0015, 0.017))
    wave = body + pick * rng.uniform(0.04, 1.6 if bright else 0.75)
    wave *= 1 - np.exp(-t / rng.uniform(0.00005, 0.0018))
    # Truncating a resonator mid-cycle creates a digital step in a negative.
    fade = min(192, len(wave) // 2)
    if fade:
        wave[-fade:] *= np.linspace(1, 0, fade)
    return wave / max(np.abs(wave).max(), 1e-5)


def background(rng: Generator, n: int, bright: bool = False) -> np.ndarray:
    """Superpose independent acoustic attacks, early reflections and mic noise."""
    x = np.zeros(n + 2048)
    for start in rng.integers(0, len(x) - 16, 2 + rng.poisson(5 * n / RATE)):
        length = min(len(x) - start, 5600)
        x[start : start + length] += excitation(rng, length, bright) * rng.uniform(0.1, 1)
    x = x[-n:]
    for delay in rng.integers(111, 1300, 3):
        x[delay:] += rng.uniform(-0.3, 0.3) * x[:-delay]
    pole = rng.uniform(0.0, 0.94)
    x = lfilter([1 - pole], [1, -pole], x)
    if rng.random() < 0.25:
        x = np.tanh(rng.uniform(2, 8) * x)
    x += rng.normal(0, 10 ** rng.uniform(-4.5, -1.6), n)
    return (x * (10 ** rng.uniform(-1.6, -0.25) / np.abs(x).max())).astype(np.float32)


def waveform(rng: Generator, kind: str) -> np.ndarray:
    """Peak-normalised click shapes. The low-pass pulse is held out of training."""
    if kind == "lowpass":
        x = np.sinc(rng.uniform(0.28, 0.6) * np.arange(-5, 6)) * np.hanning(11)
    elif kind == "rounded":
        x = np.hanning(rng.integers(5, 11))[1:-1]
        x /= np.max(x)
    elif kind == "tick":
        width = rng.integers(1, 6)
        x = np.ones(width)
        if width > 1 and rng.random() < 0.6:
            x[1:] = rng.uniform(-1, 0.8, width - 1)
    else:
        raise ValueError(f"Unknown fault: {kind}")
    return x * rng.choice([-1, 1])


def inject(
    clean: np.ndarray,
    rng: Generator,
    kind: str = "tick",
    spacing: float = 0.2,
    skip_quiet: bool = False,
) -> Clip:
    """One randomised position per interval. Measure level on the dry signal."""
    span = int(spacing * RATE)
    radius = RATE // 50
    if span < 2 * radius + 1:
        raise ValueError("Intervals must exceed 40 ms")
    # Keep event positions and levels paired across pulse shapes.
    shape_rng = np.random.default_rng(rng.integers(2**32))
    noisy = clean.copy()
    samples, levels = [], []
    for left in range(0, len(clean) - 2 * radius, span):
        end = min(left + span, len(clean))
        i = rng.integers(left + radius, end - radius)
        rms = float(np.sqrt(np.mean(clean[i - radius : i + radius] ** 2)))
        if skip_quiet and rms < 1e-3:
            continue
        level = int(rng.choice(LEVELS))
        shape = kind
        if kind == "mixed":
            shape = "rounded" if shape_rng.random() < 0.25 else "tick"
        glitch = waveform(shape_rng, shape)
        start = i - int(np.argmax(np.abs(glitch)))
        noisy[start : start + len(glitch)] += rms * 10 ** (level / 20) * glitch
        samples.append(i)
        levels.append(level)
    return Clip(noisy, np.asarray(samples, dtype=int), np.asarray(levels, dtype=int))


def example(split: str, index: int, frames: int, kind: str = "tick") -> Clip:
    # Paired comparisons must use the same background even if the fault changes.
    seed = np.random.SeedSequence([SEEDS[split], index])
    a, b = [np.random.default_rng(s) for s in seed.spawn(2)]
    clean = background(a, frames * HOP, bright=split in ("test", "development"))
    if kind == "clean" or (split == "train" and b.random() < 0.15):
        return Clip(clean, np.array([], dtype=int), np.array([], dtype=int))
    return inject(
        clean,
        b,
        "mixed" if split in ("train", "validation") else kind,
        spacing=0.124 if split == "train" else 0.25,
    )


def demo() -> Clip:
    """Three pick attacks, two sharp ticks and a much softer one."""
    rng = np.random.default_rng(59)
    pcm = rng.normal(0, 0.00015, RATE).astype(np.float32)
    for start in (1600, 7000, 11500):
        n = min(4800, RATE - start)
        pcm[start : start + n] += excitation(rng, n) * 0.27
    locations = np.array([3125, 8087, 13609])
    levels = np.array([12, -6, 12])
    for i, db in zip(locations, levels, strict=True):
        rms = np.sqrt(np.mean(pcm[i - 320 : i + 320] ** 2))
        pcm[i] += rms * 10 ** (db / 20)
    return Clip(pcm, locations, levels)
