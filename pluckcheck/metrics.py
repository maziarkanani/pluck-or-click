"""Event scoring, with one marker allowed per reference click."""

from dataclasses import dataclass

import numpy as np

from . import HOP, RATE
from .data import LEVELS, Clip
from .stream import pad_end, triggers

TOLERANCE = HOP + HOP // 2  # 3 ms, in samples


def crest(audio: np.ndarray) -> np.ndarray:
    """Second-difference peak vs local noise, with the same delay as 'wait'."""
    x = np.pad(pad_end(audio, wait=True), (2, 0))
    d2 = np.diff(x, n=2).reshape(-1, HOP)
    energy = np.sort(d2**2, axis=1)
    # A single-sample impulse occupies three samples after two differences.
    trimmed = energy[:-1, :-3].mean(axis=1)
    frame_power = energy.mean(axis=1)
    before = np.r_[np.float32(0), frame_power[:-2]]
    after = frame_power[1:]
    return np.sqrt(energy[:-1, -1] / ((before + trimmed + after) / 3 + 1e-9))


@dataclass
class Trial:
    n: int
    samples: np.ndarray
    levels: np.ndarray
    scores: dict[str, np.ndarray]

    @classmethod
    def from_clip(cls, clip: Clip, scores):
        return cls(
            len(clip.audio), clip.samples, clip.levels, {"crest": crest(clip.audio), **scores}
        )


def match(samples, markers, tolerance=TOLERANCE):
    """Match two sorted lists within a symmetric collar, without reuse."""
    hit = np.zeros(len(samples), dtype=bool)
    i = 0
    for marker in markers:
        while i < len(samples) and samples[i] < marker - tolerance:
            i += 1
        if i < len(samples) and samples[i] <= marker + tolerance:
            hit[i] = True
            i += 1
    return hit


def calibrate(clean: list[Trial], mode: str, budget: float) -> float:
    """Bound clean validation crossings/min before holdoff, including ties."""
    if not clean or any(len(trial.samples) for trial in clean):
        raise ValueError("Calibration requires unmodified clips")
    minutes = sum(t.n for t in clean) / (60 * RATE)
    values = np.concatenate([t.scores[mode] for t in clean])
    k = int(budget * minutes)
    if not 0 <= k < len(values):
        raise ValueError("Invalid budget")
    boundary = np.partition(values, len(values) - 1 - k)[-1 - k]
    return float(np.nextafter(boundary, np.float32(np.inf)))


def score_events(trial, mode, threshold):
    frames = list(triggers(trial.scores[mode], threshold))
    markers = np.array(frames, dtype=int) * HOP + HOP // 2
    return match(trial.samples, markers), len(frames)


def recall_lift(trials, cutoffs, reference, repeats=2000):
    """Paired bootstrap over clips, keeping clicks from one scene together."""
    if len(trials) < 2:
        raise ValueError("Need independent clips to bootstrap")
    counts = np.asarray([len(t.samples) for t in trials])
    delta = np.asarray(
        [
            score_events(t, "wait", cutoffs["wait"])[0].sum()
            - score_events(t, reference, cutoffs[reference])[0].sum()
            for t in trials
        ]
    )
    ids = np.random.default_rng(42).integers(len(trials), size=(repeats, len(trials)))
    draws = delta[ids].sum(1) / counts[ids].sum(1)
    return {
        "difference": round(float(delta.sum() / counts.sum()), 4),
        "ci95": np.quantile(draws, [0.025, 0.975]).round(4).tolist(),
    }


def evaluate(trials: list[Trial], mode: str, threshold: float) -> dict:
    levels, matches, predicted, duration = [], [], 0, 0
    for trial in trials:
        hits, n_markers = score_events(trial, mode, threshold)
        matches.append(hits)
        levels.append(trial.levels)
        predicted += n_markers
        duration += trial.n / RATE
    hit = np.concatenate(matches)
    db = np.concatenate(levels)
    tp = int(hit.sum())
    summary = {
        "seconds": round(duration, 3),
        "markers": predicted,
        "markers_per_min": round(predicted * 60 / duration, 3),
    }
    if not len(hit):
        return summary
    summary.update(
        injected=len(hit),
        matched=tp,
        precision=round(tp / max(1, predicted), 4),
        recall=round(tp / len(hit), 4),
        f1=round(2 * tp / (len(hit) + predicted), 4),
        by_level={
            str(level): {"n": int((db == level).sum()), "matched": int(hit[db == level].sum())}
            for level in LEVELS
        },
    )
    return summary
