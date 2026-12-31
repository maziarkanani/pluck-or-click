"""One detector per process, one Stream per independent recording."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import HOP, RATE
from .model import Detector

DEFAULT = Path(__file__).with_name("weights")
MODES = ("now", "wait")
HOLDOFF = 5  # frames, counted from the last emitted marker


def load_model(directory: Path = DEFAULT) -> Detector:
    model = Detector()
    with np.load(directory / "weights.npz", allow_pickle=False) as arrays:
        model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in arrays})
    return model.eval()


def thresholds(directory: Path = DEFAULT) -> dict[str, float]:
    return json.loads((directory / "thresholds.json").read_text())


def triggers(values, threshold, start=0, last=-HOLDOFF):
    """Causal first crossing, without looking ahead for a better peak."""
    for offset in np.flatnonzero(values >= threshold):
        index = start + int(offset)
        if index >= 0 and index - last >= HOLDOFF:
            yield index
            last = index


def pad_end(audio: np.ndarray, wait: bool) -> np.ndarray:
    # Repeating the last sample avoids a spurious step down to zero at EOF.
    return np.pad(audio, (0, -len(audio) % HOP + HOP * int(wait)), mode="edge")


@torch.inference_mode()
def scores(model, audio: np.ndarray, block: int = 1024) -> dict[str, np.ndarray]:
    """Offline reference. Each row is indexed by the frame being labelled."""
    state = model.initial_state(1)
    parts = []
    x = torch.from_numpy(pad_end(audio, wait=True))[None, :]
    for pcm in x.split(block * HOP, dim=1):
        logits, state = model(pcm, state)
        parts.append(logits[0].sigmoid().numpy())
    raw = np.concatenate(parts)
    return {"now": raw[:-1, 0], "wait": raw[1:, 1]}


@dataclass(frozen=True)
class Marker:
    sample: int
    score: float

    @property
    def seconds(self) -> float:
        return self.sample / RATE


class Stream:
    """Accept mono float PCM at 16 kHz, including irregular callback sizes."""

    def __init__(self, model, threshold: float, mode: str = "wait"):
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.model = model
        self.mode = mode
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.state = self.model.initial_state(1)
        self.pending = np.empty(0, dtype=np.float32)
        self.frames = 0
        self.last = -HOLDOFF
        self.edge = None
        self.closed = False

    def push(self, audio: np.ndarray) -> list[Marker]:
        if self.closed:
            raise RuntimeError("Stream finished. Call reset() before reuse.")
        x = np.asarray(audio, dtype=np.float32)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("Expected finite mono samples")
        if not len(x):
            return []
        self.edge = x[-1]
        if len(self.pending):
            x = np.concatenate((self.pending, x))
        n = len(x) // HOP * HOP
        self.pending = x[n:].copy()
        return self._run(x[:n]) if n else []

    def finish(self) -> list[Marker]:
        if self.closed or self.edge is None:
            self.closed = True
            return []
        self.closed = True
        extra = (-len(self.pending)) % HOP + HOP * int(self.mode == "wait")
        if extra == 0:
            return []
        x = np.pad(self.pending, (0, extra), constant_values=self.edge)
        end = self.frames * HOP + len(self.pending) - 1
        return [Marker(min(m.sample, end), m.score) for m in self._run(x)]

    @torch.inference_mode()
    def _run(self, x: np.ndarray) -> list[Marker]:
        pcm = torch.from_numpy(np.ascontiguousarray(x))[None, :]
        logits, self.state = self.model(pcm, self.state)
        start = self.frames - int(self.mode == "wait")
        self.frames += len(x) // HOP
        values = logits[0, :, int(self.mode == "wait")].sigmoid().numpy()
        markers = []
        for i in triggers(values, self.threshold, start, self.last):
            markers.append(Marker(i * HOP + HOP // 2, float(values[i - start])))
            self.last = i
        return markers
