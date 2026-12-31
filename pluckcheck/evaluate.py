"""Choose thresholds on independent dry clips and compare event-level results."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import HOP, RATE
from .data import SEEDS, Clip, example, inject, read_wav
from .metrics import Trial, calibrate, evaluate, recall_lift
from .stream import DEFAULT, MODES, load_model, scores

METHODS = ("crest", *MODES)


@torch.inference_mode()
def synthetic(model, split: str, kind: str, count: int) -> list[Trial]:
    trials = []
    for first in range(0, count, 32):
        batch = [example(split, i, RATE // HOP, kind) for i in range(first, min(first + 32, count))]
        x = torch.from_numpy(np.stack([c.audio for c in batch]))
        x = torch.cat((x, x[:, -1:].expand(-1, HOP)), 1)
        logits, _ = model(x, model.initial_state(len(batch)))
        probs = logits.sigmoid().numpy()
        for row, clip in enumerate(batch):
            values = {"now": probs[row, :-1, 0], "wait": probs[row, 1:, 1]}
            trials.append(Trial.from_clip(clip, values))
    return trials


def probe(model, path):
    pcm = read_wav(path)
    clean = Clip(pcm, np.array([], dtype=int), np.array([], dtype=int))
    yield "original", [Trial.from_clip(clean, scores(model, pcm))]
    for kind in ("tick", "lowpass"):
        x = inject(pcm, np.random.default_rng(SEEDS["probe"]), kind, spacing=0.5, skip_quiet=True)
        yield kind, [Trial.from_clip(x, scores(model, x.audio))]


def compare(trials, cutoffs):
    return {mode: evaluate(trials, mode, cutoffs[mode]) for mode in METHODS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--probe", type=Path, help="Evaluate a WAV locally, using frozen thresholds"
    )
    parser.add_argument(
        "--calibrate", action="store_true", help="Write new thresholds in the run directory"
    )
    parser.add_argument(
        "--budget", type=float, default=1.0, help="Calibration crossings per minute"
    )
    parser.add_argument("--count", type=int, default=300, help="Seconds per synthetic condition")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.model)
    threshold_file = args.model / "thresholds.json"
    if args.calibrate:
        if args.probe or args.model.resolve() == DEFAULT.resolve():
            parser.error("Use --calibrate with a training run and without --probe")
        dry = synthetic(model, "calibration", "clean", args.count)
        cutoffs = {m: calibrate(dry, m, args.budget) for m in METHODS}
        threshold_file.write_text(json.dumps(cutoffs, indent=2) + "\n")
    cutoffs = json.loads(threshold_file.read_text())
    report = {"thresholds": cutoffs}
    if args.probe:
        datasets = probe(model, args.probe)
    else:
        datasets = (
            (kind, synthetic(model, "test", kind, args.count))
            for kind in ("clean", "tick", "lowpass")
        )
    for name, trials in datasets:
        report[name] = compare(trials, cutoffs)
        if len(trials) > 1 and name != "clean":
            report[name]["wait_minus"] = {
                ref: recall_lift(trials, cutoffs, ref) for ref in ("crest", "now")
            }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
