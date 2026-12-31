"""Measure single-stream CPU cost, including buffering and marker generation."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from . import HOP, RATE
from .data import example
from .stream import DEFAULT, Stream, load_model, thresholds


def measure(model, cutoff, audio, size, repeats):
    stream = Stream(model, cutoff)
    blocks = audio[: len(audio) // size * size].reshape(-1, size)
    for i in range(100):
        stream.push(blocks[i % len(blocks)])
    elapsed = []
    for _ in range(repeats):
        stream.reset()
        for block in blocks:
            start = perf_counter_ns()
            stream.push(block)
            elapsed.append(perf_counter_ns() - start)
    ms = np.array(elapsed) * 1e-6
    deadline = size * 1000 / RATE
    return dict(
        block_ms=deadline,
        calls=len(ms),
        p50_ms=round(np.percentile(ms, 50), 4),
        p95_ms=round(np.percentile(ms, 95), 4),
        p99_ms=round(np.percentile(ms, 99), 4),
        rtf=round(ms.mean() / deadline, 5),
        overruns=int((ms > deadline).sum()),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--export", type=Path, help="Save a scripted streaming module")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model(args.model)
    cutoff = thresholds(args.model)["wait"]
    audio = example("development", 5, 5 * RATE // HOP).audio
    scripted = torch.jit.script(model)
    if args.export:
        scripted.save(str(args.export))
        scripted = torch.jit.load(str(args.export)).eval()
    x = torch.from_numpy(audio[: 10 * HOP])[None, :]
    torch.testing.assert_close(
        scripted(x, scripted.initial_state(1)), model(x, model.initial_state(1))
    )
    report = dict(
        machine=platform.machine(),
        system=platform.system(),
        python=platform.python_version(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        parameters=sum(p.numel() for p in model.parameters()),
    )
    for name, engine in (("eager", model), ("scripted", scripted)):
        report[name] = [measure(engine, cutoff, audio, HOP * k, args.repeats) for k in (1, 5, 10)]
    print(json.dumps(report, indent=2))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
