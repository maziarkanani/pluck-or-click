"""Write time markers for possible digital clicks. Never modify the source WAV."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from . import RATE
from .data import demo, read_wav
from .stream import DEFAULT, MODES, Stream, load_model, thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("wav", nargs="?", type=Path)
    source.add_argument("--demo", action="store_true", help="Run on an in-memory test signal")
    parser.add_argument("--model", default=DEFAULT, type=Path)
    parser.add_argument("--mode", choices=MODES, default="wait")
    parser.add_argument("--threshold", type=float, help="Override the saved decision threshold")
    parser.add_argument("--labels", type=Path, help="New Audacity label track (.txt)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.demo:
        clip = demo()
        audio = clip.audio
        print("Injected (s)", np.round(clip.samples / RATE, 4), file=sys.stderr)
    else:
        audio = read_wav(args.wav)
    cutoff = args.threshold if args.threshold is not None else thresholds(args.model)[args.mode]
    stream = Stream(load_model(args.model), cutoff, args.mode)
    events = []
    for offset in range(0, len(audio), 1600):
        events.extend(stream.push(audio[offset : offset + 1600]))
    events.extend(stream.finish())
    print("seconds,score")
    for event in events:
        print(f"{event.seconds:.6f},{event.score:.8f}")
    if args.labels:
        with args.labels.open("x", encoding="utf-8") as track:
            for event in events:
                start = max(event.seconds - 0.003, 0)
                end = min(event.seconds + 0.003, len(audio) / RATE)
                print(f"{start:.6f}\t{end:.6f}\tclick? {event.score:.6f}", file=track)


if __name__ == "__main__":
    main()
