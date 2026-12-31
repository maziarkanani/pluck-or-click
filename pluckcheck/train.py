"""Fit both decision times on identical data. Keep the lowest validation loss."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import HOP
from .data import SEEDS, example
from .model import Detector


@torch.no_grad()
def cache(model, split, count, frames):
    """The signal front end is fixed. Cache its output instead of the PCM."""
    chunks, labels = [], []
    for first in range(0, count, 32):
        batch = [example(split, i, frames) for i in range(first, min(first + 32, count))]
        y = torch.zeros(len(batch), frames)
        for row, clip in enumerate(batch):
            y[row, clip.samples // HOP] = 1.0
        audio = torch.from_numpy(np.stack([c.audio for c in batch]))
        x, _ = model.front(audio, torch.zeros(len(batch), 2))
        chunks.append(x)
        labels.append(y)
    return torch.cat(chunks), torch.cat(labels)


def loss(model, x, y):
    logits, _ = model.classify(x, model.initial_state(len(y))[1])
    # The first delayed prediction refers to a nonexistent preceding frame.
    aligned = torch.stack((logits[:, :-1, 0], logits[:, 1:, 1]), dim=2)
    target = y[:, :-1, None].expand_as(aligned)
    return F.binary_cross_entropy_with_logits(aligned, target, pos_weight=y.new_tensor(20.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--clips", type=int, default=3072)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--validation-clips", type=int, default=192)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    model = Detector()
    config = {**vars(args), "torch": torch.__version__, "numpy": np.__version__, "seeds": SEEDS}
    del config["run"]
    (args.run / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    print("Rendering training and validation clips", flush=True)
    train_x, train_y = cache(model, "train", args.clips, args.frames)
    val_x, val_y = cache(model, "validation", args.validation_clips, args.frames)
    model.to(args.device)
    val_x, val_y = val_x.to(args.device), val_y.to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0005)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        total = 0.0
        model.train()
        for ids in torch.randperm(args.clips).split(args.batch):
            opt.zero_grad(set_to_none=True)
            objective = loss(model, train_x[ids].to(args.device), train_y[ids].to(args.device))
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += objective.item() * len(ids)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            validation = loss(model, val_x, val_y).item()
        if validation < best:
            best = validation
            np.savez_compressed(
                args.run / "weights.npz",
                **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
            )
        row = dict(
            epoch=epoch,
            train=total / args.clips,
            validation=validation,
            seconds=round(time.perf_counter() - start, 3),
        )
        print(json.dumps(row), flush=True)
        with (args.run / "history.jsonl").open("a") as out:
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
