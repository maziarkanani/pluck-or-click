"""Export a single 2 ms step with both pieces of state as explicit inputs."""

from pathlib import Path

import torch
from torch import Tensor, nn

from . import HOP
from .model import WIDTH, Detector, State


class FrameStep(nn.Module):
    """Lower the one-layer sequence model to a single GRU update."""

    def __init__(self, model: Detector):
        super().__init__()
        self.front = model.front
        # A fixed hop needs no sequence packing or backend-specific weight cache.
        self.cell = nn.GRUCell(model.gru.input_size, model.gru.hidden_size)
        self.cell.load_state_dict(
            {k.removesuffix("_l0"): v for k, v in model.gru.state_dict().items()}
        )
        self.now = model.now
        self.wait = model.wait

    def forward(self, pcm: Tensor, state: State) -> tuple[Tensor, State]:
        x, tail = self.front(pcm, state[0])
        previous = state[1][0]
        updated = self.cell(x[:, 0], previous)
        delayed = self.wait(torch.cat((previous, x[:, 0]), dim=1))
        output = torch.cat((self.now(updated), delayed), dim=1)
        return output[:, None], (tail, updated[None])


def export_step(model: Detector, prefix: Path):
    """Save, reload and return a callable plus the format-specific file path."""
    frame = FrameStep(model).eval()
    version = tuple(int(s) for s in torch.__version__.split(".")[:2])
    if version >= (2, 6):
        path = prefix.with_suffix(".pt2")
        example = (torch.zeros(1, HOP), model.initial_state(1))
        program = torch.export.export(frame, example, strict=False)
        torch.export.save(program, path)
        step = torch.export.load(path).module()
    else:
        # Keep the original training environment (2.1) usable.
        path = prefix.with_suffix(".pt")
        torch.jit.script(frame).save(str(path))
        step = torch.jit.load(str(path)).eval()
    return step, path


class FrameRunner:
    """Adapt the fixed-size exported graph to Python's variable-size buffers."""

    def __init__(self, step):
        self.step = step

    def initial_state(self, batch: int):
        if batch != 1:
            raise ValueError("The exported graph handles one stream")
        return torch.zeros(1, 2), torch.zeros(1, 1, WIDTH)

    def __call__(self, pcm, state):
        parts = []
        for frame in pcm.split(HOP, dim=1):
            logits, state = self.step(frame, state)
            parts.append(logits)
        return torch.cat(parts, dim=1), state
