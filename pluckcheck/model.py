"""State consists of two samples for the differentiator and one GRU vector."""

import torch
from torch import Tensor, nn

from . import HOP

State = tuple[Tensor, Tensor]


class FrontEnd(nn.Module):
    hop: int

    def __init__(self):
        super().__init__()
        self.hop = HOP

    def forward(self, audio: Tensor, tail: Tensor) -> tuple[Tensor, Tensor]:
        # Take differences before blocking. Otherwise a step at a block boundary
        # disappears from the two channels that are most sensitive to clicks.
        joined = torch.cat((tail, audio), dim=1)
        d1 = joined[:, 1:] - joined[:, :-1]
        d2 = d1[:, 1:] - d1[:, :-1]
        bands = torch.stack((audio, d1[:, 1:], d2), dim=2)
        x = bands.reshape(audio.size(0), -1, self.hop, 3).abs()
        power = x.square()
        rms = (power.mean(2) + 1e-10).sqrt()
        peak = x.amax(2)
        early = power[:, :, : self.hop // 2, :].mean(2)
        # Contrast between the largest three samples and the remaining 29.
        # Log compression keeps abrupt starts after silence in range.
        highs = x.topk(3, dim=2).values
        rest = (power.sum(2) - highs.square().sum(2)).clamp_min(0.0)
        floor = (rest / (self.hop - 3) + 1e-9).sqrt()
        contrast = (1.0 + peak / floor).log() - 1.4
        quarter = power[:, :, :, 2].reshape(audio.size(0), -1, 4, self.hop // 4).mean(3)
        features = torch.cat(
            (
                0.5 * rms.log() + 3.0,
                peak / rms - 2.0,
                4.0 * (x.mean(2) / rms - 0.75),
                early / rms.square() - 1.0,
                contrast,
                quarter / rms[:, :, 2:3].square() - 1.0,
                (rms[:, :, 1:] / rms[:, :, :-1].clamp_min(1e-5)).log().clamp(-5.0, 3.0),
            ),
            dim=2,
        )
        return features, joined[:, -2:].clone()


class Detector(nn.Module):
    """Outputs at frame t refer to t (now) and t-1 (wait)."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.front = FrontEnd()
        self.gru = nn.GRU(21, width, batch_first=True)
        self.now = nn.Linear(width, 1)
        self.wait = nn.Sequential(nn.Linear(width + 21, 24), nn.SiLU(), nn.Linear(24, 1))

    @torch.jit.export
    def initial_state(self, batch: int) -> State:
        w = self.now.weight
        return w.new_zeros((batch, 2)), w.new_zeros((1, batch, w.size(1)))

    def classify(self, features: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
        h, updated = self.gru(features, memory)
        previous = torch.cat((memory.transpose(0, 1), h[:, :-1]), dim=1)
        wait = self.wait(torch.cat((previous, features), dim=2))
        return torch.cat((self.now(h), wait), dim=2), updated

    def forward(self, audio: Tensor, state: State) -> tuple[Tensor, State]:
        x, tail = self.front(audio, state[0])
        logits, memory = self.classify(x, state[1])
        return logits, (tail, memory)
