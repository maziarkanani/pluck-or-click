import numpy as np
import pytest
import torch
from scipy.io import wavfile

from pluckcheck import RATE
from pluckcheck.data import example, inject, read_wav
from pluckcheck.model import Detector
from pluckcheck.train import cache, loss


def test_paired_conditions_and_split_isolation():
    dry = example("test", 1, 500, "clean")
    tick = example("test", 1, 500, "tick")
    soft = example("test", 1, 500, "lowpass")
    assert np.array_equal(tick.samples, soft.samples)
    assert np.array_equal(tick.levels, soft.levels)
    assert np.array_equal(tick.audio, example("test", 1, 500).audio)
    assert not np.array_equal(dry.audio, example("calibration", 1, 500, "clean").audio)
    assert not np.array_equal(tick.audio, soft.audio)
    for i, db in zip(soft.samples, soft.levels, strict=True):
        rms = np.sqrt(np.mean(dry.audio[i - 320 : i + 320] ** 2))
        np.testing.assert_allclose(
            abs(soft.audio[i] - dry.audio[i]) / rms, 10 ** (db / 20), rtol=1e-5
        )


def test_probe_skips_silence_and_leaves_source_alone():
    signal = np.zeros(RATE, dtype=np.float32)
    assert not len(inject(signal, np.random.default_rng(123), skip_quiet=True).samples)
    signal.fill(0.1)
    injected = inject(signal, np.random.default_rng(123))
    assert len(injected.samples) == 5
    assert (signal == 0.1).all()


def test_stereo_pcm_downmix_and_resample(tmp_path):
    path = tmp_path / "stereo.wav"
    stereo = np.tile(np.array([32767, -32767], dtype=np.int16), (44100, 1))
    wavfile.write(path, 44100, stereo)
    x = read_wav(path)
    assert x.shape == (RATE,) and x.dtype == np.float32
    assert np.max(abs(x)) == 0


def test_reject_invalid_pcm(tmp_path):
    path = tmp_path / "nan.wav"
    wavfile.write(path, RATE, np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError):
        read_wav(path)


def test_training_reaches_both_heads():
    model = Detector()
    x, y = cache(model, "train", 4, 128)
    objective = loss(model, x, y)
    assert torch.isfinite(objective)
    objective.backward()
    for parameter in model.parameters():
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().max() > 0
