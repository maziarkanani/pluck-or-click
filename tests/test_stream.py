import numpy as np
import pytest
import torch

from pluckcheck import HOP
from pluckcheck.data import demo, example
from pluckcheck.export import FrameRunner, FrameStep, export_step
from pluckcheck.stream import Stream, load_model, scores, thresholds, triggers


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return load_model()


@pytest.mark.parametrize("mode", ["now", "wait"])
@pytest.mark.parametrize("length", [0, 1, 17, 31])
def test_chunk_boundaries(model, mode, length):
    x = example("development", 7, 300).audio[: 300 * HOP - length]
    cutoff = 0.7
    reference = scores(model, x)[mode]
    indices = list(triggers(reference, cutoff))
    expected = [min(i * HOP + HOP // 2, len(x) - 1) for i in indices]
    stream = Stream(model, cutoff, mode)
    actual = []
    rng = np.random.default_rng(411)
    start = 0
    while start < len(x):
        end = start + rng.integers(1, 185)
        actual.extend(stream.push(x[start:end]))
        start = end
    actual.extend(stream.finish())
    assert [m.sample for m in actual] == expected
    np.testing.assert_allclose([m.score for m in actual], reference[indices], atol=2e-5)


def test_declared_lookahead(model):
    a = demo().audio.copy()
    b = a.copy()
    split = 97  # replace the frame containing the first injected tick
    b[split * HOP :] = 0
    left, right = scores(model, a), scores(model, b)
    for mode, delay in [("now", 0), ("wait", 1)]:
        end = split - delay
        np.testing.assert_allclose(left[mode][:end], right[mode][:end], atol=1e-6)


def test_finish_handles_subframe_and_requires_reset(model):
    stream = Stream(model, 0.0, "wait")
    assert stream.push(np.ones(7)) == []
    assert [m.sample for m in stream.finish()] == [6]
    assert not stream.finish()
    with pytest.raises(RuntimeError):
        stream.push(np.ones(3))
    stream.reset()
    assert not stream.push(np.zeros(32))
    assert [m.sample for m in stream.finish()] == [16]


def test_empty_stream_and_bad_input(model):
    stream = Stream(model, thresholds()["wait"])
    for x in (np.ones((32, 2)), [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            stream.push(x)
    assert stream.push([]) == stream.finish() == []


def test_silence_and_injected_impulses(model):
    stream = Stream(model, thresholds()["wait"])
    assert not stream.push(np.zeros(8192))
    stream.reset()
    x = demo()
    events = stream.push(x.audio) + stream.finish()
    assert len(events) == 2
    for event, target in zip(events, x.samples[[0, 2]], strict=True):
        assert abs(event.sample - target) <= HOP


def test_export_preserves_gru_state(model, tmp_path):
    step, path = export_step(model, tmp_path / "model")
    assert path.is_file()
    x = demo().audio
    reference = scores(model, x)
    restored = scores(FrameRunner(step), x, block=7)
    for mode, expected in reference.items():
        np.testing.assert_allclose(restored[mode], expected, atol=2e-5)


@torch.inference_mode()
def test_gru_cell_preserves_both_logits_and_memory(model):
    # Starting with nonzero memory catches a delayed head wired to the wrong hop.
    state = (
        torch.tensor([[0.15, -0.3]]),
        torch.linspace(-1, 1, model.gru.hidden_size).reshape(1, 1, -1),
    )
    x = torch.from_numpy(demo().audio[: 23 * HOP])[None]
    actual = FrameRunner(FrameStep(model))(x, state)
    torch.testing.assert_close(actual, model(x, state), atol=2e-5, rtol=1e-5)
