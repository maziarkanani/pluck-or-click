import numpy as np
import pytest

from pluckcheck import RATE
from pluckcheck.data import example
from pluckcheck.evaluate import synthetic
from pluckcheck.metrics import Trial, calibrate, crest, match, recall_lift
from pluckcheck.stream import load_model, scores, triggers


def test_one_to_one_matching_including_tolerance_endpoints():
    assert match([100, 140], [120], 20).tolist() == [True, False]
    assert match([100, 140], [80, 90, 160, 161], 20).tolist() == [True, True]
    assert not match([100], [79, 121], 20).any()


def test_holdoff_spans_callbacks():
    assert list(triggers(np.ones(12), 0.8)) == [0, 5, 10]
    assert list(triggers(np.ones(4), 0.8, start=9, last=7)) == [12]


def test_calibration_ties_and_reject_leakage():
    values = np.array([0.3, 0.9, 0.9, 0.95], dtype=np.float32)
    t = Trial(RATE * 60, np.array([]), np.array([]), {"now": values})
    cutoff = calibrate([t], "now", 2)
    assert (values >= cutoff).sum() == 1
    t.samples = np.array([10])
    with pytest.raises(ValueError):
        calibrate([t], "now", 2)


def test_batched_benchmark_matches_stream_scores():
    model = load_model()
    dry, _ = synthetic(model, "test", "clean", 2)
    pcm = example("test", 0, 500, "clean").audio
    for mode, v in scores(model, pcm, block=11).items():
        np.testing.assert_allclose(dry.scores[mode], v, atol=2e-5)
    assert np.isfinite(crest(np.zeros(9, dtype=np.float32))).all()


def test_bootstrap_keeps_methods_paired():
    t = Trial(RATE, np.array([16]), np.array([0]), {"now": np.zeros(2), "wait": np.ones(2)})
    result = recall_lift([t, t], {"now": 0.5, "wait": 0.5}, "now")
    assert result == {"difference": 1.0, "ci95": [1.0, 1.0]}
