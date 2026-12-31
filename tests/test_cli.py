import sys

import numpy as np
from scipy.io import wavfile

from pluckcheck import RATE
from pluckcheck.__main__ import main
from pluckcheck.data import demo


def test_label_track_does_not_change_input(tmp_path, monkeypatch, capsys):
    source, track = tmp_path / "take.wav", tmp_path / "review.txt"
    wavfile.write(source, RATE, demo().audio)
    before = source.read_bytes()
    monkeypatch.setattr(sys, "argv", ["pluckcheck", str(source), "--labels", str(track)])
    main()
    assert before == source.read_bytes()
    csv = capsys.readouterr().out.splitlines()
    assert csv[0] == "seconds,score"
    stamps = [float(row.split(",")[0]) for row in csv[1:]]
    labels = [line.split("\t") for line in track.read_text().splitlines()]
    assert len(labels) == len(stamps) == 2
    for stamp, (left, right, _) in zip(stamps, labels, strict=True):
        assert np.isclose(stamp, (float(left) + float(right)) / 2)
