# Pluck or Click?

A fingernail hitting a setar string can produce a spike as sharp as a digital click. When reviewing a recording, the last thing I want is a marker on every note.

**Can a detector make a better decision if it waits another 2 ms?** On a held-out set of simulated plucks, waiting caught 373 of 1,200 injected ticks. The immediate detector caught 278. The extra frame also cut false alarms on clean audio from 11 to 4 in five minutes.

`pluckcheck` writes timestamps or an Audacity label track. The recording stays untouched.

## Try it

With Python 3.11 in a virtual environment, run these from the repository root.

```bash
python -m pip install .
pluckcheck --demo
pluckcheck take.wav --labels review.txt > markers.csv
```

The demo uses three simulated attacks. The supplied model marks the two loud ticks near 0.195 s and 0.851 s and misses the quiet one near 0.505 s. The [weights](pluckcheck/weights) are included. No dataset download or GPU is needed.

Import `review.txt` as a label track in Audacity. The score ranks suspicious frames. A score of 0.99 does **not** mean a 99% chance of a click. Use `--mode now` to skip the extra frame or `--threshold` to change the cutoff.

## What gets through?

Each method had a budget of one alert per minute on a separate calibration set. The test used sharper pick attacks. The two pulse shapes shared the same backgrounds, positions and levels.

| Detector | Lookahead | Sharp tick recall | Low-pass pulse recall | False alarms/min on clean audio |
| --- | ---: | ---: | ---: | ---: |
| Local crest factor | 2 ms | 14.1% | 4.0% | 0.4 |
| GRU, immediate | 0 ms | 23.2% | 6.6% | 2.2 |
| GRU, delayed | 2 ms | **31.1%** | **12.6%** | 0.8 |

![Recall by click level on 300 matched scenes. All three detectors miss most quiet pulses.](results/recall.png)

The hard case is a quiet, filtered click. At −6 dB the delayed head found just 6 of 302 low-pass pulses. This is a conservative tool for locating a few suspect spots. A pass with no markers says very little about whether a take is clean.

On [one four-minute setar take](results/setar.json), the delayed detector found 351 of 469 injected sharp ticks (74.8%) and flagged one spot on the original. This was a development check with artificial faults on a real recording. The audio is private. The [experiment notes](EXPERIMENT.md) explain how to repeat the check on another WAV.

## Streaming

The [model](pluckcheck/model.py) uses a shared 32-unit GRU and two decision heads. A stream keeps the recurrent state, the previous two samples and any unfinished 32-sample frame. Feed it mono float PCM at 16 kHz.

```python
from pluckcheck.data import demo
from pluckcheck.stream import Stream, load_model, thresholds

stream = Stream(load_model(), thresholds()["wait"])
pcm = demo().audio
markers = []
for start in range(0, len(pcm), 160):
    markers.extend(stream.push(pcm[start : start + 160]))
markers.extend(stream.finish())
print([marker.seconds for marker in markers])
```

The 6,634-parameter model took **0.29 ms p95** per 2 ms block in eager PyTorch on one Apple Silicon CPU thread. The exported graph took 0.43 ms p95. The delayed decision needs 2–4 ms of audio after a click. Larger input buffers add their own delay. The [timing run](results/cpu.json) excludes device and file I/O.

[Train, evaluate and export](EXPERIMENT.md) · [Event matching](pluckcheck/metrics.py) · [Streaming tests](tests/test_stream.py)
