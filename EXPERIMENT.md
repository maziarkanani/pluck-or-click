# Measuring short recording faults

## Reproduce the run

Training and evaluation used Python 3.11.7, PyTorch 2.1.2, NumPy 1.26.4 and SciPy 1.11.4 on macOS arm64. These are the versions used for the reported numbers. Newer numerical libraries and other hardware can move scores near the cutoffs.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m pluckcheck.evaluate --output test.json
python -m pluckcheck.bench --output timing.json --export detector
```

To train from scratch, choose a fresh run directory. The first command records the seeds, hyperparameters, per-epoch losses and best weights. The second calibrates the new thresholds on dry signals before running the test.

```bash
python -m pluckcheck.train runs/first
python -m pluckcheck.evaluate --model runs/first --calibrate --output runs/first/test.json
python -m pluckcheck.bench --model runs/first --output runs/first/cpu.json --export runs/first/detector
```

The [reference run](results/config.json) used 3,072 training clips of 512 ms each, about 26 minutes in total, and 192 validation clips. The fixed front end is cached in memory. AdamW trained both heads for 30 epochs at a starting learning rate of 0.005 with cosine decay. A positive frame carries 20 times the weight of a negative. The minimum [validation loss](results/history.jsonl) occurred at epoch 19.

## From samples to decisions

At 16 kHz a 32-sample frame lasts 2 ms. The model measures the waveform and its first two differences. Each contributes five numbers for level, crest, mean absolute amplitude relative to RMS, early energy and contrast with a trimmed noise floor. Four quarter-frame energy ratios and two ratios between channels bring the input to 21 features.

The immediate head uses the current GRU output. The delayed head pairs the preceding GRU output with the current features to classify the preceding frame. That extra frame helps when a pluck starts at the end of a block and energy continues into the next one. The heads differ in capacity too, so the comparison measures two decision policies and cannot isolate the effect of delay alone.

For a non-neural control, take the largest absolute second difference in each frame. Divide it by a local RMS estimated from that frame and its two neighbours. Exclude the three largest values in the centre frame because a one-sample impulse spreads across three second differences. This control sees as far ahead as the delayed model.

## Data and scoring

The [generator](pluckcheck/data.py) combines independently excited damped partials, short noisy attacks, reflections, filtering, occasional saturation and mic noise. Each split has a distinct seed. Training includes 1–5 sample ticks and short rounded pulses. The low-pass test uses a windowed sinc pulse unseen in training. Each click level is its peak relative to the dry RMS in a 40 ms neighbourhood.

- **Calibration.** Set the cutoff just above the sixth highest frame score in 300 seconds of independent dry audio. This permits at most five crossings before suppression. The target need not hold on new data.
- **Test.** Generate 300 new one-second scenes with a wider range of attack noise. Score each dry scene, then inject four clicks per scene for each pulse shape. Randomise the position within each quarter second and draw a level from −6, 0, +6 and +12 dB.
- **Events.** Mark the centre of the first frame over threshold, then suppress triggers for 10 ms. Match markers to injected peaks once each within ±3 ms. Count false alarms per minute separately on dry scenes. Precision in the JSON depends on the injected fault rate.
- **Uncertainty.** Resample the 300 scenes in matched pairs 2,000 times, keeping the four events together. On sharp ticks the delayed head gained 7.9 percentage points over the immediate head (95% interval 6.1–9.9) and 17.0 over the crest detector (14.5–19.6). These intervals condition on this model and these frozen thresholds.

See [counts by level](results/synthetic.json). Regenerate the plot with `python examples/plot_recall.py`.

## Check another recording

```bash
python -m pluckcheck.evaluate --probe take.wav --output take-check.json
```

The probe runs locally. It mixes the WAV to mono, resamples to 16 kHz and scans the original. It then injects one fault per half-second interval, skipping positions below −60 dBFS local RMS. Both shapes use the same positions and levels. The JSON contains aggregate counts. Without manual annotations, a marker on the original is an unverified alert.

The [setar check](results/setar.json) uses one 245-second performance heard through one recording chain. Faults were added **after** resampling. A click captured through a microphone or encoded before resampling can look very different. The synthetic and setar figures should be read separately.

## Deployment boundary

The [export command](pluckcheck/export.py) saves a single 2 ms step as `detector.pt2` with `torch.export` on PyTorch 2.6 and later. The older training environment uses the TorchScript fallback and writes `detector.pt`. Export in the environment where the graph will run.

The export copies the sequence layer’s weights into a single GRU cell. The [equivalence test](tests/test_stream.py) compares logits and final state over 23 successive frames with nonzero initial memory.

The step takes `(pcm, state)`, with mono float32 PCM of shape `[1, 32]`. Initial state is a pair of zero tensors shaped `[1, 2]` and `[1, 1, 32]`. Carry the returned state between calls. Output logits have shape `[1, 1, 2]`. Apply sigmoid and discard the first delayed prediction of each stream. The [Python wrapper](pluckcheck/stream.py) handles alignment, holdoff and the final padded frame.

```python
import torch
from pluckcheck.export import FrameRunner
from pluckcheck.stream import Stream, thresholds

step = torch.export.load("detector.pt2").module()
stream = Stream(FrameRunner(step), thresholds()["wait"])
```

[CPU timings](results/cpu.json) used PyTorch 2.7.1. The benchmark warms each engine for 100 calls per block size and runs three passes over five seconds of audio. Each measurement includes the Python wrapper, feature computation, both heads and marker generation. Real-time factor is mean compute time divided by the duration of a block.

The exported graph ran through Python. It exceeded 2 ms on 6 of 7,500 callbacks. Eager mode had no overruns in this run. For a live application, keep inference on a worker thread and allow for scheduling jitter. These measurements do not establish hard real-time guarantees.
