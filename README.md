# Spacecraft Telemetry Anomaly Detection

This project detects anomalies in real NASA spacecraft telemetry from the SMAP
satellite and the MSL Curiosity rover. It trains a small forecasting network
for each telemetry channel and compares what each channel actually did with
what the network expected. It then decides, without labels, which prediction
errors are large enough to count as an anomaly. It scores the result against
the expert-labeled anomaly events in the dataset, using the paper's
event-level rules. Finally, it produces a one-page plot for each channel that
an operator can read.

The project reimplements the approach of:

> Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018).
> *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.*
> Proceedings of KDD 2018, pp. 387–395. arXiv:1802.04431.

Built with AI pair-programming (Claude Code); I reviewed and ran it.

## Why this problem

A spacecraft sends down thousands of telemetry channels, and fixed alarm
limits miss problems that stay inside the limits but behave in unusual ways.
Learning a model of normal behavior for each channel catches those
*contextual* anomalies. For operators, the hard part is the false alarm rate.
This is why the paper scores with F0.5, which weights precision more heavily
than recall, and why its thresholding step is designed to suppress runs of
errors that sit only slightly above the noise.

## Results (all 81 labeled channels, 105 labeled anomalies)

The table comes from a single full run on a laptop GPU, which took 8 m 47 s.
[RESULTS.md](RESULTS.md) has the exact commands, the hardware, the
per-spacecraft rows, a second seed, and the history of how the thresholding
code changed.

| method | TP | FP | FN | precision | recall | F0.5 |
|---|---|---|---|---|---|---|
| LSTM + dynamic threshold + pruning (paper method) | 74 | 14 | 31 | 0.841 | 0.705 | **0.810** |
| LSTM + static mean+3σ threshold (ablation) | 54 | 26 | 51 | 0.675 | 0.514 | 0.635 |
| Rolling z-score on raw telemetry, \|z\| > 6 (baseline) | 56 | 61 | 49 | 0.479 | 0.533 | 0.489 |
| *Paper, Table 2, total (for reference)* | | | | *0.875* | *0.800* | *0.859 recomputed* |

**How this compares with the paper.** This implementation does not reach the
paper's numbers. Precision is 3.4 points lower and recall is 9.5 points lower,
and most of the gap is on MSL. With seed 1, the paper method scored
P 0.847 / R 0.686 / F0.5 0.809. The F0.5 values printed in the paper (0.71
total) do not follow from its own precision and recall, so the table above
recomputes F0.5 with the standard formula. Inside this repo, the dynamic
threshold beats the static threshold on the same model errors by 0.175 F0.5,
and the model-based methods beat the model-free z-score baseline by a wide
margin.

## Example reports

Each report has two panels. The top panel shows the telemetry, the forecast,
the labeled anomalies (green) and the flagged events (red). The bottom panel
shows the smoothed error and the dynamic threshold.

![P-4: all three anomalies caught](docs/img/P-4.png)
![E-13: one catch, one false alarm, two misses](docs/img/E-13.png)
![T-8 (MSL): two catches](docs/img/T-8.png)

## How it works

```
data/train/<chan>.npy, data/test/<chan>.npy          (value + one-hot commands)
          │
          ▼
 model.py       per-channel 2-layer LSTM (80 units), input 250 steps,
                predicts the next value; early stopping on a 20% val split
          │ errors = |prediction − actual| on the test split
          ▼
 thresholding.py  EWMA smoothing → batches of 70, trailing window h = 2100
                  → choose eps = μ + zσ by maximising
                    (Δμ/μ + Δσ/σ) / (|e_a| + |E_seq|²)
                  → pruning: drop runs whose max error is within p = 13 %
                    of the next one → pad by 100 steps → event sequences
          │
          ▼
 evaluation.py  event-level TP / FP / FN → precision, recall, F0.5
 baselines.py   rolling z-score on raw telemetry (no model)
 report.py      per-channel PNG "mission tool" view
 pipeline.py    train / detect / evaluate stages, each reads the files of the last
 cli.py         python -m telemetry_ad {download,train,detect,evaluate,report,run}
```

The paper text leaves some details out. For those, the code follows the
authors' public reference implementation: the z grid, the 12-sigma fallback,
the limits of 5 runs and under 50% of points flagged, the small-error guards,
the warm-up handling, and an extra pass on the inverted errors. Where this
repo departs from the reference, it says so. It forecasts one step ahead
instead of ten, and it only compares results to the reference rather than
reusing its code.

## Running it

```bash
python -m venv .venv
.venv/Scripts/activate                      # Windows; use .venv/bin/activate elsewhere
pip install -r requirements.txt             # CUDA 13.0 torch; see the file for a CPU option

python -m telemetry_ad download             # fetches labels + 82 channels into data/
python -m telemetry_ad run --smoke          # 3 channels, 5 epochs, ~12 s on a laptop GPU
python -m telemetry_ad --run-dir runs/full run   # all 81 labeled channels (~9 min on an RTX 3050 Ti)

# or stage by stage
python -m telemetry_ad train --spacecraft MSL
python -m telemetry_ad --run-dir runs/msl detect --spacecraft MSL
python -m telemetry_ad --run-dir runs/msl evaluate
python -m telemetry_ad --run-dir runs/msl report T-8 P-11   # PNGs in runs/msl/reports/

python -m pytest -v                         # 21 tests on synthetic fixtures
```

Outputs land in `models/` (one checkpoint per channel) and in
`runs/<name>/`. A run directory holds `detections.json`, `metrics.json`,
`metrics.md`, `timing.json`, one `.npz` file per channel, and `reports/`.
Smoke runs write to `models/smoke` and `runs/smoke`, so they never overwrite
full-run models.

**Data source note.** The original archive
(`https://s3-us-west-2.amazonaws.com/telemanom/data.zip`) returned HTTP 403 in
December 2026. `download` tries it first and then falls back to a public
GitHub mirror of the same `train/` and `test/` `.npy` files. The labels come
from the authors' repository. All 82 test arrays matched the lengths in the
label file. The dataset and the model weights are not committed.

**CPU only?** Everything runs on CPU as well. The paper-sized LSTM took about
30 s per epoch per channel on this laptop's CPU, though. For a CPU-only
machine, use `--smoke`, pick channels with `--channels`, or try `--arch cnn`.
The CNN is a smaller convolutional forecaster that is included but was not
benchmarked for accuracy.

## Repository layout

```
telemetry_ad/   data.py model.py thresholding.py baselines.py evaluation.py
                pipeline.py report.py cli.py
tests/          test_thresholding.py test_evaluation.py
docs/img/       example report PNGs
RESULTS.md      exact commands, hardware, numbers
```

## License

MIT. See [LICENSE](LICENSE). The dataset belongs to its original authors and
NASA/JPL and is not redistributed here.
