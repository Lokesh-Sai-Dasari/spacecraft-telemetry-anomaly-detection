# Results

Every number in this file was printed by a run described below. Nothing was
copied from the paper except the reference row, which is marked as such.

## Setup

| | |
|---|---|
| Date | 2026-12-06 (full run started 02:33 CST) |
| Hardware | Laptop, Intel Core i7-11800H (8 cores / 16 threads), 15.8 GB RAM, NVIDIA RTX 3050 Ti Laptop GPU (4 GB) |
| Software | Windows 11, Python 3.12.4, torch 2.14.1+cu130, numpy 2.5.5, pandas 3.1.2 |
| Data | NASA SMAP/MSL telemetry from Hundman et al. (2018). The original S3 zip returned HTTP 403 (Access Denied) on 2026-12-06, so the arrays were fetched from a public mirror of the same files (see README). Labels came from the official `labeled_anomalies.csv`. All 82 test arrays matched the `num_values` column in the label file. |
| Channels | **All 81 labeled channels**: 54 SMAP + 27 MSL channel ids. P-2 appears twice in the label file, and both of its ranges are kept, which gives the paper's **105 labeled anomaly sequences** (69 SMAP, 36 MSL). T-10 has data but no label row, so it was not evaluated. |
| Model | One 2-layer LSTM per channel (80 units, dropout 0.3, input window 250, batch 64, Adam, at most 35 epochs, early stopping with patience 10 on a 20% validation split). These are the paper's settings. The model predicts one step ahead. |
| Threshold | Nonparametric dynamic thresholding with pruning, p = 0.13, batches of 70 values, h = 2100, error buffer 100. |

## Main result: full dataset (seed 0)

Command:

```
python -m telemetry_ad --run-dir runs/full run
```

Event-level scoring follows the paper. A labeled sequence counts as a TP if any
predicted sequence overlaps it. A predicted sequence that overlaps no label
counts as an FP. F0.5 = 1.25·P·R / (0.25·P + R).

| method | subset | labeled | predicted seqs | TP | FP | FN | precision | recall | F0.5 |
|---|---|---|---|---|---|---|---|---|---|
| dynamic | MSL | 36 | 23 | 19 | 4 | 17 | 0.826 | 0.528 | 0.742 |
| dynamic | SMAP | 69 | 73 | 55 | 10 | 14 | 0.846 | 0.797 | 0.836 |
| **dynamic** | **ALL** | **105** | **96** | **74** | **14** | **31** | **0.841** | **0.705** | **0.810** |
| static | MSL | 36 | 23 | 17 | 6 | 19 | 0.739 | 0.472 | 0.664 |
| static | SMAP | 69 | 61 | 37 | 20 | 32 | 0.649 | 0.536 | 0.623 |
| static | ALL | 105 | 84 | 54 | 26 | 51 | 0.675 | 0.514 | 0.635 |
| zscore | MSL | 36 | 48 | 18 | 30 | 18 | 0.375 | 0.500 | 0.395 |
| zscore | SMAP | 69 | 88 | 38 | 31 | 31 | 0.551 | 0.551 | 0.551 |
| zscore | ALL | 105 | 136 | 56 | 61 | 49 | 0.479 | 0.533 | 0.489 |

* `dynamic` is the LSTM combined with nonparametric dynamic thresholding and pruning, which is the paper's method.
* `static` is the same LSTM errors with one global mean + 3·std threshold. It is an ablation of the thresholding step.
* `zscore` is a rolling z-score on the raw telemetry (window 250, |z| > 6). It is a model-free baseline.

On this run, the paper method detected **74 of the 105** labeled anomalies and
raised **14 false alarms**. The rolling z-score baseline caught 56 anomalies but
raised 61 false alarms.

Runtime, as printed by the run: training took 423.1 s, detection plus
evaluation took 97.0 s, and the total was **520.2 s (8 m 47 s wall clock)** on
CUDA. A second run of `detect` + `evaluate` with the same saved models gave an
identical metrics table.

## Seed variance (seed 1)

```
python -m telemetry_ad --models-dir models/seed1 --run-dir runs/full_seed1 run --seed 1
```

| method | subset | TP | FP | FN | precision | recall | F0.5 |
|---|---|---|---|---|---|---|---|
| dynamic | ALL | 72 | 13 | 33 | 0.847 | 0.686 | 0.809 |
| static | ALL | 56 | 23 | 49 | 0.709 | 0.533 | 0.665 |
| zscore | ALL | 56 | 61 | 49 | 0.479 | 0.533 | 0.489 |

The seed 1 per-spacecraft rows for `dynamic` were MSL P 0.783 / R 0.500 / F0.5
0.703 and SMAP P 0.871 / R 0.783 / F0.5 0.852. The run took 423.1 s in total.
The z-score baseline has no randomness, so its numbers do not change.

## Comparison with the paper

Hundman et al. (2018), Table 2, report the following for "Non-Parametric w/ Pruning (p = 0.13)":

| | precision | recall | F0.5 (as printed) | F0.5 recomputed from P and R |
|---|---|---|---|---|
| MSL (paper) | 92.6% | 69.4% | 0.69 | 0.868 |
| SMAP (paper) | 85.5% | 85.5% | 0.71 | 0.855 |
| Total (paper) | 87.5% | 80.0% | 0.71 | 0.859 |
| **Total (this repo, seed 0)** | **84.1%** | **70.5%** | | **0.810** |

The F0.5 values printed in the paper do not match the standard formula applied
to its own precision and recall, so the comparison should be made on precision
and recall. **This implementation does not match the paper.** Total precision
is 3.4 points lower and total recall is 9.5 points lower. Most of the recall gap
is on MSL (52.8% here against 69.4% in the paper). The likely causes are listed
below. They are not verified.

* The reference code forecasts 10 steps ahead and aggregates those predictions. This repo forecasts one step ahead.
* Training and inference here were run once per seed with no tuning per channel.
* The MSL test series are short, from 1,096 to 6,100 steps. In 16 of the 27 MSL channels, the whole predicted series fits inside one 2,100-step threshold window.

## Honest note on development

The first version of the thresholding code used my own simplified windowing.
Each 2100-step window flagged its whole span, there was no inverted-error pass,
and windows with no qualifying z were skipped. On the same seed 0 models it
scored P 0.825 / R 0.495 / F0.5 0.728 (52 TP, 11 FP).

After looking at which labeled anomalies were missed, I rewrote the
thresholding to follow the authors' public reference implementation. That
version evaluates only the newest 70-value batch of each window, falls back to
a 12-sigma threshold, also runs a pass on the inverted errors, and applies the
same small-error guards. The numbers above come from that version. No
hyperparameter (p, buffer, window, z grid, model size) was tuned on the labels.
However, the rewrite was prompted by results on the labeled test set, so these
numbers are not a fully blind evaluation.

## Smoke run

```
python -m telemetry_ad run --smoke
```

The smoke run uses 3 channels (P-1, S-1, M-6) and at most 5 epochs. It printed
"total 6.5s on cuda" (11.9 s wall clock including Python start-up). The
dynamic method scored 2 TP, 0 FP and 3 FN.

## CPU note

The first smoke run used the CPU-only torch build (2.15.0+cpu). It took 473.1 s
of training for those 3 channels at 5 epochs, which is roughly 30 s per epoch
per channel with the paper-sized LSTM. At that rate the full 81-channel run
would take hours, so the full runs used the laptop's 4 GB GPU. That memory was
enough, since each model has fewer than 100k parameters (86,161 for SMAP and
95,761 for MSL).

## Tests

```
python -m pytest -v
```

21 tests passed in 1.18 s. The tests use synthetic fixtures and cover sequence
grouping and buffering, epsilon selection and its fallback, pruning, batch-wise
dynamic thresholding (including short series and quiet series), the static
threshold, and the event-level TP/FP/FN, precision, recall and F0.5 rules.
