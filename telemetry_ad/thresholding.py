"""Nonparametric dynamic error thresholding (Hundman et al., KDD 2018, Sec. 3.2-3.3).

Errors are processed the way a ground system would see downlinked telemetry:
in batches of ``batch`` (70) values, each judged against a trailing history
of ``h = batch * window_batches`` (2100) smoothed errors.

For every batch:

1. Take the trailing window of EWMA-smoothed absolute errors ``e_s``.
2. Pick the threshold ``eps = mean + z * std`` whose z (from a fixed grid)
   maximises

       (dmu/mu + dsigma/sigma) / (|e_a| + |E_seq|^2)

   where dmu, dsigma are the drop in mean / std when values above eps are
   removed, |e_a| is the number of (buffered) points above eps and |E_seq| the
   number of runs they form. This prefers thresholds that remove much of the
   error "mass" with few, compact runs. If no z qualifies, eps = mean + 12 std.
3. Flag points of the newest batch above eps (padded by ``buffer`` steps).
4. Prune: sort the runs' max errors, append the largest nominal error, and
   re-label as nominal every run after the last relative drop larger than ``p``.
5. Repeat on the errors mirrored around their mean (catches sudden *drops*
   in error), as the reference implementation does.

Details that are not in the paper text (z grid to 11.5, the 12-sigma default,
the 5-run / 50 % limits, the small-error guards, warm-up handling and the
mirrored errors) follow the authors' public reference implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

Z_GRID = np.arange(2.5, 12.0, 0.5)
SD_LIM = 12.0


def smooth_errors(errors: np.ndarray, span: int = 105) -> np.ndarray:
    return pd.Series(np.abs(errors)).ewm(span=span).mean().to_numpy().copy()


def group_sequences(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Contiguous True runs of a boolean mask as inclusive (start, end) pairs."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    diff = np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8))
    starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s + 1 >= min_len]


def pad_mask(mask: np.ndarray, buffer: int) -> np.ndarray:
    """Set ``buffer`` neighbours on each side of every True element."""
    mask = np.asarray(mask, dtype=bool)
    if buffer <= 0 or not mask.any():
        return mask.copy()
    full = np.convolve(mask.astype(float), np.ones(2 * buffer + 1))  # length n + 2*buffer
    return full[buffer:buffer + len(mask)] > 0


def buffer_and_group(mask: np.ndarray, buffer: int) -> list[tuple[int, int]]:
    return group_sequences(pad_mask(mask, buffer))


def find_epsilon(e_s: np.ndarray, mean: float | None = None, sd: float | None = None, *,
                 z_grid: np.ndarray = Z_GRID, buffer: int = 0, max_seqs: int = 5,
                 max_frac: float = 0.5) -> float:
    """Threshold maximising the paper's objective.

    ``mean``/``sd`` default to the statistics of ``e_s``; they are passed
    explicitly when scoring the mirrored errors (same statistics, as in the
    reference code). Returns inf if the errors have zero spread.
    """
    mean = float(e_s.mean()) if mean is None else mean
    sd = float(e_s.std()) if sd is None else sd
    if sd == 0 or mean == 0:
        return float("inf")
    best_eps, best_score = mean + SD_LIM * sd, -np.inf
    for z in z_grid:
        eps = mean + z * sd
        above = e_s >= eps
        if not above.any():
            continue
        padded = pad_mask(above, buffer)
        n_anom = int(padded.sum())
        n_seq = len(group_sequences(padded, min_len=2))
        below = e_s[~above]
        score = ((mean - below.mean()) / mean + (sd - below.std()) / sd) / (n_seq ** 2 + n_anom)
        if score >= best_score and n_seq <= max_seqs and n_anom < max_frac * len(e_s):
            best_score, best_eps = score, eps
    return best_eps


def prune(e_s: np.ndarray, seqs: list[tuple[int, int]], non_anom_max: float,
          p: float = 0.13) -> list[tuple[int, int]]:
    """Keep only runs whose max error is clearly separated from the next one.

    Run maxima are sorted descending with ``non_anom_max`` appended; the runs
    after the last relative decrease greater than ``p`` are dropped.
    """
    if not seqs:
        return []
    maxes = np.array([e_s[s:e + 1].max() for s, e in seqs])
    order = np.argsort(-maxes, kind="stable")
    vals = np.concatenate([maxes[order], [non_anom_max]])
    keep = 0
    for i in range(len(vals) - 1):
        if vals[i] > 0 and (vals[i] - vals[i + 1]) / vals[i] >= p:
            keep = i + 1
    return [seqs[k] for k in sorted(order[:keep].tolist())]


@dataclass
class Detection:
    sequences: list[tuple[int, int]]          # inclusive, in error-array indices
    smoothed: np.ndarray
    threshold: np.ndarray = field(repr=False)  # eps used for each batch (nan = not evaluated)


def dynamic_threshold(errors: np.ndarray, y_true: np.ndarray, *, batch: int = 70,
                      window_batches: int = 30, span: int | None = None, p: float = 0.13,
                      buffer: int = 100, warmup: int = 250, inverse: bool = True) -> Detection:
    """Batch-wise dynamic thresholding over a whole error series.

    ``errors`` and ``y_true`` are aligned (prediction errors and actual values).
    ``warmup`` is the model's input length l_s: the first ``warmup`` smoothed
    errors are replaced by an average to suppress start-up transients.
    """
    span = span or int(batch * window_batches * 0.05)
    e_s = smooth_errors(errors, span)
    n = len(e_s)
    if warmup and n > 2 * warmup:
        e_s[:warmup] = e_s[:2 * warmup].mean()
    while window_batches > 1 and n - batch * window_batches < 0:
        window_batches -= 1          # short series: shrink the history window
    n_windows = max((n - batch * window_batches) // batch, 0)
    ignore = 2 * warmup if n >= 2500 else (warmup if n >= 1800 else 0)

    flagged = np.zeros(n, dtype=bool)
    thr = np.full(n, np.nan)
    for i in range(n_windows + 1):
        lo = i * batch
        hi = n if i == n_windows else lo + batch * window_batches
        w, yw = e_s[lo:hi], y_true[lo:hi]
        mean, sd = float(w.mean()), float(w.std())
        p95, p5 = np.percentile(yw, [95, 5])
        inter_range = p95 - p5
        # Small-error guard: nothing in this window is worth flagging.
        if not (sd > 0.05 * yw.std() or w.max() > 0.05 * inter_range) or w.max() <= 0.05:
            continue
        new_start = ignore if i == 0 else len(w) - batch
        window_flags = np.zeros(len(w), dtype=bool)
        for inv in ([False, True] if inverse else [False]):
            ew = 2 * mean - w if inv else w
            eps = find_epsilon(ew, mean, sd, buffer=buffer)
            if not inv:
                thr[lo + new_start:hi] = eps
            above = (ew >= eps) & (ew > 0.05 * inter_range)
            if not above.any():
                continue
            cand = pad_mask(above, buffer)
            cand[:new_start] = False
            if not cand.any():
                continue
            nominal = ~(cand | flagged[lo:hi])
            non_anom_max = float(ew[nominal].max()) if nominal.any() else 0.0
            for s, e in prune(ew, group_sequences(cand, min_len=2), non_anom_max, p):
                window_flags[s:e + 1] = True
        flagged[lo:hi] |= window_flags
    return Detection(group_sequences(flagged, min_len=2), e_s, thr)


def static_threshold(errors: np.ndarray, *, span: int = 105, k: float = 3.0,
                     buffer: int = 100) -> Detection:
    """Baseline: one global Gaussian threshold mean + k*std on smoothed errors."""
    e_s = smooth_errors(errors, span)
    eps = e_s.mean() + k * e_s.std()
    return Detection(buffer_and_group(e_s > eps, buffer), e_s, np.full(len(e_s), eps))
