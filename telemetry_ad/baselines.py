"""Model-free baseline: rolling z-score on the raw telemetry value.

For each test point, z = (x_t - mean(x[t-w:t])) / max(std(x[t-w:t]), floor).
Points with |z| > k are flagged, padded by ``buffer`` and merged. ``k`` and
``w`` are fixed a priori (not tuned on the labels).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .thresholding import buffer_and_group


def rolling_zscore(values: np.ndarray, train_values: np.ndarray, *, window: int = 250,
                   k: float = 6.0, buffer: int = 100) -> tuple[list[tuple[int, int]], np.ndarray]:
    s = pd.Series(values.astype(float))
    mean = s.rolling(window, min_periods=10).mean().shift(1)
    std = s.rolling(window, min_periods=10).std().shift(1)
    # Many channels are flat for long stretches; a floor tied to the training
    # spread keeps z from exploding on tiny numerical changes.
    floor = max(0.05 * float(np.std(train_values)), 1e-3)
    z = ((s - mean) / np.maximum(std.fillna(floor), floor)).fillna(0).to_numpy()
    return buffer_and_group(np.abs(z) > k, buffer), z
