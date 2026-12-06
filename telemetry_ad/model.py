"""Per-channel one-step-ahead forecasters (PyTorch).

Input: the previous ``window`` timesteps of all 25 features (telemetry value +
command one-hots). Output: the next telemetry value. Prediction errors on the
test split feed the thresholding step.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class TrainConfig:
    arch: str = "lstm"
    window: int = 250        # l_s in the paper
    hidden: int = 80
    layers: int = 2
    dropout: float = 0.3
    epochs: int = 35
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 10       # early stopping on 20% validation split
    min_delta: float = 3e-4
    val_frac: float = 0.2
    max_train: int = 0       # 0 = use all training windows
    seed: int = 0


class LSTMForecaster(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class CNNForecaster(nn.Module):
    """Dilated causal-ish 1D CNN; much faster than the LSTM on CPU."""

    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        blocks, ch = [], n_features
        for i in range(max(layers, 1) + 2):
            blocks += [nn.Conv1d(ch, hidden, kernel_size=5, dilation=2 ** i, padding=2 * 2 ** i),
                       nn.ReLU(), nn.Dropout(dropout)]
            ch = hidden
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.transpose(1, 2))          # (B, hidden, T)
        return self.head(h[:, :, -16:].mean(-1)).squeeze(-1)


def build_model(cfg: TrainConfig, n_features: int) -> nn.Module:
    cls = {"lstm": LSTMForecaster, "cnn": CNNForecaster}[cfg.arch]
    return cls(n_features, cfg.hidden, cfg.layers, cfg.dropout)


def make_windows(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """X[i] = arr[i:i+window], y[i] = arr[i+window, 0]."""
    n = len(arr) - window
    if n <= 0:
        raise ValueError(f"series of length {len(arr)} shorter than window {window}")
    X = np.lib.stride_tricks.sliding_window_view(arr, (window, arr.shape[1]))[:n, 0]
    return np.ascontiguousarray(X, dtype=np.float32), arr[window:, 0].astype(np.float32)


def train_model(train: np.ndarray, cfg: TrainConfig, device: str = "cpu",
                verbose: bool = False) -> tuple[nn.Module, dict]:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    X, y = make_windows(train, cfg.window)
    if cfg.max_train and len(X) > cfg.max_train:
        idx = np.sort(rng.choice(len(X), cfg.max_train, replace=False))
        X, y = X[idx], y[idx]
    perm = rng.permutation(len(X))
    n_val = max(1, int(cfg.val_frac * len(X)))
    va, tr = perm[:n_val], perm[n_val:]
    Xt, yt = torch.from_numpy(X).to(device), torch.from_numpy(y).to(device)

    model = build_model(cfg, train.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    best, best_state, bad, history = np.inf, None, 0, []
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        rng.shuffle(tr)
        for i in range(0, len(tr), cfg.batch_size):
            b = torch.from_numpy(tr[i:i + cfg.batch_size]).to(device)
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vb = torch.from_numpy(va).to(device)
            val = float(loss_fn(model(Xt[vb]), yt[vb]))
        history.append(val)
        if verbose:
            print(f"  epoch {epoch + 1:2d} val_mse={val:.5f}")
        if val < best - cfg.min_delta:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"epochs_run": len(history), "best_val_mse": float(best),
                   "train_seconds": round(time.time() - t0, 2), "n_train_windows": len(tr)}


@torch.no_grad()
def predict(model: nn.Module, series: np.ndarray, window: int, device: str = "cpu",
            batch_size: int = 1024) -> np.ndarray:
    """Predictions for indices window..len(series)-1 of ``series``."""
    model.eval()
    X, _ = make_windows(series, window)
    out = [model(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.concatenate(out)
