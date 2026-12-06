"""train / detect / evaluate stages. Each stage reads the previous stage's files,
so they can be run separately from the CLI or all at once with ``run``."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import data
from .baselines import rolling_zscore
from .evaluation import EventCounts, score_channel
from .model import TrainConfig, build_model, predict, train_model
from .thresholding import dynamic_threshold, static_threshold

METHODS = {
    "dynamic": "Forecaster + nonparametric dynamic threshold (paper method)",
    "static": "Forecaster + static mean+3sd threshold (ablation)",
    "zscore": "Rolling z-score on raw telemetry, |z|>6 (model-free baseline)",
}


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _model_path(models_dir: Path, arch: str, chan: str) -> Path:
    return models_dir / arch / f"{chan}.pt"


def train(chans: list[str], cfg: TrainConfig, data_dir: Path, models_dir: Path) -> dict:
    labels = data.load_labels(data_dir)
    dev, stats = device(), {}
    for i, chan in enumerate(chans, 1):
        ch = data.load_channel(chan, labels, data_dir)
        model, info = train_model(ch.train, cfg, dev)
        path = _model_path(models_dir, cfg.arch, chan)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "cfg": asdict(cfg),
                    "n_features": ch.train.shape[1], "info": info}, path)
        stats[chan] = info
        print(f"[train {i}/{len(chans)}] {chan}: {info['epochs_run']} epochs, "
              f"val_mse={info['best_val_mse']:.5f}, {info['train_seconds']}s")
    return stats


def detect(chans: list[str], arch: str, data_dir: Path, models_dir: Path, run_dir: Path) -> dict:
    labels = data.load_labels(data_dir)
    dev = device()
    run_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for chan in chans:
        ckpt = torch.load(_model_path(models_dir, arch, chan), map_location=dev)
        cfg = TrainConfig(**ckpt["cfg"])
        model = build_model(cfg, ckpt["n_features"]).to(dev)
        model.load_state_dict(ckpt["state"])
        ch = data.load_channel(chan, labels, data_dir)
        w = cfg.window
        y_true = ch.test[w:, 0]
        y_hat = predict(model, ch.test, w, dev)
        errors = y_hat - y_true
        dyn = dynamic_threshold(errors, y_true, warmup=w)
        sta = static_threshold(errors)
        zs, z = rolling_zscore(ch.test[:, 0], ch.train[:, 0])
        shift = lambda seqs: [(s + w, e + w) for s, e in seqs]  # noqa: E731
        out[chan] = {"spacecraft": ch.spacecraft, "labeled": ch.anomalies, "offset": w,
                     "methods": {"dynamic": shift(dyn.sequences),
                                 "static": shift(sta.sequences), "zscore": zs}}
        np.savez_compressed(run_dir / f"{chan}.npz", test=ch.test[:, 0], y_hat=y_hat,
                            smoothed=dyn.smoothed, threshold=dyn.threshold, zscore=z,
                            offset=w)
        n_flag = len(out[chan]["methods"]["dynamic"])
        print(f"[detect] {chan}: labeled={len(ch.anomalies)} flagged(dynamic)={n_flag}")
    (run_dir / "detections.json").write_text(json.dumps(out, indent=1))
    return out


def evaluate(run_dir: Path) -> dict:
    dets = json.loads((run_dir / "detections.json").read_text())
    groups = sorted({d["spacecraft"] for d in dets.values()}) + ["ALL"]
    metrics: dict = {"n_channels": len(dets), "methods": {}}
    for m in METHODS:
        per_group = {}
        for g in groups:
            total, n_pred = EventCounts(), 0
            for d in dets.values():
                if g != "ALL" and d["spacecraft"] != g:
                    continue
                pred = [tuple(s) for s in d["methods"][m]]
                total = total + score_channel(pred, [tuple(s) for s in d["labeled"]])
                n_pred += len(pred)
            per_group[g] = {**total.summary(), "n_labeled": total.tp + total.fn,
                            "n_predicted": n_pred}
        metrics["methods"][m] = per_group
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    lines = ["| method | subset | labeled | predicted seqs | TP | FP | FN | precision | recall | F0.5 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for m, per_group in metrics["methods"].items():
        for g, r in per_group.items():
            lines.append(f"| {m} | {g} | {r['n_labeled']} | {r['n_predicted']} | {r['tp']} | "
                         f"{r['fp']} | {r['fn']} | {r['precision']:.3f} | {r['recall']:.3f} | "
                         f"{r['f0.5']:.3f} |")
    table = "\n".join(lines)
    (run_dir / "metrics.md").write_text(table + "\n")
    print(f"channels evaluated: {len(dets)}")
    print(table)
    return metrics


def run_all(chans: list[str], cfg: TrainConfig, data_dir: Path, models_dir: Path,
            run_dir: Path) -> dict:
    t0 = time.time()
    stats = train(chans, cfg, data_dir, models_dir)
    t1 = time.time()
    detect(chans, cfg.arch, data_dir, models_dir, run_dir)
    metrics = evaluate(run_dir)
    t2 = time.time()
    timing = {"train_seconds": round(t1 - t0, 1), "detect_eval_seconds": round(t2 - t1, 1),
              "total_seconds": round(t2 - t0, 1), "device": device(),
              "config": asdict(cfg), "per_channel": stats}
    (run_dir / "timing.json").write_text(json.dumps(timing, indent=1))
    print(f"runtime: train {timing['train_seconds']}s, detect+eval "
          f"{timing['detect_eval_seconds']}s, total {timing['total_seconds']}s on {device()}")
    return metrics
