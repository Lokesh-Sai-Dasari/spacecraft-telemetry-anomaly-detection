"""Per-channel "mission tool" view: telemetry, forecast, smoothed error,
dynamic threshold, labeled anomalies and flagged events, as one PNG."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluation import score_channel  # noqa: E402


def channel_report(run_dir: Path, chan: str, out_dir: Path | None = None) -> Path:
    run_dir = Path(run_dir)
    dets = json.loads((run_dir / "detections.json").read_text())[chan]
    arr = np.load(run_dir / f"{chan}.npz")
    off = int(arr["offset"])
    test, y_hat = arr["test"], arr["y_hat"]
    t_all = np.arange(len(test))
    t_pred = np.arange(off, off + len(y_hat))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(t_all, test, color="#1f2937", lw=0.8, label="telemetry (test)")
    ax1.plot(t_pred, y_hat, color="#2563eb", lw=0.8, alpha=0.8, label="forecast")
    ax2.plot(t_pred, arr["smoothed"], color="#7c3aed", lw=0.9, label="smoothed |error|")
    ax2.plot(t_pred, arr["threshold"], color="#dc2626", lw=1.0, ls="--",
             label="dynamic threshold")
    for ax in (ax1, ax2):
        for i, (s, e) in enumerate(dets["labeled"]):
            ax.axvspan(s, e, color="#16a34a", alpha=0.18, label="labeled anomaly" if i == 0 else None)
        for i, (s, e) in enumerate(dets["methods"]["dynamic"]):
            ax.axvspan(s, e, ymin=0, ymax=0.08, color="#dc2626", alpha=0.9,
                       label="flagged event" if i == 0 else None)
    ax1.set_ylabel("scaled value")
    ax2.set_ylabel("error")
    ax2.set_xlabel("test timestep")
    ax1.legend(loc="upper left", fontsize=8, ncol=4)
    ax2.legend(loc="upper left", fontsize=8, ncol=4)
    pred = [tuple(x) for x in dets["methods"]["dynamic"]]
    c = score_channel(pred, [tuple(x) for x in dets["labeled"]])
    ax1.set_title(f"{dets['spacecraft']} channel {chan}: {len(dets['labeled'])} labeled, "
                  f"{len(pred)} flagged  |  TP {c.tp}  FP {c.fp}  FN {c.fn}")
    ax2.set_title("threshold gaps = windows skipped by the small-error guard", fontsize=8,
                  loc="right", color="#6b7280")
    fig.tight_layout()
    out_dir = Path(out_dir) if out_dir else run_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{chan}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
