"""Loading the SMAP/MSL telemetry dataset (Hundman et al., KDD 2018).

Each channel is a pair of ``.npy`` arrays, ``train/<chan>.npy`` and
``test/<chan>.npy``, of shape ``(timesteps, 25)``. Column 0 is the
(pre-scaled) telemetry value; columns 1..24 are one-hot encoded commands
sent to the spacecraft. ``labeled_anomalies.csv`` lists the anomalous
index ranges inside each *test* array.
"""
from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY_ZIP = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
LABELS_URL = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
# Byte-for-byte copy of the original data.zip contents, used when the
# original S3 bucket refuses the request (it returned 403 in Dec 2026).
MIRROR_API = "https://api.github.com/repos/imperial-qore/TranAD/contents/data/SMAP_MSL/{split}"
MIRROR_RAW = "https://raw.githubusercontent.com/imperial-qore/TranAD/main/data/SMAP_MSL/{split}/{name}"

# Small fixed channel set for --smoke runs (all have labeled anomalies).
SMOKE_CHANNELS = ["P-1", "S-1", "M-6"]


@dataclass
class Channel:
    chan_id: str
    spacecraft: str
    train: np.ndarray
    test: np.ndarray
    anomalies: list[tuple[int, int]]  # inclusive [start, end] in test indices


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "telemetry-ad-downloader"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def download(data_dir: str | Path = "data") -> None:
    """Fetch labels and channel arrays into ``data_dir`` (skips files that exist)."""
    data_dir = Path(data_dir)
    (data_dir / "train").mkdir(parents=True, exist_ok=True)
    (data_dir / "test").mkdir(parents=True, exist_ok=True)
    labels = data_dir / "labeled_anomalies.csv"
    if not labels.exists():
        labels.write_bytes(_get(LABELS_URL))
    if len(list((data_dir / "test").glob("*.npy"))) >= 82:
        print("data already present")
        return
    try:
        blob = _get(PRIMARY_ZIP)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for name in z.namelist():
                parts = Path(name).parts
                if name.endswith(".npy") and parts[-2] in ("train", "test"):
                    (data_dir / parts[-2] / parts[-1]).write_bytes(z.read(name))
        print("downloaded original data.zip")
    except Exception as exc:  # noqa: BLE001 - fall back to mirror on any failure
        print(f"primary download failed ({exc}); using GitHub mirror")
        for split in ("train", "test"):
            listing = json.loads(_get(MIRROR_API.format(split=split)))
            for item in listing:
                out = data_dir / split / item["name"]
                if not out.exists():
                    out.write_bytes(_get(MIRROR_RAW.format(split=split, name=item["name"])))
        print("downloaded mirror")


def load_labels(data_dir: str | Path = "data") -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "labeled_anomalies.csv")
    df["anomaly_sequences"] = df["anomaly_sequences"].apply(json.loads)
    # The official CSV lists channel P-2 twice with two overlapping ranges.
    # Keep both ranges (as the reference evaluation does, giving the paper's
    # 105 labeled sequences) but one row per channel. The data zip also holds
    # T-10, which has no label row, so it is not evaluated.
    return (df.groupby("chan_id", sort=False)
              .agg(spacecraft=("spacecraft", "first"), anomaly_sequences=("anomaly_sequences", "sum"),
                   num_values=("num_values", "first"))
              .reset_index())


def select_channels(labels: pd.DataFrame, spacecraft: str = "all",
                    channels: list[str] | None = None, smoke: bool = False) -> list[str]:
    if smoke:
        return list(SMOKE_CHANNELS)
    if channels:
        return list(channels)
    if spacecraft.lower() != "all":
        labels = labels[labels["spacecraft"].str.upper() == spacecraft.upper()]
    return labels["chan_id"].tolist()


def load_channel(chan_id: str, labels: pd.DataFrame, data_dir: str | Path = "data") -> Channel:
    data_dir = Path(data_dir)
    row = labels.loc[labels["chan_id"] == chan_id].iloc[0]
    train = np.load(data_dir / "train" / f"{chan_id}.npy").astype(np.float32)
    test = np.load(data_dir / "test" / f"{chan_id}.npy").astype(np.float32)
    anomalies = [(int(a), int(b)) for a, b in row["anomaly_sequences"]]
    return Channel(chan_id, row["spacecraft"], train, test, anomalies)
