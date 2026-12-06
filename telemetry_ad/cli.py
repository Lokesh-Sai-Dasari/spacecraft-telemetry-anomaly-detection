"""Command line: python -m telemetry_ad {download,train,detect,evaluate,report,run}."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import data, pipeline
from .model import TrainConfig
from .report import channel_report


def _channels(args) -> list[str]:
    labels = data.load_labels(args.data_dir)
    return data.select_channels(labels, args.spacecraft, args.channels, args.smoke)


def _cfg(args) -> TrainConfig:
    cfg = TrainConfig(arch=args.arch, window=args.window, hidden=args.hidden,
                      layers=args.layers, epochs=args.epochs, max_train=args.max_train,
                      seed=args.seed)
    if args.smoke:
        cfg.epochs = min(cfg.epochs, 5)
    return cfg


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="telemetry_ad", description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--run-dir", type=Path, default=Path("runs/latest"))
    sub = p.add_subparsers(dest="cmd", required=True)

    def chan_args(sp):
        sp.add_argument("--spacecraft", default="all", choices=["all", "SMAP", "MSL"])
        sp.add_argument("--channels", nargs="*", help="explicit channel ids, e.g. P-1 S-1")
        sp.add_argument("--smoke", action="store_true", help="3 channels, <=5 epochs")
        sp.add_argument("--arch", default="lstm", choices=["lstm", "cnn"])

    def train_args(sp):
        sp.add_argument("--window", type=int, default=250)
        sp.add_argument("--hidden", type=int, default=80)
        sp.add_argument("--layers", type=int, default=2)
        sp.add_argument("--epochs", type=int, default=35)
        sp.add_argument("--max-train", type=int, default=0,
                        help="subsample training windows per channel (0 = all)")
        sp.add_argument("--seed", type=int, default=0)

    sub.add_parser("download", help="fetch dataset + labels into --data-dir")
    for name in ("train", "run"):
        sp = sub.add_parser(name)
        chan_args(sp)
        train_args(sp)
    sp = sub.add_parser("detect")
    chan_args(sp)
    sub.add_parser("evaluate")
    sp = sub.add_parser("report")
    sp.add_argument("channels", nargs="*", help="channels (default: all in run)")
    sp.add_argument("--out-dir", type=Path)

    args = p.parse_args(argv)
    if getattr(args, "smoke", False):
        # Keep smoke artifacts apart so they never overwrite full-run models.
        args.models_dir = args.models_dir / "smoke"
        if args.run_dir == Path("runs/latest"):
            args.run_dir = Path("runs/smoke")
    if args.cmd == "download":
        data.download(args.data_dir)
    elif args.cmd == "train":
        pipeline.train(_channels(args), _cfg(args), args.data_dir, args.models_dir)
    elif args.cmd == "detect":
        pipeline.detect(_channels(args), args.arch, args.data_dir, args.models_dir, args.run_dir)
    elif args.cmd == "evaluate":
        pipeline.evaluate(args.run_dir)
    elif args.cmd == "run":
        pipeline.run_all(_channels(args), _cfg(args), args.data_dir, args.models_dir, args.run_dir)
    elif args.cmd == "report":
        chans = args.channels or list(json.loads((args.run_dir / "detections.json").read_text()))
        for c in chans:
            print(channel_report(args.run_dir, c, args.out_dir))


if __name__ == "__main__":
    main()
