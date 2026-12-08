"""
plot.py
=======

Plot the training curve from the metrics CSV that `train.py` writes
(`<out_dir>/metrics.csv`), producing a PNG of train/val loss vs. iteration with
the best validation point marked. This turns the numbers in the README from
hand-copied tables into a reproducible artifact.

Examples
--------
    python plot.py                                   # out/metrics.csv -> out/loss_curve.png
    python plot.py --csv out_byte/metrics.csv        # -> out_byte/loss_curve.png
    python plot.py --csv out/metrics.csv --out doc/curve.png
"""

from __future__ import annotations

import argparse
import csv
import os


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot train/val loss from train.py's metrics CSV.")
    p.add_argument("--csv", type=str, default="out/metrics.csv",
                   help="metrics CSV written by train.py")
    p.add_argument("--out", type=str, default=None,
                   help="output PNG path (default: loss_curve.png next to the CSV)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.csv):
        raise FileNotFoundError(
            f"{args.csv} not found — run train.py first (it writes metrics.csv)."
        )

    iters, train, val = [], [], []
    with open(args.csv, newline="") as f:
        for row in csv.DictReader(f):
            iters.append(int(row["iter"]))
            train.append(float(row["train_loss"]))
            val.append(float(row["val_loss"]))
    if not iters:
        raise SystemExit(f"{args.csv} has no data rows yet.")

    # matplotlib is a dev-only dependency (see requirements-dev.txt).
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless backend; just write a file
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is required: pip install -r requirements-dev.txt")

    out = args.out or os.path.join(os.path.dirname(args.csv) or ".", "loss_curve.png")
    plt.figure(figsize=(7, 4.5))
    plt.plot(iters, train, label="train", color="#4C72B0")
    plt.plot(iters, val, label="val", color="#C44E52")

    # Mark the best (lowest) validation loss — the checkpoint train.py keeps.
    i_best = min(range(len(val)), key=lambda i: val[i])
    plt.scatter([iters[i_best]], [val[i_best]], color="#C44E52", zorder=5)
    plt.annotate(f"best val {val[i_best]:.3f} @ iter {iters[i_best]}",
                 (iters[i_best], val[i_best]),
                 textcoords="offset points", xytext=(8, 8), fontsize=8)

    plt.xlabel("iteration")
    plt.ylabel("loss (nats/token)")
    plt.title("Training curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print(f"saved {out}  ({len(iters)} eval points, best val {val[i_best]:.4f} @ iter {iters[i_best]})")


if __name__ == "__main__":
    main()
