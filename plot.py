"""Plot training/validation loss for one or more runs from runs/<name>/log.csv.

  python plot.py gpt2_6L modern_6L --out assets/loss_curve.png
"""

from __future__ import annotations

import argparse
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#2a6fdb", "#e0703b", "#3a9e5f", "#8a5cc7"]


def read_log(name):
    rows = list(csv.DictReader(open(os.path.join(HERE, "runs", name, "log.csv"))))
    # After an interrupted run is resumed, steps after the last checkpoint appear twice;
    # keep the latest row for each (iter, kind).
    train, val = {}, {}
    for r in rows:
        if r["val_loss"]:
            val[int(r["iter"])] = (int(r["tokens"]) / 1e6, float(r["val_loss"]))
        elif r["train_loss"]:
            train[int(r["iter"])] = (int(r["tokens"]) / 1e6, float(r["train_loss"]))
    return [train[k] for k in sorted(train)], [val[k] for k in sorted(val)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--out", default=os.path.join(HERE, "assets", "loss_curve.png"))
    ap.add_argument("--baseline", type=float, default=None, help="draw a horizontal reference line (e.g. bigram loss)")
    a = ap.parse_args()
    labels = a.labels or a.runs

    fig, (ax, zx) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})
    logs = [read_log(r) for r in a.runs]
    for i, ((train, val), label) in enumerate(zip(logs, labels)):
        c = COLORS[i % len(COLORS)]
        for axis in (ax, zx):
            if train:
                axis.plot(*zip(*train), color=c, alpha=0.35, lw=1, label=f"{label} train (smoothed)")
            if val:
                axis.plot(*zip(*val), color=c, lw=2, marker="o", ms=3, label=f"{label} validation")
        if val:  # label the final validation loss in the zoomed panel
            x, y = val[-1]
            zx.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8, color=c)
    if a.baseline:
        ax.axhline(a.baseline, color="#888", ls="--", lw=1, label=f"bigram count baseline ({a.baseline:.2f})")
    lo = min(v for _, val in logs for _, v in val)
    ax.set_ylim(max(0, lo - 0.3), min(math.log(4096) + 0.3, 9))
    ax.set_title("Training on TinyStories")
    ax.legend(frameon=False, fontsize=8)
    # zoomed panel: second half of training
    xmax = max(x for _, val in logs for x, _ in val)
    tail = [v for _, val in logs for x, v in val if x >= xmax / 3]
    zx.set_xlim(xmax / 3, xmax * 1.06)
    zx.set_ylim(min(tail) - 0.03, max(tail) + 0.03)
    zx.set_title("Zoom: last two thirds of training")
    for axis in (ax, zx):
        axis.set_xlabel("training tokens (millions)")
        axis.grid(alpha=0.25)
    ax.set_ylabel("cross-entropy loss (nats / token)")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
