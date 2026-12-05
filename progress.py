"""Live progress bar for a training run (reads runs/<name>/log.csv; Ctrl+C to quit).

  python progress.py modern_6L
"""

import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WIDTH = 40


def snapshot(run, max_iters):
    path = os.path.join(HERE, "runs", run, "log.csv")
    rows = list(csv.DictReader(open(path)))
    last = rows[-1]
    it = int(last["iter"])
    vals = [(int(r["iter"]), float(r["val_loss"])) for r in rows if r["val_loss"]]
    speeds = [float(r["tok_per_s"]) for r in rows[-8:] if r["tok_per_s"]]
    speed = sum(speeds) / len(speeds) if speeds else 0
    return it, vals, speed, last


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "modern_6L"
    max_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 7500
    tokens_per_iter = 8192
    while True:
        try:
            it, vals, speed, last = snapshot(run, max_iters)
        except Exception as e:  # file being written
            time.sleep(2)
            continue
        frac = min(1.0, it / max_iters)
        bar = "#" * int(frac * WIDTH) + "-" * (WIDTH - int(frac * WIDTH))
        left = (max_iters - it) * tokens_per_iter / speed / 60 if speed else float("nan")
        os.system("cls" if os.name == "nt" else "clear")
        print(f"Training run: {run}     (updated {time.strftime('%H:%M:%S')})\n")
        print(f"  [{bar}] {frac:6.1%}")
        print(f"  step {it:,} / {max_iters:,}   |   speed {speed:,.0f} tokens/s   |   about {left:,.0f} min left\n")
        print("  validation loss (lower is better):")
        for i, v in vals[-6:]:
            print(f"    step {i:5d}: {v:.4f}")
        if it >= max_iters:
            print("\n  DONE.")
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
