"""Measure generation speed with and without the KV cache (same model, same tokens).

  python bench_generate.py --run modern_6L
"""
import argparse
import json
import os
import time

import torch

from generate import load

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--run", default="modern_6L")
ap.add_argument("--tokens", type=int, default=200)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

model, _ = load(a.run, a.device)
prompt = torch.zeros((1, 1), dtype=torch.long, device=a.device)
out = {}
for use_cache in (True, False):
    times = []
    for _ in range(a.repeats):
        if a.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        y = model.generate(prompt, a.tokens, temperature=0, use_cache=use_cache)  # greedy, fixed length
        if a.device == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)
    best = min(times)
    out["with_cache" if use_cache else "without_cache"] = round(a.tokens / best, 1)
    print(f"{'KV cache' if use_cache else 'no cache'}: {a.tokens / best:,.1f} tokens/s (best of {a.repeats})")
out["speedup"] = round(out["with_cache"] / out["without_cache"], 2)
out.update(run=a.run, device=a.device, tokens=a.tokens)
print(f"speed-up: {out['speedup']}x")
json.dump(out, open(os.path.join(HERE, "assets", f"generation_speed_{a.device}.json"), "w"), indent=2)
