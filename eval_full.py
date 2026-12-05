"""Score trained models on the WHOLE validation set (all of val.bin), not a sample.

The validation tokens are cut into consecutive, non-overlapping windows of
block_size + 1 tokens; every token after the first in each window is predicted
from the tokens before it in that window. The result is the mean cross-entropy
over every predicted token (nats/token), plus perplexity and bits per byte.

  python eval_full.py gpt2_6L modern_6L
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from generate import load

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def score(run: str, device: str, batch: int = 16) -> dict:
    model, ck = load(run, device)
    T = model.cfg.block_size
    data = np.fromfile(os.path.join(HERE, "data", "val.bin"), dtype=np.uint16).astype(np.int64)
    n_win = (len(data) - 1) // T
    total_nll, total_tok = 0.0, 0
    t0 = time.time()
    for start in range(0, n_win, batch):
        idx = np.arange(start, min(start + batch, n_win)) * T
        x = torch.from_numpy(np.stack([data[i:i + T] for i in idx])).to(device)
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T] for i in idx])).to(device)
        logits, _ = model(x, y)
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_tok += y.numel()
    loss = total_nll / total_tok
    meta = json.load(open(os.path.join(HERE, "data", "meta.json")))
    val_bytes_per_token = meta["valid_bytes"] / meta["val_tokens"]
    return {
        "run": run, "iter": ck["iter"], "tokens_scored": total_tok,
        "val_loss_full": round(loss, 4), "perplexity": round(math.exp(loss), 3),
        "bits_per_byte": round(loss / math.log(2) / val_bytes_per_token, 4),
        "val_bytes_per_token": round(val_bytes_per_token, 3),
        "seconds": round(time.time() - t0, 1), "device": device,
    }


def main():
    runs = sys.argv[1:] or ["gpt2_6L", "modern_6L"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    for r in runs:
        res = score(r, device)
        print(json.dumps(res))
        out.append(res)
    json.dump(out, open(os.path.join(HERE, "assets", "full_validation.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
