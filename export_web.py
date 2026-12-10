"""Export a trained model and the project's results for the browser demo in docs/.

  docs/model/<run>.bin    float16 weights, in the order listed in meta.json
  docs/model/meta.json    config, tokenizer (pattern, merges, special tokens), tensor layout, checksum
  docs/data/site.json     validation curves of both runs, final results, word-embedding map

  python export_web.py                       # modern_6L, compared against gpt2_6L
  python export_web.py --run modern_6L --other gpt2_6L

Nothing on the page is typed in by hand: every number comes from these files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

import numpy as np
import torch

from generate import load
from llm.tokenizer import BPETokenizer

HERE = os.path.dirname(os.path.abspath(__file__))

# Python's `regex` pattern uses possessive quantifiers and an inline (?i:) group, which
# JavaScript does not have. This is the same split written for JavaScript (tested for parity).
JS_SPLIT_PATTERN = (
    r"'(?:[sdmtSDMT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
)

# Words for the embedding map, grouped by me. The model decides where they land.
WORD_GROUPS = {
    "names": ["Lily", "Sue", "Mia", "Amy", "Lucy", "Tom", "Ben", "Max"],
    "colours": ["red", "blue", "green", "yellow", "pink", "purple", "orange"],
    "animals": ["dog", "cat", "bird", "fish", "bunny", "bear", "frog", "duck"],
    "feelings": ["happy", "sad", "scared", "angry", "excited", "proud", "shy"],
    "places": ["park", "house", "forest", "school", "garden", "beach", "store"],
    "numbers": ["one", "two", "three", "four", "five"],
}


def tensor_order(model) -> list[tuple[str, torch.Tensor]]:
    """The weights the browser needs, in file order (modern flavour: RoPE, RMSNorm, SwiGLU)."""
    cfg = model.cfg
    if not (cfg.pos == "rope" and cfg.norm == "rmsnorm" and cfg.mlp == "swiglu" and not cfg.bias):
        raise SystemExit("the browser model implements the modern flavour (RoPE, RMSNorm, SwiGLU, no bias)")
    out = [("tok_emb", model.tok_emb.weight)]
    for i, b in enumerate(model.blocks):
        out += [(f"b{i}.norm1", b.norm1.weight), (f"b{i}.qkv", b.attn.qkv.weight), (f"b{i}.proj", b.attn.proj.weight),
                (f"b{i}.norm2", b.norm2.weight), (f"b{i}.w1", b.mlp.w1.weight), (f"b{i}.w3", b.mlp.w3.weight),
                (f"b{i}.w2", b.mlp.w2.weight)]
    out.append(("norm_f", model.norm_f.weight))
    return out


def val_curve(run: str) -> list[list[float]]:
    with open(os.path.join(HERE, "runs", run, "log.csv"), newline="") as f:
        return [[int(r["iter"]), round(float(r["val_loss"]), 4)] for r in csv.DictReader(f) if r["val_loss"]]


def embedding_map(model, tok: BPETokenizer, seed: int = 0) -> list[list]:
    """2D positions whose distances follow the model's cosine distances between word embeddings."""
    words = [(g, w, tok.encode(" " + w)) for g, ws in WORD_GROUPS.items() for w in ws]
    words = [(g, w, ids[0]) for g, w, ids in words if len(ids) == 1]       # single-token words only
    E = torch.nn.functional.normalize(model.tok_emb.weight.detach()[[i for *_, i in words]].float(), dim=1)
    D = 1 - E @ E.T
    n = len(words)
    g = torch.Generator().manual_seed(seed)
    Y = (torch.randn(n, 2, generator=g) * 0.1).requires_grad_(True)
    opt = torch.optim.Adam([Y], lr=0.05)
    eye = torch.eye(n)
    for _ in range(3000):                                   # stress layout, weighted towards near neighbours
        dd = torch.cdist(Y, Y) + eye
        w = 1 / (D + eye + 0.05) ** 2
        loss = (w * (dd - D * 6) ** 2).triu(1).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    Y = Y.detach()
    Y = Y - Y.mean(0)
    Y = Y / Y.abs().max(0).values
    return [[grp, w, round(float(x), 3), round(float(y), 3)] for (grp, w, _), (x, y) in zip(words, Y.tolist())]


def cli_capture(model, tok, run: str, ck, prompt: str = "Lily wanted to", seed: int = 7) -> dict:
    """A real `generate.py --guesses` run, for the terminal section of the page."""
    from generate import write_with_guesses
    torch.manual_seed(seed)
    steps = write_with_guesses(model, tok, prompt, 24, 0.8, 50)
    steps = [s for s in steps if s["t"] != "<|endoftext|>" and "\n" not in s["t"]]
    keep = []
    for s in steps:                                     # one line: stop at the end of the first sentence
        keep.append(s)
        if s["t"].strip() in {".", "!", "?"} or len(prompt + "".join(x["t"] for x in keep)) > 70:
            break
    focus = min(range(len(keep)), key=lambda i: keep[i]["top"][0][1])   # the least certain pick
    return {"command": f"python generate.py --run {run} --prompt \"{prompt}\" --guesses --seed {seed}",
            "header": f"run {run}: iter {ck['iter']}, best val loss {ck['best_val']:.4f}",
            "prompt": prompt, "focus": focus,
            "steps": [{"t": s["t"], "p": round(s["p"], 4), "top": [[w, round(p, 4)] for w, p in s["top"]]} for s in keep]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="modern_6L")
    ap.add_argument("--other", default="gpt2_6L", help="the run it is compared against on the page")
    ap.add_argument("--out", default=os.path.join(HERE, "docs"))
    a = ap.parse_args()

    tok = BPETokenizer.load(os.path.join(HERE, "data", "tokenizer.json"))
    model, ck = load(a.run, "cpu")
    os.makedirs(os.path.join(a.out, "model"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)

    layout, blobs, offset = [], [], 0
    for name, t in tensor_order(model):
        arr = t.detach().float().numpy().astype("<f2")
        layout.append({"name": name, "shape": list(t.shape), "offset": offset})
        offset += arr.size
        blobs.append(arr.tobytes())
    data = b"".join(blobs)
    with open(os.path.join(a.out, "model", f"{a.run}.bin"), "wb") as f:
        f.write(data)

    cfg = model.cfg
    meta = {
        "run": a.run, "iter": ck["iter"], "best_val": round(float(ck["best_val"]), 4),
        "config": cfg.to_dict(), "head_dim": cfg.n_embd // cfg.n_head, "hidden": model.blocks[0].mlp.w1.weight.shape[0],
        "dtype": "float16", "tensors": layout, "sha256": hashlib.sha256(data).hexdigest(),
        "tokenizer": {"pattern": JS_SPLIT_PATTERN, "merges": [[x, y, i] for (x, y), i in tok.merges.items()],
                      "special_tokens": tok.special_tokens},
    }
    with open(os.path.join(a.out, "model", "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"))

    with open(os.path.join(HERE, "assets", "full_validation.json"), encoding="utf-8") as f:
        full = json.load(f)
    site = {
        "runs": {a.run: val_curve(a.run), a.other: val_curve(a.other)},
        "full_validation": full,
        "params": sum(p.numel() for p in model.parameters()),
        "embedding_map": embedding_map(model, tok),
        "cli": cli_capture(model, tok, a.run, ck),
    }
    with open(os.path.join(a.out, "data", "site.json"), "w", encoding="utf-8") as f:
        json.dump(site, f, separators=(",", ":"))
    print(f"wrote {len(data) / 1e6:.1f} MB of weights ({offset:,} numbers) and site data to {a.out}")


if __name__ == "__main__":
    main()
