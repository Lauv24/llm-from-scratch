"""Generate text from a trained checkpoint.

  python generate.py --run gpt2_6L --prompt "Once upon a time" --temperature 0.8 --top_k 50
"""

from __future__ import annotations

import argparse
import os
import time

import torch

from llm.model import GPT, GPTConfig
from llm.tokenizer import BPETokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def load(run: str, device: str):
    ck = torch.load(os.path.join(HERE, "runs", run, "ckpt.pt"), map_location=device)
    model = GPT(GPTConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--num_samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_cache", action="store_true")
    # CPU by default: generating one token at a time from a 3.5M model is dominated by per-step overhead,
    # and on the MX330 laptop the CPU was ~50x faster (see assets/generation_speed_cpu.json and _cuda.json).
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    tok = BPETokenizer.load(os.path.join(HERE, "data", "tokenizer.json"))
    model, ck = load(a.run, a.device)
    print(f"run {a.run}: iter {ck['iter']}, best val loss {ck['best_val']:.4f}\n")
    torch.manual_seed(a.seed)
    prompt = torch.tensor([tok.encode(a.prompt)], device=a.device)
    for i in range(a.num_samples):
        t0 = time.time()
        out = model.generate(prompt, a.max_new_tokens, a.temperature, a.top_k or None,
                             eot_id=tok.eot_id, use_cache=not a.no_cache)
        text = tok.decode(out[0].tolist()).replace("<|endoftext|>", "")
        n_new = out.shape[1] - prompt.shape[1]
        print(f"--- sample {i + 1} ({n_new} tokens, {n_new / (time.time() - t0):.0f} tok/s) ---\n{text.strip()}\n")


if __name__ == "__main__":
    main()
