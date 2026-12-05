"""Measure training throughput (tokens/second) for a model size on this machine.

  python bench.py --device cpu --n_layer 6 --n_embd 192 --batch_size 16
"""
import argparse
import time

import torch

from llm.model import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--flavours", nargs="+", default=["gpt2", "modern"])
ap.add_argument("--n_layer", type=int, default=6)
ap.add_argument("--n_head", type=int, default=6)
ap.add_argument("--n_embd", type=int, default=192)
ap.add_argument("--block_size", type=int, default=256)
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--steps", type=int, default=5)
a = ap.parse_args()

for fl in a.flavours:
    torch.manual_seed(0)
    m = GPT(GPTConfig.preset(fl, vocab_size=4096, block_size=a.block_size, n_layer=a.n_layer,
                             n_head=a.n_head, n_embd=a.n_embd)).to(a.device)
    opt = m.configure_optimizer(1e-3, 0.1)
    x = torch.randint(0, 4096, (a.batch_size, a.block_size), device=a.device)
    for i in range(a.steps + 1):
        if i == 1:
            if a.device == "cuda":
                torch.cuda.synchronize()
            t = time.time()
        _, loss = m(x, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if a.device == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t) / a.steps
    mem = f", peak GPU mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MB" if a.device == "cuda" else ""
    n = sum(p.numel() for p in m.parameters())
    print(f"{fl:6s} {n / 1e6:.2f}M params  {a.batch_size * a.block_size / dt:,.0f} tok/s  ({dt * 1000:.0f} ms/step){mem}")
