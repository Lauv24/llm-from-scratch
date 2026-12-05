"""Train the GPT on the token files written by prepare_data.py.

Example:
  python train.py --flavour gpt2   --name gpt2_6L
  python train.py --flavour modern --name modern_6L

Writes runs/<name>/: config.json, log.csv, samples.txt, ckpt.pt (best val), last.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

from llm.model import GPT, GPTConfig
from llm.tokenizer import BPETokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--flavour", choices=["gpt2", "modern"], default="gpt2")
    # model
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=6)
    ap.add_argument("--n_embd", type=int, default=192)
    ap.add_argument("--block_size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.0)
    # optimisation
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_iters", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min_lr_frac", type=float, default=0.1)
    ap.add_argument("--warmup_iters", type=int, default=200)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    # bookkeeping
    ap.add_argument("--eval_interval", type=int, default=250)
    ap.add_argument("--eval_iters", type=int, default=50)
    ap.add_argument("--log_interval", type=int, default=25)
    ap.add_argument("--ckpt_interval", type=int, default=1000, help="save last.pt (with optimizer) every N iters")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max_minutes", type=float, default=0, help="stop early after this many minutes (0 = off)")
    return ap.parse_args()


def lr_at(it: int, a) -> float:
    """Linear warmup, then cosine decay to min_lr_frac * lr."""
    min_lr = a.lr * a.min_lr_frac
    if it < a.warmup_iters:
        return a.lr * (it + 1) / a.warmup_iters
    if it >= a.max_iters:
        return min_lr
    ratio = (it - a.warmup_iters) / max(1, a.max_iters - a.warmup_iters)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (a.lr - min_lr)


class Batches:
    def __init__(self, path: str, block: int, bs: int, device: str, seed: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block, self.bs, self.device = block, bs, device
        self.rng = np.random.default_rng(seed)

    def get(self, rng=None):
        rng = rng or self.rng
        ix = rng.integers(0, len(self.data) - self.block - 1, size=self.bs)
        x = np.stack([self.data[i:i + self.block] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + 1 + self.block] for i in ix]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x, y


@torch.no_grad()
def estimate_loss(model, loaders, eval_iters: int, seed: int) -> dict:
    """Mean loss over the same eval_iters batches every time (fixed seed)."""
    model.eval()
    out = {}
    for split, loader in loaders.items():
        rng = np.random.default_rng(seed + 1)
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = loader.get(rng)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    a = get_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(a.seed)
    data_dir = os.path.join(HERE, "data")
    meta = json.load(open(os.path.join(data_dir, "meta.json")))
    tok = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))

    out_dir = os.path.join(HERE, "runs", a.name)
    os.makedirs(out_dir, exist_ok=True)

    cfg = GPTConfig.preset(a.flavour, vocab_size=meta["vocab_size"], block_size=a.block_size,
                           n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd, dropout=a.dropout)
    model = GPT(cfg).to(device)
    opt = model.configure_optimizer(a.lr, a.weight_decay)

    start_iter, best_val = 0, float("inf")
    log_mode = "w"
    if a.resume and os.path.exists(os.path.join(out_dir, "last.pt")):
        ck = torch.load(os.path.join(out_dir, "last.pt"), map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        start_iter, best_val = ck["iter"], ck["best_val"]  # the step at ck["iter"] was not taken yet
        torch.set_rng_state(ck["torch_rng"].cpu())
        log_mode = "a"
        print(f"resumed from iter {ck['iter']}")

    train_loader = Batches(os.path.join(data_dir, "train.bin"), a.block_size, a.batch_size, device, a.seed + start_iter)
    val_loader = Batches(os.path.join(data_dir, "val.bin"), a.block_size, a.batch_size, device, a.seed)
    loaders = {"train": train_loader, "val": val_loader}

    n_params = sum(p.numel() for p in model.parameters())
    tokens_per_iter = a.batch_size * a.grad_accum * a.block_size
    run_info = {
        "args": vars(a), "model": cfg.to_dict(), "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "torch": torch.__version__,
        "params_total": n_params, "params_non_embedding": model.num_params(True),
        "tokens_per_iter": tokens_per_iter, "total_tokens": tokens_per_iter * a.max_iters,
        "train_tokens_available": meta["train_tokens"],
    }
    json.dump(run_info, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in run_info.items() if k != "args"}, indent=2))

    logf = open(os.path.join(out_dir, "log.csv"), log_mode, newline="")
    log = csv.writer(logf)
    if log_mode == "w":
        log.writerow(["iter", "tokens", "lr", "train_loss", "val_loss", "elapsed_s", "tok_per_s"])
    samples_f = open(os.path.join(out_dir, "samples.txt"), log_mode, encoding="utf-8")

    def save(path, it, with_optim=True):
        ck = {"model": model.state_dict(), "config": cfg.to_dict(), "iter": it, "best_val": best_val}
        if with_optim:  # full state, for --resume
            ck.update(optim=opt.state_dict(), torch_rng=torch.get_rng_state())
        torch.save(ck, path)

    model.train()
    t_start = time.time()
    t_last = t_start
    running = None
    steps_since = 0
    for it in range(start_iter, a.max_iters + 1):
        lr = lr_at(it, a)
        for g in opt.param_groups:
            g["lr"] = lr

        resumed_here = a.resume and it == start_iter and start_iter > 0
        if (it % a.eval_interval == 0 or it == a.max_iters) and not resumed_here:
            losses = estimate_loss(model, loaders, a.eval_iters, a.seed)
            elapsed = time.time() - t_start
            print(f"[eval] iter {it}: train {losses['train']:.4f}  val {losses['val']:.4f}  ({elapsed / 60:.1f} min)")
            log.writerow([it, it * tokens_per_iter, f"{lr:.3e}", f"{losses['train']:.4f}", f"{losses['val']:.4f}",
                          f"{elapsed:.0f}", ""])
            logf.flush()
            prompt = torch.tensor([tok.encode("Once upon a time")], device=device)
            state = torch.get_rng_state()
            torch.manual_seed(0)
            sample = model.generate(prompt, 80, temperature=0.8, top_k=50, eot_id=tok.eot_id)
            torch.set_rng_state(state)
            model.train()
            samples_f.write(f"=== iter {it} | val {losses['val']:.4f} ===\n{tok.decode(sample[0].tolist())}\n\n")
            samples_f.flush()
            if losses["val"] < best_val:
                best_val = losses["val"]
                save(os.path.join(out_dir, "ckpt.pt"), it, with_optim=False)
            if it % a.ckpt_interval == 0 or it == a.max_iters:
                save(os.path.join(out_dir, "last.pt"), it)
            if device == "cuda":
                torch.cuda.empty_cache()
            t_last = time.time()  # do not count eval time in throughput
            steps_since = 0
        if it == a.max_iters:
            break
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print(f"time budget reached at iter {it}")
            save(os.path.join(out_dir, "last.pt"), it)
            break

        opt.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            x, y = train_loader.get()
            _, loss = model(x, y)
            (loss / a.grad_accum).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
        opt.step()

        steps_since += 1
        lv = loss.item()
        running = lv if running is None else 0.9 * running + 0.1 * lv
        if it % a.log_interval == 0 and it > start_iter:
            now = time.time()
            tps = steps_since * tokens_per_iter / (now - t_last)
            t_last, steps_since = now, 0
            print(f"iter {it:5d}  loss {running:.4f}  lr {lr:.2e}  gnorm {grad_norm:.2f}  {tps:,.0f} tok/s")
            log.writerow([it, it * tokens_per_iter, f"{lr:.3e}", f"{running:.4f}", "", f"{now - t_start:.0f}", f"{tps:.0f}"])
            logf.flush()

    total = time.time() - t_start
    run_info.update({"best_val_loss": best_val, "train_minutes": round(total / 60, 1)})
    json.dump(run_info, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    print(f"done. best val loss {best_val:.4f} in {total / 60:.1f} min")


if __name__ == "__main__":
    main()
