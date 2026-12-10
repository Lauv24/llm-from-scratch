"""Generate text from a trained checkpoint.

  python generate.py --run gpt2_6L --prompt "Once upon a time" --temperature 0.8 --top_k 50
  python generate.py --run modern_6L --guesses      # also show the model's top guesses as it writes
"""

from __future__ import annotations

import argparse
import os
import sys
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


@torch.no_grad()
def write_with_guesses(model, tok, prompt: str, max_new_tokens: int, temperature: float, top_k: int | None,
                       device: str = "cpu", on_step=None) -> list[dict]:
    """Sample like GPT.generate (temperature, then top-k), recording each pick and the top 5 candidates.

    Returns one dict per new token: {"id", "t" (text), "p" (its probability), "rank" (0 = top guess), "top"}.
    """
    ids = tok.encode(prompt)[-(model.cfg.block_size - max_new_tokens):]
    kv = [dict() for _ in model.blocks]
    logits, _ = model(torch.tensor([ids], device=device), kv_caches=kv, start_pos=0)
    pos, steps = len(ids), []
    for _ in range(max_new_tokens):
        z = logits[0, -1] / temperature
        if top_k:
            v, ix = z.topk(min(top_k, z.numel()))
        else:
            v, ix = z.sort(descending=True)
        probs = torch.softmax(v, -1)
        k = int(torch.multinomial(probs, 1))
        nxt = int(ix[k])
        step = {"id": nxt, "t": tok.decode([nxt]), "p": float(probs[k]), "rank": k,
                "top": [[tok.decode([int(ix[j])]), float(probs[j])] for j in range(min(5, len(ix)))]}
        steps.append(step)
        if on_step:
            on_step(step)
        if nxt == tok.eot_id or pos >= model.cfg.block_size:
            break
        logits, _ = model(torch.tensor([[nxt]], device=device), kv_caches=kv, start_pos=pos)
        pos += 1
    return steps


class Ink:
    """ANSI styling when writing to a colour terminal; plain text otherwise (or with NO_COLOR set)."""

    def __init__(self, stream=sys.stdout):
        self.on = stream.isatty() and not os.environ.get("NO_COLOR")
        if self.on and os.name == "nt":
            os.system("")                                  # turns on ANSI handling in the Windows console

    def __call__(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text


def show_guesses(steps: list[dict], ink: Ink, n: int = 3) -> str:
    """The n least certain picks, each with the five candidates the model weighed."""
    picks = sorted((s for s in steps if s["t"] != "<|endoftext|>"), key=lambda s: s["top"][0][1])[:n]
    lines = [ink("2", "least certain picks (the model's top 5 at that point):")]
    for s in sorted(picks, key=steps.index):
        cands = "  ".join(ink("1;38;5;208", f"{w.strip() or repr(w)} {p:.0%}") if w == s["t"] else f"{w.strip() or repr(w)} {p:.0%}"
                          for w, p in s["top"])
        lines.append(f"  {s['t'].strip()!r:>12}  {cands}")
    return "\n".join(lines)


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
    ap.add_argument("--guesses", action="store_true",
                    help="stream tokens (alternately underlined; picks that were not the top guess in orange) "
                         "and list the least certain picks with the candidates the model weighed")
    # CPU by default: generating one token at a time from a 3.5M model is dominated by per-step overhead,
    # and on the MX330 laptop the CPU was ~50x faster (see assets/generation_speed_cpu.json and _cuda.json).
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    tok = BPETokenizer.load(os.path.join(HERE, "data", "tokenizer.json"))
    model, ck = load(a.run, a.device)
    print(f"run {a.run}: iter {ck['iter']}, best val loss {ck['best_val']:.4f}\n")
    torch.manual_seed(a.seed)

    if a.guesses:
        ink = Ink()
        for i in range(a.num_samples):
            print(f"--- sample {i + 1} ---")
            sys.stdout.write(ink("2", a.prompt))
            count = [0]

            def emit(s):
                if s["t"] == "<|endoftext|>":
                    return
                style = ";".join(c for c in ("4" if count[0] % 2 else "", "38;5;208" if s["rank"] else "") if c)
                sys.stdout.write(ink(style, s["t"]) if style else s["t"])
                sys.stdout.flush()
                count[0] += 1

            t0 = time.time()
            steps = write_with_guesses(model, tok, a.prompt, a.max_new_tokens, a.temperature, a.top_k or None,
                                       a.device, emit)
            print(f"\n{ink('2', f'({len(steps)} tokens, {len(steps) / (time.time() - t0):.0f} tok/s)')}")
            print(show_guesses(steps, ink) + "\n")
        return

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
