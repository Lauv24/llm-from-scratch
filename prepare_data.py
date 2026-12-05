"""Download part of TinyStories, train the BPE tokenizer, and write token files.

TinyStories (Eldan & Li, 2023, arXiv:2305.07759) is a set of short stories
written by GPT-4 using words a 3-4 year old knows. Its authors showed that
models under 10M parameters can learn to write coherent English from it.
Licence: CDLA-Sharing-1.0. Source: huggingface.co/datasets/roneneldan/TinyStories

Only the first --train_mb megabytes of the 2.2 GB training file are downloaded
(HTTP range request). The official validation file is used as the held-out set.

Outputs in data/:
  tinystories_train.txt, tinystories_valid.txt   raw text
  tokenizer.json                                  learned merges
  train.bin, val.bin                              uint16 token ids
  meta.json                                       sizes and stats
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

import numpy as np

from llm.tokenizer import BPETokenizer, EOT

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
TRAIN_URL = BASE + "TinyStoriesV2-GPT4-train.txt"
VALID_URL = BASE + "TinyStoriesV2-GPT4-valid.txt"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def download(url: str, path: str, max_bytes: int | None = None) -> None:
    if os.path.exists(path):
        print(f"exists: {path}")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "llm-from-scratch/0.1"})
    if max_bytes:
        req.add_header("Range", f"bytes=0-{max_bytes - 1}")
    print(f"downloading {url} ({'first %d MB' % (max_bytes // 2**20) if max_bytes else 'full'})")
    with urllib.request.urlopen(req) as r, open(path, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    print(f"  saved {os.path.getsize(path) / 2**20:.1f} MB")


def clean(text: str) -> str:
    """Keep only complete stories (a range download cuts the last one) and
    normalise the whitespace around the <|endoftext|> separators."""
    text = text[: text.rfind(EOT) + len(EOT)] if EOT in text else text
    stories = [s.strip() for s in text.split(EOT)]
    stories = [s for s in stories if s]
    return EOT.join(stories) + EOT


def encode_file(tok: BPETokenizer, text: str, out_path: str) -> int:
    """Encode in ~4 MB pieces cut at story boundaries, to keep memory low."""
    t0 = time.time()
    total = 0
    piece = 4 * 2**20
    with open(out_path, "wb") as f:
        start = 0
        while start < len(text):
            end = text.find(EOT, min(start + piece, len(text)))
            end = len(text) if end < 0 else end + len(EOT)
            arr = np.array(tok.encode(text[start:end]), dtype=np.uint16)
            arr.tofile(f)
            total += len(arr)
            start = end
            print(f"\r  {out_path}: {start / len(text):6.1%}  {total:,} tokens", end="", flush=True)
    print(f"\n  {out_path}: {total:,} tokens in {time.time() - t0:.0f}s")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_mb", type=int, default=200, help="MB of the train file to download")
    ap.add_argument("--vocab_size", type=int, default=4096)
    ap.add_argument("--tok_train_mb", type=float, default=20, help="MB of text used to learn merges")
    args = ap.parse_args()
    assert args.vocab_size <= 65536, "uint16 storage"

    os.makedirs(DATA, exist_ok=True)
    train_txt = os.path.join(DATA, "tinystories_train.txt")
    valid_txt = os.path.join(DATA, "tinystories_valid.txt")
    download(TRAIN_URL, train_txt, args.train_mb * 2**20)
    download(VALID_URL, valid_txt)

    with open(train_txt, encoding="utf-8", errors="ignore") as f:  # range cut may split a UTF-8 char
        train = clean(f.read())
    with open(valid_txt, encoding="utf-8", errors="ignore") as f:
        valid = clean(f.read())
    print(f"train: {train.count(EOT):,} stories, {len(train) / 2**20:.1f} MB | "
          f"valid: {valid.count(EOT):,} stories, {len(valid) / 2**20:.1f} MB")

    tok_path = os.path.join(DATA, "tokenizer.json")
    tok = BPETokenizer()
    t0 = time.time()
    sample = train[: int(args.tok_train_mb * 2**20)]
    print(f"training BPE tokenizer (vocab {args.vocab_size}) on {len(sample) / 2**20:.1f} MB ...")
    tok.train(sample, args.vocab_size, verbose=True)
    tok.save(tok_path)
    tok_time = time.time() - t0
    print(f"  done in {tok_time:.0f}s, vocab_size={tok.vocab_size}")

    n_train = encode_file(tok, train, os.path.join(DATA, "train.bin"))
    n_val = encode_file(tok, valid, os.path.join(DATA, "val.bin"))

    meta = {
        "dataset": "roneneldan/TinyStories (TinyStoriesV2-GPT4), CDLA-Sharing-1.0",
        "train_bytes": len(train.encode("utf-8")),
        "valid_bytes": len(valid.encode("utf-8")),
        "train_stories": train.count(EOT),
        "valid_stories": valid.count(EOT),
        "vocab_size": tok.vocab_size,
        "eot_id": tok.eot_id,
        "train_tokens": n_train,
        "val_tokens": n_val,
        "bytes_per_token": round(len(train.encode("utf-8")) / n_train, 3),
        "tokenizer_train_mb": args.tok_train_mb,
        "tokenizer_train_seconds": round(tok_time, 1),
    }
    with open(os.path.join(DATA, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
