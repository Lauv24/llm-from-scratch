"""Byte-level BPE tokenizer, written from scratch.

Follows the GPT-2 / GPT-4 recipe (see Karpathy's minbpe lecture):
  1. Text is split into chunks with a regex (words, numbers, punctuation,
     whitespace), so merges never cross word boundaries.
  2. Each chunk is turned into its UTF-8 bytes (ids 0..255). Any string can be
     encoded, there is no "unknown" token.
  3. Training repeatedly finds the most frequent adjacent pair of ids and
     replaces it with a new id, until the vocabulary reaches the target size.
  4. Special tokens (here only <|endoftext|>) get ids after the merges and are
     never produced by merging.

Speed-ups over the naive version (same result):
  - Training works on the *unique* chunks weighted by how often they occur,
    and updates pair counts incrementally instead of recounting everything
    after each merge.
  - Encoding caches the ids of every chunk it has already seen.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import regex as re

# The GPT-4 (cl100k) split pattern.
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

EOT = "<|endoftext|>"


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    out = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _pairs(ids: list[int]) -> Counter:
    return Counter(zip(ids, ids[1:]))


class BPETokenizer:
    def __init__(self, pattern: str = GPT4_SPLIT_PATTERN):
        self.pattern = pattern
        self._re = re.compile(pattern)
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new id, in rank order
        self.special_tokens: dict[str, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ train
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn `vocab_size - 256 - 1` merges (one id is kept for <|endoftext|>)."""
        n_merges = vocab_size - 256 - 1
        assert n_merges >= 0, "vocab_size must be at least 257"

        # Special token must not take part in merges: split it out first.
        chunk_counts: Counter = Counter()
        for part in text.split(EOT):
            chunk_counts.update(self._re.findall(part))

        words = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs = list(chunk_counts.values())

        # pair -> total count, and pair -> set of word indices that contain it
        stats: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (w, f) in enumerate(zip(words, freqs)):
            for p in zip(w, w[1:]):
                stats[p] += f
                where[p].add(wi)

        merges: dict[tuple[int, int], int] = {}
        vocab = {i: bytes([i]) for i in range(256)}
        for k in range(n_merges):
            if not stats:
                break
            # most frequent pair; ties broken by the smaller pair for determinism
            pair = max(stats.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
            if stats[pair] <= 0:
                break
            new_id = 256 + k
            for wi in list(where[pair]):
                w = words[wi]
                f = freqs[wi]
                old_pairs = _pairs(w)
                nw = merge(w, pair, new_id)
                new_pairs = _pairs(nw)
                for p, c in old_pairs.items():
                    stats[p] -= c * f
                    if stats[p] <= 0:
                        del stats[p]
                    if p not in new_pairs:
                        where[p].discard(wi)
                for p, c in new_pairs.items():
                    stats[p] += c * f
                    where[p].add(wi)
                words[wi] = nw
            where.pop(pair, None)
            stats.pop(pair, None)
            merges[pair] = new_id
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
            if verbose and (k + 1) % 250 == 0:
                print(f"merge {k + 1}/{n_merges}: {pair} -> {new_id} {vocab[new_id]!r}")

        self.merges = merges
        self.vocab = vocab
        self.special_tokens = {EOT: 256 + len(merges)}
        self._cache = {}

    # ----------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # pick the pair that was learned earliest (lowest new id)
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as normal text."""
        out: list[int] = []
        for chunk in self._re.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if not allow_special or not self.special_tokens:
            return self.encode_ordinary(text)
        out: list[int] = []
        parts = text.split(EOT)
        for i, part in enumerate(parts):
            if i > 0:
                out.append(self.special_tokens[EOT])
            out.extend(self.encode_ordinary(part))
        return out

    # ----------------------------------------------------------------- decode
    def decode(self, ids: list[int]) -> str:
        inv_special = {v: k for k, v in self.special_tokens.items()}
        parts = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in inv_special:
                parts.append(inv_special[i].encode("utf-8"))
            else:
                raise ValueError(f"unknown token id {i}")
        return b"".join(parts).decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self.special_tokens[EOT]

    # ------------------------------------------------------------ save / load
    def save(self, path: str) -> None:
        data = {
            "pattern": self.pattern,
            "merges": [[a, b, i] for (a, b), i in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls(data["pattern"])
        for a, b, i in sorted(data["merges"], key=lambda m: m[2]):
            tok.merges[(a, b)] = i
            tok.vocab[i] = tok.vocab[a] + tok.vocab[b]
        tok.special_tokens = {k: int(v) for k, v in data["special_tokens"].items()}
        return tok
