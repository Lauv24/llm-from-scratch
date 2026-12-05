import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm.tokenizer import BPETokenizer, EOT, merge  # noqa: E402

TEXT = (
    "Once upon a time, there was a little girl named Lily. She loved to play outside. "
    "One day, Lily saw a big red ball. She was very happy! " * 20
    + EOT
    + "Tom had a dog. The dog liked to run and jump. Tom and the dog were best friends. " * 20
)


@pytest.fixture(scope="module")
def tok():
    t = BPETokenizer()
    t.train(TEXT, vocab_size=300)
    return t


def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1]


def test_vocab_size_and_special(tok):
    assert tok.vocab_size == 300
    assert tok.eot_id == 299
    assert len(tok.merges) == 299 - 256


@pytest.mark.parametrize("s", [
    "",
    "hello world",
    "Lily saw a big red ball.",
    "Unicode: café, naïve, 日本語, emoji 🙂🚀",
    "numbers 1234567 and   multiple   spaces\n\nnew lines\t tabs",
    "text the tokenizer never saw: xyzzy quux!",
])
def test_roundtrip(tok, s):
    assert tok.decode(tok.encode(s)) == s


def test_compresses(tok):
    s = "Once upon a time, there was a little girl named Lily."
    # only 43 merges were learned, so expect a modest but real compression
    assert len(tok.encode(s)) < 0.7 * len(s.encode("utf-8"))


def test_special_token(tok):
    ids = tok.encode("Lily played." + EOT + "Tom ran.")
    assert ids.count(tok.eot_id) == 1
    assert tok.decode(ids) == "Lily played." + EOT + "Tom ran."
    # with allow_special=False the marker is just ordinary text
    assert tok.eot_id not in tok.encode(EOT, allow_special=False)


def test_merges_stay_inside_chunks(tok):
    # every learned token decodes to bytes that do not straddle a word + space boundary
    for i, b in tok.vocab.items():
        if i < 256:
            continue
        s = b.decode("utf-8", errors="ignore")
        assert not (s.strip() and s.endswith(" ") and len(s.strip()) > 0), repr(s)


def test_naive_equivalence():
    """The fast incremental trainer must learn the same merges as the naive algorithm."""
    from collections import Counter
    text = TEXT[:2000]
    fast = BPETokenizer()
    fast.train(text, vocab_size=280)

    chunks = fast._re.findall(text.replace(EOT, ""))
    words = [list(c.encode("utf-8")) for c in chunks]
    naive = {}
    for k in range(280 - 257):
        stats = Counter()
        for w in words:
            stats.update(zip(w, w[1:]))
        pair = max(stats.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
        words = [merge(w, pair, 256 + k) for w in words]
        naive[pair] = 256 + k
    # EOT splitting changes chunk boundaries only at one point; compare on text without it
    fast2 = BPETokenizer()
    fast2.train(text.replace(EOT, ""), vocab_size=280)
    assert fast2.merges == naive


def test_save_load(tok, tmp_path):
    p = tmp_path / "tok.json"
    tok.save(str(p))
    t2 = BPETokenizer.load(str(p))
    s = "Lily and Tom played with the big red ball." + EOT
    assert t2.encode(s) == tok.encode(s)
    assert t2.decode(t2.encode(s)) == s
    assert t2.vocab_size == tok.vocab_size
