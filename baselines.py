"""Simple count-based baselines on the same tokens, so the transformer's
validation loss has something honest to be compared with.

  unigram: P(next) = how often each token appears in train  (no context)
  bigram:  P(next | previous token), add-k smoothed          (1 token of context)

Both are fitted on train.bin and scored on val.bin, in nats per token
(the same unit as the model's cross-entropy loss).
"""

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = os.path.join(HERE, "data")
    V = json.load(open(os.path.join(d, "meta.json")))["vocab_size"]
    train = np.fromfile(os.path.join(d, "train.bin"), dtype=np.uint16).astype(np.int64)
    val = np.fromfile(os.path.join(d, "val.bin"), dtype=np.uint16).astype(np.int64)

    uni = np.bincount(train, minlength=V).astype(np.float64) + 1.0
    uni /= uni.sum()
    unigram = -np.log(uni[val]).mean()

    k = 0.01
    big = np.zeros((V, V), dtype=np.float64)
    np.add.at(big, (train[:-1], train[1:]), 1.0)
    big += k
    big /= big.sum(1, keepdims=True)
    bigram = -np.log(big[val[:-1], val[1:]]).mean()

    out = {"uniform": float(np.log(V)), "unigram": float(unigram), "bigram_add0.01": float(bigram)}
    print(json.dumps(out, indent=2))
    os.makedirs(os.path.join(HERE, "assets"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "assets", "baselines.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
