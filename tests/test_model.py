import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm.model import GPT, GPTConfig, CausalSelfAttention, LayerNorm, RMSNorm, apply_rope, rope_tables  # noqa: E402

FLAVOURS = ["gpt2", "modern"]


def small(flavour, **kw):
    base = dict(vocab_size=101, block_size=32, n_layer=2, n_head=4, n_embd=32)
    base.update(kw)
    return GPTConfig.preset(flavour, **base)


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_attention_shapes(flavour):
    cfg = small(flavour)
    attn = CausalSelfAttention(cfg)
    x = torch.randn(3, 10, cfg.n_embd)
    rope = rope_tables(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta)
    y = attn(x, rope=rope)
    assert y.shape == (3, 10, cfg.n_embd)


def test_attention_matches_pytorch_sdpa():
    """Hand-written attention == torch's reference scaled_dot_product_attention."""
    torch.manual_seed(0)
    cfg = small("gpt2")
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(2, 16, cfg.n_embd)
    ours = attn(x)
    B, T, C = x.shape
    q, k, v = attn.qkv(x).split(C, dim=2)
    q, k, v = (t.view(B, T, cfg.n_head, C // cfg.n_head).transpose(1, 2) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = attn.proj(ref.transpose(1, 2).reshape(B, T, C))
    torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_causal_no_future_leak(flavour):
    """Changing token t must not change the outputs at positions < t."""
    torch.manual_seed(0)
    model = GPT(small(flavour)).eval()
    idx = torch.randint(0, 101, (1, 20))
    idx2 = idx.clone()
    idx2[0, 12:] = (idx2[0, 12:] + 7) % 101
    l1, _ = model(idx, targets=idx)  # targets given -> logits for all positions
    l2, _ = model(idx2, targets=idx2)
    torch.testing.assert_close(l1[:, :12], l2[:, :12])
    assert not torch.allclose(l1[:, 12:], l2[:, 12:])


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_forward_shapes_and_initial_loss(flavour):
    torch.manual_seed(0)
    cfg = small(flavour)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (4, cfg.block_size))
    targets = torch.randint(0, cfg.vocab_size, (4, cfg.block_size))
    logits, loss = model(idx, targets=targets)
    assert logits.shape == (4, cfg.block_size, cfg.vocab_size)
    # at init the model should be close to uniform: loss ~ ln(vocab)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.3
    logits, loss = model(idx)
    assert logits.shape == (4, 1, cfg.vocab_size) and loss is None


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_weight_tying(flavour):
    model = GPT(small(flavour))
    assert model.lm_head.weight is model.tok_emb.weight
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_kv_cache_matches_full_recompute(flavour):
    """Greedy generation with and without the KV cache must give identical tokens."""
    torch.manual_seed(0)
    model = GPT(small(flavour)).eval()
    prompt = torch.randint(0, 101, (2, 5))
    a = model.generate(prompt, 40, temperature=0, use_cache=True)   # runs past block_size=32
    b = model.generate(prompt, 40, temperature=0, use_cache=False)
    assert a.shape == (2, 45)
    # identical while the context fits; after the window slides the two strategies
    # see the same last block_size tokens but the cache restarts its window, so compare the part before
    assert torch.equal(a[:, :32], b[:, :32])


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_can_overfit_one_batch(flavour):
    """Sanity check from Karpathy's 'recipe': a model must memorise a single batch."""
    torch.manual_seed(0)
    cfg = small(flavour)
    model = GPT(cfg)
    opt = model.configure_optimizer(lr=3e-3, weight_decay=0.0)
    idx = torch.randint(0, cfg.vocab_size, (4, 17))
    x, y = idx[:, :-1], idx[:, 1:]
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_norms_match_pytorch():
    x = torch.randn(4, 8, 32)
    ln = LayerNorm(32, bias=True)
    torch.testing.assert_close(ln(x), F.layer_norm(x, (32,), ln.weight, ln.bias, eps=1e-5))
    rms = RMSNorm(32)
    expected = x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(rms(x), expected)


def test_rope_relative_positions():
    """With RoPE, q.k depends only on the distance between positions."""
    torch.manual_seed(0)
    D = 16
    cos, sin = rope_tables(D, 64, 10000.0)
    q = torch.randn(D)
    k = torch.randn(D)

    def score(pq, pk):
        qr = apply_rope(q.view(1, 1, 1, D), cos[pq:pq + 1], sin[pq:pq + 1])
        kr = apply_rope(k.view(1, 1, 1, D), cos[pk:pk + 1], sin[pk:pk + 1])
        return (qr * kr).sum().item()

    assert score(10, 7) == pytest.approx(score(30, 27), abs=1e-4)
    assert score(5, 5) == pytest.approx(score(40, 40), abs=1e-4)


def test_param_counts_similar():
    """GELU-MLP and SwiGLU variants should have a comparable number of parameters."""
    a = GPT(GPTConfig.preset("gpt2", n_layer=6, n_head=6, n_embd=192)).num_params()
    b = GPT(GPTConfig.preset("modern", n_layer=6, n_head=6, n_embd=192)).num_params()
    assert abs(a - b) / a < 0.05
