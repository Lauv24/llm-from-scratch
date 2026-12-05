"""A decoder-only transformer (GPT), written from scratch in PyTorch.

Two flavours share one code path, chosen by GPTConfig:
  * "gpt2"   : learned position embeddings, LayerNorm, GELU MLP   (GPT-2, 2019)
  * "modern" : rotary position embeddings (RoPE), RMSNorm, SwiGLU MLP (LLaMA-style)

Both use pre-norm residual blocks, causal multi-head self-attention, tied
input/output embeddings and GPT-2's weight initialisation. Generation supports
a key/value cache so each new token costs one position of work, not the whole
sequence.

Only torch.nn building blocks (Linear, Embedding, Parameter) are used; attention,
the norms, RoPE and the MLPs are written out by hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 256      # maximum context length
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192
    dropout: float = 0.0
    bias: bool = False         # bias in Linear layers and LayerNorm
    norm: str = "layernorm"    # "layernorm" | "rmsnorm"
    pos: str = "learned"       # "learned" | "rope"
    mlp: str = "gelu"          # "gelu" | "swiglu"
    rope_theta: float = 10000.0

    @classmethod
    def preset(cls, flavour: str, **kw) -> "GPTConfig":
        if flavour == "gpt2":
            base = dict(norm="layernorm", pos="learned", mlp="gelu")
        elif flavour == "modern":
            base = dict(norm="rmsnorm", pos="rope", mlp="swiglu")
        else:
            raise ValueError(flavour)
        base.update(kw)
        return cls(**base)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- norms
class LayerNorm(nn.Module):
    """y = (x - mean) / sqrt(var + eps) * weight + bias, over the last dim."""

    def __init__(self, dim: int, bias: bool, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        y = (x - mean) * torch.rsqrt(var + self.eps) * self.weight
        return y + self.bias if self.bias is not None else y


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight. No centring, no bias (LLaMA)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg: GPTConfig) -> nn.Module:
    return RMSNorm(cfg.n_embd) if cfg.norm == "rmsnorm" else LayerNorm(cfg.n_embd, cfg.bias)


# ---------------------------------------------------------------------- RoPE
def rope_tables(head_dim: int, max_len: int, theta: float):
    """cos/sin tables of shape (max_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Rotate pairs (x[..., 2i], x[..., 2i+1]) by a position-dependent angle.

    x: (B, H, T, D); cos/sin: (T, D/2). Relative position then appears in q.k.
    """
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


# ----------------------------------------------------------------- attention
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.is_residual_out = True
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.use_rope = cfg.pos == "rope"
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x, rope=None, kv_cache=None, start_pos: int = 0):
        """x: (B, T, C). If kv_cache (dict) is given, keys/values of earlier
        positions are reused and the new ones appended."""
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, D)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_rope:
            cos, sin = rope
            cos, sin = cos[start_pos:start_pos + T], sin[start_pos:start_pos + T]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            if "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"], kv_cache["v"] = k, v

        S = k.shape[2]  # total key length (past + current)
        # scaled dot-product attention, by hand
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)          # (B, H, T, S)
        causal = self.mask[:, :, start_pos:start_pos + T, :S]
        att = att.masked_fill(~causal, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v                                                          # (B, H, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# ----------------------------------------------------------------------- MLP
class MLP(nn.Module):
    """GPT-2: Linear(C, 4C) -> GELU -> Linear(4C, C)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.proj.is_residual_out = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.fc(x)
        x = 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))  # GELU (tanh)
        return self.drop(self.proj(x))


class SwiGLU(nn.Module):
    """LLaMA: (SiLU(x W1) * (x W3)) W2. Hidden size 8/3 * C keeps the
    parameter count equal to the 4C GELU MLP; rounded up to a multiple of 32."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = 32 * ((hidden + 31) // 32)
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.w2.is_residual_out = True
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        a = self.w1(x)
        return self.drop(self.w2(a * torch.sigmoid(a) * self.w3(x)))


# --------------------------------------------------------------------- block
class Block(nn.Module):
    """Pre-norm residual block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = make_norm(cfg)
        self.mlp = SwiGLU(cfg) if cfg.mlp == "swiglu" else MLP(cfg)

    def forward(self, x, rope=None, kv_cache=None, start_pos: int = 0):
        x = x + self.attn(self.norm1(x), rope, kv_cache, start_pos)
        x = x + self.mlp(self.norm2(x))
        return x


# ----------------------------------------------------------------------- GPT
class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # weight tying: the output layer reuses the token embedding matrix
        self.lm_head.weight = self.tok_emb.weight

        if cfg.pos == "rope":
            cos, sin = rope_tables(cfg.n_embd // cfg.n_head, cfg.block_size, cfg.rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # GPT-2: scale the init of layers that write into the residual stream
        for m in self.modules():
            if isinstance(m, nn.Linear) and getattr(m, "is_residual_out", False):
                nn.init.normal_(m.weight, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weight counted once
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if self.pos_emb is not None:
                n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx, targets=None, kv_caches=None, start_pos: int = 0):
        B, T = idx.shape
        assert start_pos + T <= self.cfg.block_size, "sequence longer than block_size"
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(start_pos, start_pos + T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)
        rope = (self.rope_cos, self.rope_sin) if self.cfg.pos == "rope" else None
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x = block(x, rope, cache, start_pos)
        x = self.norm_f(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
            return logits, loss
        # inference: only the last position is needed
        return self.lm_head(x[:, [-1], :]), None

    def configure_optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95)):
        """AdamW; weight decay only on matrices (not on norms, biases)."""
        params = [p for p in self.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, eot_id: int | None = None, use_cache: bool = True):
        """Sample tokens autoregressively. idx: (B, T) prompt ids."""
        self.eval()
        if not use_cache:
            for _ in range(max_new_tokens):
                ctx = idx[:, -self.cfg.block_size:]
                logits, _ = self(ctx)
                nxt = self._sample(logits[:, -1, :], temperature, top_k)
                idx = torch.cat([idx, nxt], dim=1)
                if eot_id is not None and (nxt == eot_id).all():
                    break
            return idx

        kv = [dict() for _ in self.blocks]
        ctx = idx[:, -self.cfg.block_size:]
        logits, _ = self(ctx, kv_caches=kv, start_pos=0)
        pos = ctx.shape[1]
        for _ in range(max_new_tokens):
            nxt = self._sample(logits[:, -1, :], temperature, top_k)
            idx = torch.cat([idx, nxt], dim=1)
            if eot_id is not None and (nxt == eot_id).all():
                break
            if pos >= self.cfg.block_size:  # context full: restart cache on the last window
                kv = [dict() for _ in self.blocks]
                ctx = idx[:, -self.cfg.block_size:]
                logits, _ = self(ctx, kv_caches=kv, start_pos=0)
                pos = ctx.shape[1]
            else:
                logits, _ = self(nxt, kv_caches=kv, start_pos=pos)
                pos += 1
        return idx

    @staticmethod
    def _sample(logits, temperature: float, top_k: int | None):
        if temperature == 0:
            return logits.argmax(-1, keepdim=True)
        logits = logits / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)
