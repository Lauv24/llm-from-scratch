// The trained model, running in the browser: the same tokenizer and transformer as llm/,
// written again in plain JavaScript. No libraries. tests/test_web.py checks it against PyTorch.
//
// Weights come from export_web.py (float16, decoded to float32 here). Only the "modern" flavour
// is implemented: RoPE, RMSNorm, SwiGLU, no biases, tied input/output embedding.

// ---------------------------------------------------------------- tokenizer
export class Tokenizer {
  constructor(tk) {
    this.re = new RegExp(tk.pattern, 'gu');
    this.ranks = new Map();                       // (a, b) -> new id; a lower id was learned earlier
    this.vocab = [];
    for (let i = 0; i < 256; i++) this.vocab[i] = Uint8Array.of(i);
    for (const [a, b, id] of [...tk.merges].sort((x, y) => x[2] - y[2])) {
      this.ranks.set(a * 65536 + b, id);
      const va = this.vocab[a], vb = this.vocab[b], v = new Uint8Array(va.length + vb.length);
      v.set(va); v.set(vb, va.length); this.vocab[id] = v;
    }
    this.special = tk.special_tokens;
    this.eot = tk.special_tokens['<|endoftext|>'];
    this.enc = new TextEncoder();
    this.dec = new TextDecoder('utf-8');
    this.cache = new Map();
  }

  encodeChunk(chunk) {
    const hit = this.cache.get(chunk);
    if (hit) return hit;
    let ids = Array.from(this.enc.encode(chunk));
    while (ids.length >= 2) {
      let best = -1, bestId = Infinity;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
        if (r !== undefined && r < bestId) { bestId = r; best = i; }
      }
      if (best < 0) break;
      const a = ids[best], b = ids[best + 1], out = [];
      for (let i = 0; i < ids.length; i++) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { out.push(bestId); i++; }
        else out.push(ids[i]);
      }
      ids = out;
    }
    if (this.cache.size < 50000) this.cache.set(chunk, ids);
    return ids;
  }

  encode(text) {
    const out = [];
    text.split('<|endoftext|>').forEach((part, i) => {
      if (i > 0) out.push(this.eot);
      for (const m of part.matchAll(this.re)) out.push(...this.encodeChunk(m[0]));
    });
    return out;
  }

  bytes(ids) {
    const parts = ids.map(i => i === this.eot ? this.enc.encode('<|endoftext|>') : this.vocab[i]);
    const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }

  decode(ids) { return this.dec.decode(this.bytes(ids)); }
}

// ------------------------------------------------------------------ weights
function halfToFloat(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  return out;
}

// -------------------------------------------------------------------- model
export class GPT {
  constructor(meta, buffer) {
    const c = meta.config;
    this.C = c.n_embd; this.H = c.n_head; this.D = meta.head_dim; this.L = c.n_layer;
    this.V = c.vocab_size; this.T = c.block_size; this.F = meta.hidden;
    const all = halfToFloat(new Uint16Array(buffer)), w = {};
    for (const t of meta.tensors) w[t.name] = all.subarray(t.offset, t.offset + t.shape.reduce((a, b) => a * b, 1));
    this.w = w;
    // RoPE tables: angle(pos, i) = pos / theta^(2i / D), for i < D/2
    const half = this.D / 2;
    this.cos = new Float32Array(this.T * half); this.sin = new Float32Array(this.T * half);
    for (let p = 0; p < this.T; p++) for (let i = 0; i < half; i++) {
      const a = p / Math.pow(c.rope_theta, (2 * i) / this.D);
      this.cos[p * half + i] = Math.cos(a); this.sin[p * half + i] = Math.sin(a);
    }
    // scratch buffers, reused every step
    const C = this.C;
    this.x = new Float32Array(C); this.h = new Float32Array(C); this.qkv = new Float32Array(3 * C);
    this.y = new Float32Array(C); this.o = new Float32Array(C); this.a = new Float32Array(this.F);
    this.b = new Float32Array(this.F); this.att = new Float32Array(this.T); this.logits = new Float32Array(this.V);
    this.reset();
  }

  reset() {   // empty key/value cache
    this.pos = 0;
    this.k = Array.from({ length: this.L }, () => new Float32Array(this.T * this.C));
    this.v = Array.from({ length: this.L }, () => new Float32Array(this.T * this.C));
  }

  static matvec(W, x, out, rows, cols) {     // out = W x, W is (rows, cols) row-major like nn.Linear.weight
    for (let r = 0; r < rows; r++) {
      let s = 0; const o = r * cols;
      for (let i = 0; i < cols; i++) s += W[o + i] * x[i];
      out[r] = s;
    }
  }

  static rmsnorm(x, w, out) {
    let ss = 0; for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
    const k = 1 / Math.sqrt(ss / x.length + 1e-5);
    for (let i = 0; i < x.length; i++) out[i] = x[i] * k * w[i];
  }

  // Feed one token at the next position; returns the logits for the token after it.
  step(token) {
    const { C, H, D, F, w, x, h, qkv, y, o, a, b, att } = this, p = this.pos, half = D / 2;
    if (p >= this.T) throw new Error('context is full (256 tokens)');
    x.set(w.tok_emb.subarray(token * C, token * C + C));
    for (let l = 0; l < this.L; l++) {
      GPT.rmsnorm(x, w[`b${l}.norm1`], h);
      GPT.matvec(w[`b${l}.qkv`], h, qkv, 3 * C, C);
      // rotate q and k pairs (2i, 2i+1) of every head by the position's angles
      for (let hd = 0; hd < H; hd++) for (let i = 0; i < half; i++) {
        const cs = this.cos[p * half + i], sn = this.sin[p * half + i];
        for (const base of [0, C]) {
          const j = base + hd * D + 2 * i, x1 = qkv[j], x2 = qkv[j + 1];
          qkv[j] = x1 * cs - x2 * sn; qkv[j + 1] = x1 * sn + x2 * cs;
        }
      }
      const K = this.k[l], Vc = this.v[l];
      K.set(qkv.subarray(C, 2 * C), p * C); Vc.set(qkv.subarray(2 * C, 3 * C), p * C);
      // causal attention: this position looks at positions 0..p
      const scale = 1 / Math.sqrt(D);
      for (let hd = 0; hd < H; hd++) {
        const qo = hd * D; let mx = -Infinity;
        for (let t = 0; t <= p; t++) {
          let s = 0; const ko = t * C + qo;
          for (let i = 0; i < D; i++) s += qkv[qo + i] * K[ko + i];
          att[t] = s * scale; if (att[t] > mx) mx = att[t];
        }
        let sum = 0; for (let t = 0; t <= p; t++) { att[t] = Math.exp(att[t] - mx); sum += att[t]; }
        for (let i = 0; i < D; i++) y[qo + i] = 0;
        for (let t = 0; t <= p; t++) {
          const pr = att[t] / sum, vo = t * C + qo;
          for (let i = 0; i < D; i++) y[qo + i] += pr * Vc[vo + i];
        }
      }
      GPT.matvec(w[`b${l}.proj`], y, o, C, C);
      for (let i = 0; i < C; i++) x[i] += o[i];
      // SwiGLU: w2( silu(w1 h) * w3 h )
      GPT.rmsnorm(x, w[`b${l}.norm2`], h);
      GPT.matvec(w[`b${l}.w1`], h, a, F, C);
      GPT.matvec(w[`b${l}.w3`], h, b, F, C);
      for (let i = 0; i < F; i++) a[i] = a[i] / (1 + Math.exp(-a[i])) * b[i];
      GPT.matvec(w[`b${l}.w2`], a, o, C, F);
      for (let i = 0; i < C; i++) x[i] += o[i];
    }
    GPT.rmsnorm(x, w.norm_f, h);
    GPT.matvec(w.tok_emb, h, this.logits, this.V, C);     // tied output layer
    this.pos++;
    return this.logits;
  }
}

// --------------------------------------------------------------- sampling
export function rng(seed) {                 // mulberry32: small, seeded, good enough for sampling
  let s = seed >>> 0;
  return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// Temperature, then keep the top_k logits, then sample. Returns the pick and the ranked candidates.
export function sample(logits, temperature, topK, rand) {
  const idx = [];                         // the top_k ids, best first, in one pass
  for (let i = 0; i < logits.length; i++) {
    if (idx.length === topK && logits[i] <= logits[idx[topK - 1]]) continue;
    let j = idx.length < topK ? idx.length : topK - 1;
    while (j > 0 && logits[idx[j - 1]] < logits[i]) { if (j < topK) idx[j] = idx[j - 1]; j--; }
    idx[j] = i;
  }
  const mx = logits[idx[0]] / temperature;
  const ex = idx.map(i => Math.exp(logits[i] / temperature - mx)), sum = ex.reduce((s, e) => s + e, 0);
  const probs = ex.map(e => e / sum);
  let r = rand(), k = 0;
  while (k < probs.length - 1 && (r -= probs[k]) > 0) k++;
  return { id: idx[k], p: probs[k], rank: k, candidates: idx.map((id, j) => [id, probs[j]]) };
}
