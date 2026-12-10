// Runs the model off the page's main thread, so the page stays smooth while it computes.
//   in : {type:'load'} | {type:'write', id, prompt, maxTokens, temperature, topK, seed} | {type:'stop'}
//   out: {type:'progress', loaded, total} | {type:'ready', info} | {type:'prompt', id, tokens}
//        {type:'step', id, t, p, rank, top:[[text, p]x5]} | {type:'done', id, reason} | {type:'error', message}
import { Tokenizer, GPT, sample, rng } from './gpt.js';

let tok = null, model = null, meta = null, current = 0;

async function fetchWithProgress(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = +res.headers.get('content-length') || 0, reader = res.body.getReader(), parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); loaded += value.length;
    postMessage({ type: 'progress', loaded, total });
  }
  const out = new Uint8Array(loaded); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}

async function load() {
  meta = await (await fetch(new URL('../model/meta.json', import.meta.url))).json();
  const buf = await fetchWithProgress(new URL(`../model/${meta.run}.bin`, import.meta.url));
  tok = new Tokenizer(meta.tokenizer);
  model = new GPT(meta, buf);
  // what the "how a guess is made" section shows, computed by the model itself
  const ids = tok.encode('Lily wanted to'), C = model.C, last = ids[ids.length - 1];
  model.reset(); let logits; for (const i of ids) logits = model.step(i);
  const s = sample(logits, 0.8, 50, () => 0.5);
  postMessage({ type: 'ready', info: {
    run: meta.run, iter: meta.iter, bestVal: meta.best_val, vocab: meta.config.vocab_size, width: C,
    how: { tokens: ids.map(i => [tok.decode([i]), i]), embedding: Array.from(model.w.tok_emb.subarray(last * C, last * C + 32)),
           top: s.candidates.slice(0, 5).map(([i, p]) => [tok.decode([i]), p]) } } });
}

function write({ id, prompt, maxTokens, temperature, topK, seed }) {
  current = id;
  const ids = tok.encode(prompt).slice(-(model.T - maxTokens));
  postMessage({ type: 'prompt', id, tokens: ids.map(i => tok.decode([i])) });
  model.reset();
  let logits; for (const i of ids) logits = model.step(i);
  const rand = rng(seed);
  let n = 0;
  const next = () => {
    if (current !== id) return;                                   // a newer request replaced this one
    const s = sample(logits, temperature, topK, rand);
    postMessage({ type: 'step', id, t: tok.decode([s.id]), eot: s.id === tok.eot, p: s.p, rank: s.rank,
                  top: s.candidates.slice(0, 5).map(([i, p]) => [tok.decode([i]), p]) });
    n++;
    if (s.id === tok.eot) return postMessage({ type: 'done', id, reason: 'end' });
    if (n >= maxTokens || model.pos >= model.T) return postMessage({ type: 'done', id, reason: 'length' });
    logits = model.step(s.id);
    setTimeout(next, 0);                                          // let 'stop' or a new prompt arrive between tokens
  };
  next();
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') await load();
    else if (data.type === 'write') write(data);
    else if (data.type === 'stop') current = 0;
  } catch (e) { postMessage({ type: 'error', message: String(e && e.message || e) }); }
};
