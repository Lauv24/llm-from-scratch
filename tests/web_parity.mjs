// Used by tests/test_web.py: runs the browser model under Node and prints JSON for Python to compare.
//   node tests/web_parity.mjs <docs dir> <input json>
// input: {"texts": [...], "prompts": [...]}  ->  output: {"tokens": [[ids]...], "logits": [[V floats]...]}
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Tokenizer, GPT } from '../docs/js/gpt.js';

const [docs, input] = process.argv.slice(2);
const meta = JSON.parse(readFileSync(join(docs, 'model', 'meta.json'), 'utf8'));
const bin = readFileSync(join(docs, 'model', `${meta.run}.bin`));
const tok = new Tokenizer(meta.tokenizer);
const model = new GPT(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const job = JSON.parse(readFileSync(input, 'utf8'));

const out = { tokens: job.texts.map(t => tok.encode(t)), decoded: job.texts.map(t => tok.decode(tok.encode(t))), logits: [] };
for (const p of job.prompts) {
  model.reset();
  let logits;
  for (const id of tok.encode(p)) logits = model.step(id);
  out.logits.push(Array.from(logits, v => +v.toFixed(5)));
}
process.stdout.write(JSON.stringify(out));
