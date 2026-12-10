# LLM from scratch: a GPT trained on a 2 GB laptop GPU

![Every word is a guess: the model writing one token at a time, with its top five guesses for one word](assets/header.svg)

**[Try it live in your browser](https://lauv24.github.io/llm-from-scratch/)**: the trained model runs on the page, written again in plain JavaScript (no libraries), and shows its top guesses for every token as it writes.

A small GPT-style language model built from first principles in Python and PyTorch: a hand-written byte-level BPE tokenizer, a decoder-only transformer, a training loop and a text generator. No Hugging Face `transformers`, no `nn.MultiheadAttention`, no `nn.TransformerDecoder`: attention, LayerNorm, RMSNorm, RoPE, GELU and SwiGLU are written out by hand and unit-tested against PyTorch's reference implementations.

It was trained on [TinyStories](https://arxiv.org/abs/2305.07759) on an **NVIDIA GeForce MX330 (2 GB)** laptop GPU, twice: once as a **GPT-2-style** model and once as a **modern (LLaMA-style)** model with the same size, data and settings, to measure what the newer architecture choices are worth.

**Results** (measured on all 27,629 held-out validation stories, 5.48M tokens; script: [`eval_full.py`](eval_full.py), numbers in [`assets/full_validation.json`](assets/full_validation.json)):

| | Validation loss (nats/token) | Perplexity | Bits per byte |
|---|---|---|---|
| Uniform guess over 4,096 tokens | 8.318 | 4,096 | – |
| Unigram counts (no context) | 5.938 | 379 | – |
| Bigram counts (previous token only) | 3.597 | 36.5 | – |
| **GPT-2-style transformer** (3.49M params) | **1.769** | **5.86** | 0.624 |
| **Modern transformer** (3.44M params) | **1.717** | **5.57** | 0.606 |

Same data, same 61.4M training tokens, same optimiser settings and the same number of non-embedding parameters: the modern variant ends with a **2.9% lower validation loss** (5% lower perplexity), and during training it reached the GPT-2 model's *final* loss after only **5,750 of 7,500 steps (about 23% fewer tokens)**.

![Training and validation loss](assets/loss_curve.png)

---

## What's inside

```
text ──► BPE tokenizer ──► token ids (vocab 4,096)
              │
              ▼
   token embedding (4096 × 192) ───────────────┐ (shared weights)
   + learned position embedding   [GPT-2]       │
              │                                 │
   ┌──────────▼──────────────────────────┐      │
   │  x = x + Attention( Norm(x) )       │      │
   │      causal, 6 heads × 32 dims      │      │
   │      [modern: RoPE on q and k]      │ × 6  │
   │  x = x + MLP( Norm(x) )             │      │
   │      GPT-2: 192→768→192, GELU       │      │
   │      modern: SwiGLU, 192→512→192    │      │
   └──────────┬──────────────────────────┘      │
              ▼                                 │
         final Norm                             │
              ▼                                 │
   output layer (192 × 4096) ◄──────────────────┘
              ▼
   next-token probabilities
   Norm = LayerNorm [GPT-2] or RMSNorm [modern]
```

| | GPT-2 style | Modern (LLaMA style) |
|---|---|---|
| Position information | learned position embeddings | rotary embeddings (RoPE) |
| Normalisation | LayerNorm | RMSNorm |
| MLP | GELU, 4× wide | SwiGLU, 8/3× wide (same parameter count) |
| Layers / heads / width / context | 6 / 6 / 192 / 256 | 6 / 6 / 192 / 256 |
| Parameters (total) | 3,492,288 | 3,443,136 |
| Parameters excluding embeddings | 2,656,704 | 2,656,704 |

The two models differ only in the three rows at the top. The ~49k extra parameters in the GPT-2 model are its position-embedding table.

Shared by both: pre-norm residual blocks, causal masking, **weight tying** (the output layer reuses the token-embedding matrix), GPT-2's initialisation (std 0.02, residual output layers scaled by 1/√(2·layers)), no biases, and a **KV cache** for generation.

### Files

| File | What it does |
|---|---|
| [`llm/tokenizer.py`](llm/tokenizer.py) | Byte-level BPE: GPT-4 regex pre-split, `train` / `encode` / `decode` / `save` / `load`, `<\|endoftext\|>` special token. Training counts pairs incrementally over unique chunks (same result as the naive algorithm, which a test checks). |
| [`llm/model.py`](llm/model.py) | Attention, LayerNorm, RMSNorm, RoPE, GELU MLP, SwiGLU, blocks, GPT, AdamW parameter groups, sampling with temperature / top-k and a KV cache. |
| [`prepare_data.py`](prepare_data.py) | Downloads TinyStories (first 200 MB of the train file + the official validation file), trains the tokenizer and writes `train.bin` / `val.bin`. |
| [`train.py`](train.py) | Training loop: random 256-token windows, AdamW, warmup + cosine learning-rate decay, gradient clipping, gradient accumulation, fixed-batch validation, checkpoints, `--resume`, CSV log, a sample at every evaluation. |
| [`generate.py`](generate.py) | Generate text from a checkpoint; `--guesses` shows token boundaries and the candidates the model weighed. |
| [`eval_full.py`](eval_full.py) | Scores trained models on the entire validation set. |
| [`baselines.py`](baselines.py) | Count-based unigram and bigram models on the same tokens, as a reference point. |
| [`bench.py`](bench.py) | Measures training speed and GPU memory for a model size. |
| [`bench_generate.py`](bench_generate.py) | Measures generation speed with and without the KV cache. |
| [`progress.py`](progress.py) | Live progress bar for a training run. |
| [`plot.py`](plot.py), [`make_report.py`](make_report.py) | Loss chart, results table and samples in [`assets/`](assets/), all generated from the run logs. |
| [`export_web.py`](export_web.py) | Exports the model (float16), tokenizer, run logs and a word-embedding map for the web page. |
| [`docs/`](docs/) | The live page (GitHub Pages): [`docs/js/gpt.js`](docs/js/gpt.js) is the tokenizer and transformer in JavaScript, run in a Web Worker. |
| [`make_header.py`](make_header.py) | Draws the animated header above from a real `--guesses` run. |
| [`tests/`](tests/) | 33 tests (see below). |

---

## Data and tokenizer

- **TinyStories V2 (GPT-4 generated)**, by Eldan & Li (2023), licence CDLA-Sharing-1.0. Short stories using words a 3–4-year-old knows. The paper showed that models under 10M parameters can write coherent English when trained on it. Popular alternatives like Tiny Shakespeare give mostly word salad at this size (nanoGPT's README reports a validation loss of about 1.88 at the character level for its small CPU model, "and therefore also worse samples").
- Used: **256,006 training stories (199 MB)** and the official **27,629 validation stories (21 MB)**.
- **Tokenizer:** 3,839 merges learned from the first 20 MB of training text in 22 seconds. Vocabulary 4,096 (256 bytes + 3,839 merges + `<|endoftext|>`), about **4.1 bytes per token**.
- **Tokens:** 51.1M for training, 5.5M for validation.

## Training setup

| Setting | Value |
|---|---|
| Batch | 16 sequences × 256 tokens, 2 gradient-accumulation steps = 8,192 tokens per update |
| Updates | 7,500 (61.4M tokens, about 1.2 passes over the training tokens) |
| Optimiser | AdamW, β = (0.9, 0.95), weight decay 0.1 on matrices only |
| Learning rate | 1e-3, linear warmup over 300 steps, cosine decay to 1e-4 |
| Gradient clipping | 1.0 |
| Precision | fp32 (Pascal GPUs have no fast fp16) |
| Validation | the same 50 × 16 × 256 tokens from the held-out stories every 250 steps |
| Hardware | NVIDIA GeForce MX330 2 GB, Intel i5-10210U, 8 GB RAM, Windows 11, PyTorch 2.7.1 + CUDA 11.8 |

## Results

All numbers below come from the run logs (`runs/*/log.csv`, `assets/results.json`); nothing is estimated or hand-edited.

During training, validation loss was measured every 250 steps on the same fixed sample of 50 × 16 × 256 ≈ 205k validation tokens (fast enough to run often). The final models were then scored once on the full validation set (table at the top). The fixed sample turned out slightly harder than the full set (1.790 vs 1.769 for GPT-2 style, 1.739 vs 1.717 for modern), but the gap between the two models is the same on both: 0.051 nats.

### Validation loss during training (fixed 205k-token sample)

| Step (tokens) | 250 (2M) | 1,000 (8M) | 2,000 (16M) | 4,000 (33M) | 6,000 (49M) | 7,500 (61M) |
|---|---|---|---|---|---|---|
| GPT-2 style | 3.975 | 2.580 | 2.194 | 1.951 | 1.828 | **1.790** |
| Modern | 3.478 | 2.363 | 2.089 | 1.888 | 1.776 | **1.739** |

The modern model is ahead at every evaluation after the starting point. Its lead is largest early on (0.50 nats at step 250) and narrows to about 0.05 nats by the end, which fits the usual picture: RoPE and SwiGLU mostly make learning more sample-efficient at this scale, rather than unlocking a different end point. Training and validation loss stay close for both models (no overfitting: 61M tokens is only ~1.2 passes over the data).

Bits per byte (loss in bits divided by the 4.09 UTF-8 bytes per validation token) can be compared roughly with models that use other tokenizers. The loss values themselves are only comparable between models that share this tokenizer.

### Sample outputs

Prompt `Once upon a time`, temperature 0.8, top-k 50, seed 1234. These are the first sample for that prompt, not picked from several. All 8 samples (4 prompts × 2 models) are in [`assets/samples.md`](assets/samples.md).

**GPT-2 style:**
> Once upon a time, there was a little girl named Sue. Sue was a very pretty girl. She loved to play with her toys and help her mom in the yard. One day, Sue wanted to make a big cake for their mom.
> Sue asked her mom, "Can I help you make the cake?" Her mom said, "Of course, Sue. Let's make the cake together." They made a big cake with cake. Sue was very happy. […]

**Modern:**
> Once upon a time, there was a little girl named Lily. She lived in a pretty house with her mommy and daddy. Lily had a big, red ball that she loved to play with.
> One day, Lily's ball rolled to the park. Lily was very happy. She thought her friends would be the best ball of the park. So, she took the big, red ball and her small, red ball.
> Lily and her friends played together all day. They rolled the ball and rolled it in the wind. They had so much fun. In the end, Lily and her friends had a great day at the park. They knew they would have many more fun days together.

Both models write grammatical sentences, keep a character's name for a whole short story, use dialogue with correct quotation marks, and end stories with a moral, like the training data. Their mistakes are typical of a 3.5M-parameter model: they lose track of who is who in longer stories (in one GPT-2 sample "Lily" turns into "Max" halfway), repeat phrases ("the bird and the bird"), and sometimes say things that make no sense ("They made a big cake with cake").

### Compute

| | GPT-2 style | Modern |
|---|---|---|
| Training speed on a cool GPU (`bench.py`, batch 16) | 11,240 tokens/s | 12,071 tokens/s |
| Median logged speed over the whole run | 4,221 tokens/s | 2,844 tokens/s |
| Logged training time (including evaluation) | 3.9 h | 6.6 h |
| Peak GPU memory (batch 16 × 256) | ~1.0 GB | ~1.0 GB |

The gap between the first two rows is the laptop, not the model: the MX330 runs at ~11–12k tokens/s for a few minutes, then the laptop overheats and throttles to 2–4k tokens/s. The modern run was slower overall only because it ran through hotter hours. Both runs were interrupted several times (shutdowns, sleep, restarts) and resumed from their last checkpoint with `--resume`; checkpoints are written every 250 steps, so at most 250 steps were ever repeated. **Generation speed** (`bench_generate.py`, modern model, 200 tokens, greedy):

| Device | With KV cache | Without KV cache | Speed-up |
|---|---|---|---|
| CPU (i5-10210U, throttled) | 88.5 tokens/s | 26.9 tokens/s | **3.3×** |
| GPU (MX330, throttled) | 1.7 tokens/s | 1.6 tokens/s | 1.06× |

On the CPU, the KV cache works as intended: each new token only processes one position instead of the whole sequence. On this laptop's GPU, generating one token means dozens of tiny GPU calls, and the overheated CPU can't issue them fast enough, so the GPU is much slower than the CPU and the cache barely matters. That's why `generate.py` defaults to the CPU. The generation times listed in [`assets/samples.md`](assets/samples.md) come from that slow GPU path, so ignore them as a speed measure.

---

## Tests

```
pytest tests     # 33 passed (the 4 browser tests need Node.js)
```

- **Tokenizer:** encode→decode returns the original text for English, Unicode, emoji, numbers and odd whitespace; merges compress text; the special token works and can be disabled; the fast trainer learns exactly the same merges as the naive algorithm; save/load gives identical encodings.
- **Model:** attention output shapes; the hand-written attention equals `torch.nn.functional.scaled_dot_product_attention`; **changing a future token never changes earlier outputs** (causal mask); LayerNorm/RMSNorm equal PyTorch's formulas; RoPE scores depend only on relative position; the loss at initialisation is close to ln(vocab); weight tying shares memory; **KV-cache generation gives the same tokens as recomputing everything**; each model can memorise one batch (a standard sanity check); the two variants have matching parameter counts.
- **Browser model:** the JavaScript tokenizer gives the same ids as the Python one (Unicode, emoji, contractions, odd whitespace, the special token); its next-token logits match PyTorch to within 0.002 on the same float16 weights; float16 keeps the model's top guesses; the exported weights match the checkpoint.

## How to run

```powershell
# 1. Environment (PyTorch: pick the build for your GPU/driver; CPU works too, slowly)
python -m venv C:\venvs\llm
C:\venvs\llm\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu118   # or plain `pip install torch`
pip install numpy regex matplotlib pytest

# 2. Data + tokenizer (downloads ~220 MB, takes a few minutes)
python prepare_data.py
python baselines.py

# 3. Tests
pytest tests

# 4. Train (about 1.5 hours per model on an MX330 when it is not overheating)
python train.py --name gpt2_6L   --flavour gpt2   --batch_size 16 --grad_accum 2 --max_iters 7500 --warmup_iters 300
python train.py --name modern_6L --flavour modern --batch_size 16 --grad_accum 2 --max_iters 7500 --warmup_iters 300
#    interrupted? add --resume to continue from runs/<name>/last.pt

# 5. Generate (the two trained models are included in runs/*/ckpt.pt, 14 MB each,
#    with the tokenizer in data/tokenizer.json, so this works right after step 1, without training)
python generate.py --run modern_6L --prompt "Once upon a time" --temperature 0.8 --top_k 50
python generate.py --run modern_6L --guesses     # alternate tokens underlined, plus the top-5 candidates

# 6. Rebuild the chart, results and samples in assets/
python make_report.py gpt2_6L modern_6L
python eval_full.py gpt2_6L modern_6L    # full validation-set scores

# 7. Rebuild the web page's model and data, and the README header
python export_web.py && python make_header.py
python -m http.server -d docs 8000      # then open http://localhost:8000
```

## What I learned

- **Tokenization decides a lot.** Word-level vocabularies can't spell new words; characters waste the model's tiny context. Byte-level BPE gets both: any text can be encoded, and frequent words become single tokens (about 4.1 bytes per token here). Counting pairs over *unique* chunks weighted by frequency, and updating counts only where a merge happened, trained the 4,096-token vocabulary in 22 seconds instead of minutes — and a test proves it learns exactly the same merges as the slow algorithm.
- **Attention is small, the details around it matter.** The attention math is a few lines. What made training work were the details from GPT-2: pre-norm blocks, scaled initialisation of residual layers, weight tying (saves 786k parameters, over a fifth of this model), decaying only the weight matrices, warmup, then cosine decay and gradient clipping.
- **Test the parts a model hides.** Bugs in a transformer usually don't crash, they just make the loss a bit worse. Tests that compare hand-written code with PyTorch's reference (attention, norms), check that future tokens can't leak into the past, and check that the KV cache gives the same tokens as full recomputation caught real issues early (a non-contiguous `view`, a test that accidentally measured the input token).
- **Measure before choosing a size.** A benchmark of speed and memory on the actual GPU (2 GB, ~1.2 GB usable) and the "about 20 tokens per parameter" rule of thumb led to ~3.5M parameters for ~60M training tokens. A wider model did not fit in memory at all.
- **Fair comparisons need identical everything else.** Matching the SwiGLU hidden size (8/3 × width) to the GELU MLP's parameter count, and using the same seed, data, schedule and evaluation batches, is what makes the 0.05-nat difference believable.
- **Real hardware is messy.** The GPU needed an older PyTorch build (CUDA 11.8) because of an old driver; the laptop throttles to a quarter of its speed when hot; and the two runs were interrupted seven times (shutdowns, sleep, restarts and one planned pause so the laptop could be used). Resumable checkpoints (including the optimiser and random-number state), backups, and logs that survive restarts turned these from disasters into pauses. Two resume bugs were found and fixed along the way (random-number state loaded onto the GPU, and duplicated log rows after a resume).

## Limitations and next steps

- It is a 3.5M-parameter model trained on simple children's stories: it can't answer questions, follow instructions or write about other topics. That is the expected result of pre-training only.
- Each architecture was trained once (one seed). The difference is consistent at all 30 evaluations after the start and on the full validation set, but a few seeds would give an error bar.
- Only about 200 MB of the 2.2 GB TinyStories training file was used, to fit the laptop.
- Next steps that would fit this hardware: a learning-rate sweep, a few seeds per variant, and an instruction-tuning stage on a small question-answer dataset.


## References

- Andrej Karpathy, *Let's build GPT: from scratch, in code, spelled out* (video) and [nanoGPT](https://github.com/karpathy/nanoGPT)
- Andrej Karpathy, *Let's build the GPT Tokenizer* (video) and [minbpe](https://github.com/karpathy/minbpe)
- Andrej Karpathy, *Let's reproduce GPT-2 (124M)* (video): initialisation, AdamW, warmup + cosine schedule, gradient clipping
- Sebastian Raschka, *Build a Large Language Model (From Scratch)* and [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
- Eldan & Li, [*TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*](https://arxiv.org/abs/2305.07759) (2023)
- Vaswani et al., *Attention Is All You Need* (2017); Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019)
- Su et al., *RoFormer* (RoPE, 2021); Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019); Shazeer, *GLU Variants Improve Transformer* (2020); Touvron et al., *LLaMA* (2023)
- freeCodeCamp courses: *Create a Large Language Model from Scratch with Python* (Elliot Arledge) and *Code an LLM From Scratch – Theory to RLHF* (Vivek Kalyanarangan)

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Training data: TinyStories by Eldan & Li, CDLA-Sharing-1.0 (not included in this repository; `prepare_data.py` downloads it).
