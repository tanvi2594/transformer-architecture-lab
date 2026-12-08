# transformer-architecture-lab

> A tiny, **readable** GPT you can actually understand — built from scratch in
> PyTorch, heavily commented, and friendly to laptops (yes, your MacBook too).

[![CI](https://github.com/varad-more/nanogpt-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/varad-more/nanogpt-from-scratch/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/varad-more/nanogpt-from-scratch/blob/main/notebooks/walkthrough.ipynb)

A complete, **from-scratch** GPT-style (decoder-only Transformer) language model —
no training frameworks, no Hugging Face `Trainer`, no Lightning. Just PyTorch and
~1,300 lines of heavily-commented code you can read in an afternoon and run on the
hardware you already own.

The model is **modern** (the same building blocks as Llama/Mistral): rotary
position embeddings (RoPE), RMSNorm, a SwiGLU MLP, and a KV-cache for fast
generation — each added as a small, measured step you can follow in the git
history. Text goes through a from-scratch **byte-level BPE** tokenizer, so it
round-trips *any* UTF-8 (emoji, accents, code) losslessly.

---

## Highlights

- 🧱 **A modern LLM stack, from scratch** — RoPE, RMSNorm, SwiGLU and a KV-cache
  (the Llama / Mistral recipe), in plain PyTorch with no training framework.
- 📊 **Every change is measured.** A controlled A/B (same data, seed and params)
  shows RoPE cutting validation loss **3.608 → 3.436** and converging in **under
  half the steps** — reproducible straight from the git history.
- ⚡ **KV-cache → ~3.8× faster generation** (50 → 189 tok/s on Apple Silicon),
  bit-for-bit identical output, with a **sliding window** for unbounded sampling.
- 🔤 **Byte-level BPE tokenizer** that round-trips *any* UTF-8 (emoji, accents, code).
- 🛠️ **Real tooling** — standalone `eval.py` (loss / perplexity / bits-per-char),
  checkpoint **resume**, CSV logging + a plot script, a **pytest** suite, and
  **GitHub Actions CI** across Python 3.9–3.12.
- 💻 **Runs anywhere** (CUDA / Apple Silicon MPS / CPU) with an annotated
  **[Colab notebook](https://colab.research.google.com/github/varad-more/nanogpt-from-scratch/blob/main/notebooks/walkthrough.ipynb)** for a guided tour.

<p align="center">
  <img src="assets/demo.gif" alt="The model generating Shakespeare-style text" width="640"><br>
  <sub>The 11M model generating text after training on TinyShakespeare (<code>sample.py</code>, temperature 0.8).</sub>
</p>

<details>
<summary>Regenerate the demo as a real terminal recording with <a href="https://github.com/charmbracelet/vhs">vhs</a></summary>

Save as `demo.tape` and run `vhs demo.tape` (after `pip install -r requirements.txt`):

```tape
Output assets/demo.gif
Set Shell bash
Set FontSize 16
Set Width 1000
Set Height 680
Set Theme "Dracula"
Set Padding 20

Type "python sample.py --prompt 'ROMEO:' --max_new_tokens 140 --temperature 0.8"
Sleep 500ms
Enter
Sleep 12s
```

</details>

---

## Who this is for

This repo is for **learning**, not for training a chatbot. Reach for it if you want to:

- 📖 **Understand** exactly what happens inside `model(x)` — every line is commented.
- 🧪 **Train a real (small) model** end-to-end on a laptop in minutes.
- 🔬 **Experiment** with architecture and sampling and *measure* the effect.
- 🧱 **Use it as a base** for your own tweaks (new datasets, new components).

It is intentionally small and runs on a single consumer GPU, an Apple Silicon Mac
(MPS), or plain CPU.

---

## Quickstart

> 🚀 **Prefer a guided, explained tour?** Open the
> [**Colab notebook**](https://colab.research.google.com/github/varad-more/nanogpt-from-scratch/blob/main/notebooks/walkthrough.ipynb)
> — it trains a model end-to-end with explanations, on a free GPU, no setup.

```bash
# 1. Install dependencies (PyTorch 2.0+ and NumPy)
pip install -r requirements.txt

# 2. Download the dataset (~1 MB of Shakespeare)
python data/download.py

# 3. Train (auto-detects CUDA / Apple Silicon / CPU)
python train.py                       # consumer GPU defaults
python train.py --device mps          # Apple Silicon Mac
python train.py --device cpu          # CPU only

# 4. Generate text from your trained model
python sample.py --prompt "ROMEO:"
```

Training writes the best checkpoint to `out/ckpt.pt`; `sample.py` loads it.

> New here? Read [`model.py`](model.py) top-to-bottom — it *is* the tutorial.

---

## Choosing settings for your hardware

The defaults target a single consumer GPU. On a laptop, scale the model down —
pick the row that matches your machine:

| Machine | Command |
|---|---|
| **Consumer GPU (e.g. A10G)** | `python train.py` |
| **Apple Silicon Mac (M1–M4)** | `python train.py --device mps --n_layer 4 --n_head 4 --n_embd 128 --block_size 128 --batch_size 16 --max_iters 2000 --lr_decay_iters 2000` |
| **CPU-only laptop** | `python train.py --device cpu --n_layer 3 --n_head 4 --n_embd 96 --block_size 64 --batch_size 8 --max_iters 1000 --lr_decay_iters 1000` |

Every hyperparameter is a CLI flag (see [Configuration](#configuration)), so you
can dial the model up or down to fit your hardware.

---

## Handling common situations

| Situation | What to do |
|---|---|
| **Out of memory (OOM)** | Lower `--batch_size` and/or `--block_size`. Keep the *effective* batch size up with gradient accumulation: `--batch_size 8 --grad_accum_steps 8` (= 64). |
| **Run interrupted / want to train longer** | Resume from the saved checkpoint (restores weights, optimizer state, step and LR schedule): `python train.py --init_from out/ckpt.pt --max_iters 4000`. |
| **Too slow on a Mac** | Pass `--device mps` and shrink `--n_layer` / `--n_embd` / `--block_size`. MPS runs in float32 — that's expected (mixed precision only helps CUDA). |
| **Overfitting** (val loss rises while train falls) | This dataset is tiny, so the model memorizes. Raise `--dropout` (try 0.2–0.3), shrink the model, or stop earlier. Best-val checkpointing already keeps the best step. |
| **Want different randomness in samples** | Tune sampling (see below). |
| **Changed `--vocab_size` and nothing happened** | The encoded cache is keyed on vocab size — pass `--rebuild` to re-tokenize. |
| **`torch.compile` errors on Mac/CPU** | `--compile` is CUDA-only here and is ignored elsewhere. |

### Sampling strategies

`sample.py` (and `GPT.generate`) generate one token at a time. Control the output with:

| Knob | Effect |
|---|---|
| `--temperature` | Scales logits before softmax. `<1` = focused/repetitive, `>1` = creative/random, `0` = greedy (deterministic). |
| `--top_k` | Sample only from the `k` most likely tokens. |
| `--top_p` | **Nucleus** sampling: smallest set of tokens whose cumulative probability exceeds `p`. |

```bash
python sample.py --prompt "To be, or not to be" \
    --num_samples 3 --temperature 0.9 --top_k 200 --top_p 0.95
```

Generation uses a **KV-cache** by default (≈3.8× faster, identical output); toggle
it off with `generate(..., use_cache=False)`.

---

## Reproducing the results

All numbers below were measured on an **Apple Silicon MacBook** (MPS backend,
float32, PyTorch 2.8) and are reproducible with a fixed seed. Validation loss is
reported in **nats/token** and, because that depends on the tokenizer, also as
tokenizer-independent **bits-per-character (BPC)**.

**Setup:** TinyShakespeare (1,115,394 chars) · byte-level BPE, vocab 1024 →
459,760 tokens (2.43 chars/token) · 90/10 train/val split · model 6 layers, 6
heads, `n_embd` 384, block 256 → **11.02M params**.

Run the reference configuration:

```bash
python data/download.py
python train.py --device mps --vocab_size 1024 --n_layer 6 --n_head 6 --n_embd 384 \
  --block_size 256 --batch_size 32 --max_iters 1000 --lr_decay_iters 1000 \
  --learning_rate 5e-4 --min_lr 5e-5 --dropout 0.2 --weight_decay 0.1 \
  --eval_interval 100 --eval_iters 40 --seed 1337
```

**Expected:** best **val loss ≈ 3.34** (perplexity ≈ 28, **≈ 2.07 bits/char**) around
iter ~900, saved to `out/ckpt.pt`. Measure any checkpoint precisely with `eval.py`:

```bash
python eval.py                 # -> loss ~3.34 | perplexity ~28 | ~2.07 bits/char
```

<p align="center">
  <img src="assets/training_curve.png" alt="Training curve: train and val loss vs iteration" width="620"><br>
  <sub>11M model · byte-level tokenizer · dropout 0.2 · 1000-iter cosine schedule.</sub>
</p>

> **Tuning note.** Annealing the cosine LR over the full run (`lr_decay_iters` =
> `max_iters` = 1000) reaches a *lower* minimum than the 2000-iter schedule used
> for the A/B below — **val 3.34 vs 3.40** — because the LR is already small
> through the iter-600–900 valley, so the model settles in instead of stepping
> past it. Raising dropout above 0.2, by contrast, only over-regularizes — so the
> **LR schedule**, not more dropout, was the re-tune win.

The same seed reproduces the run on a given machine; small differences across
machines/backends are normal for floating-point.

### Modernizing the architecture (the measured story)

Starting from a GPT-2-era baseline, each modern component was added as its own
change — **same data, same 11M config, same seed** — so the effect is isolated:

| Step | Change | Best val ↓ | bits/char | Notes |
|---|---|---:|---:|---|
| baseline | learned absolute positions | 3.608 | 2.05 | best @ iter 1800 |
| + RoPE | rotary positions (drop `wpe`) | **3.436** | **1.95** | converges in <½ the steps |
| + RMSNorm | RMSNorm replaces LayerNorm | **3.433** | **1.95** | within noise; simpler & cheaper |
| + SwiGLU | gated SwiGLU MLP (param-matched) | 3.453 | 1.96 | overfits this 1 MB corpus |

> These four rows were measured with the earlier **char-level** tokenizer. The
> repo now ships a **byte-level** tokenizer; `eval.py` measures the current model
> at **val loss ~3.40 / ~2.1 bits/char**. Byte-level compresses this ASCII corpus
> slightly less at vocab 1024 (2.43 vs 2.54 chars/token) — the price of
> round-tripping *any* UTF-8 input. The within-tokenizer story (RoPE helps,
> RMSNorm neutral, SwiGLU overfits) is unchanged.

**Takeaways:**

- **RoPE drove the real gain** and converged faster — relative position is an
  easier inductive bias, and it adds zero parameters.
- **RMSNorm** matched LayerNorm on loss; its payoff is being simpler and cheaper.
- **SwiGLU** is the modern standard but is *more expressive*, so on a corpus this
  small it overfits faster (best @ iter 600, then val climbs). It pays off with
  more data; the best result *here* is RoPE + RMSNorm (3.433).
- **Regularization, not scale, is the lever on tiny data** — an 11M model
  memorizes 0.4M tokens, so dropout/early-stopping matter more than size.

<details>
<summary>Sample from the trained model (prompt <code>"ROMEO:"</code>, temperature 0.8, top-k 200)</summary>

```
ROMEO:
I am quit in post to my son and thee.

RIVERS:
Away, whose maids are one sin, than here's the
shemmled in him. He that slave I can instruct
myetty himself; but he's not worthy, we may
fertend it: if I may go with her banishment,
I'll make you frail my brother's young Richard.
```

The model reproduces Shakespeare's *form* (speaker labels, dialogue, archaic
diction) but not long-range meaning — expected at this scale.
</details>

### More benchmarks

**Generation speed (KV-cache)** — 240 tokens from the 11M model on Apple Silicon
(MPS, float32):

| Mode | Throughput | Time | Output |
|---|---:|---:|---|
| no cache (recompute each step) | 50 tok/s | 4.80 s | — |
| **KV-cache** | **189 tok/s** | **1.27 s** | bit-identical |

**Tokenizer compression** — byte-level BPE on TinyShakespeare (higher chars/token
= more compression; the 256-byte base costs some compression at small vocab and
converges as vocab grows):

| Vocab | Tokens | chars/token |
|---:|---:|---:|
| 256 (raw bytes) | 1,115,394 | 1.00 |
| 512 | 575,345 | 1.94 |
| 1024 | 459,760 | 2.43 |
| 2048 | 388,514 | 2.87 |

---

## How it works

A GPT is a stack of identical Transformer blocks that predict the next token:

```
   token ids ──► token embedding ──►┌────────────────────┐
                                    │  Transformer block  │  × N layers
                                    │   RMSNorm            │
                                    │   Self-Attention     │── (+ residual)  ← RoPE on Q,K
                                    │   RMSNorm            │
                                    │   MLP (SwiGLU)       │── (+ residual)
                                    └─────────┬───────────┘
                                              ▼
                                        final RMSNorm
                                              ▼
                                  LM head (weights tied to token embedding)
                                              ▼
                                    logits over the vocabulary
```

- **Embeddings + RoPE** — tokens become learned vectors; *position* is injected by
  rotating queries/keys inside attention, so attention reads **relative** distance.
- **Attention** — `softmax(QKᵀ/√d_head + causal mask)·V`, via
  `F.scaled_dot_product_attention` (Flash Attention kernels when available).
- **Pre-norm blocks** — `x = x + Attn(RMSNorm(x))`, then `x = x + MLP(RMSNorm(x))`.
- **SwiGLU MLP** — a gated feed-forward net, `SiLU(x·W_gate) ⊙ (x·W_up) → W_down`.
- **Weight tying** — the input embedding and output (LM head) share one matrix.

Every one of these is explained in the comments of [`model.py`](model.py).

---

## Project layout

```
nanogpt-from-scratch/
├── model.py            # GPT model + GPTConfig (RoPE, RMSNorm, SwiGLU, KV-cache)
├── tokenizer.py        # Trainable byte-level BPE tokenizer (pure stdlib)
├── train.py            # Training loop: AdamW, cosine LR, AMP, grad clip, eval
├── sample.py           # Load a checkpoint and generate text
├── eval.py             # Measure a checkpoint: loss / perplexity / bits-per-char
├── plot.py             # Plot the training curve from metrics.csv
├── notebooks/          # walkthrough.ipynb — annotated Colab tutorial
├── data/download.py    # Downloads TinyShakespeare -> data/tinyshakespeare/
├── tests/              # pytest suite (model + tokenizer)
├── .github/workflows/  # CI: runs pytest on every push / PR
├── requirements.txt    # Runtime deps (torch, numpy)
└── AGENTS.md           # Handoff notes for AI coding agents
```

---

## Testing & CI

A small, fast suite runs on CPU in seconds (no GPU needed):

```bash
pip install -r requirements-dev.txt
pytest -q
```

It covers the tokenizer (lossless round-trip incl. unicode/emoji, compression, save/load) and the
model (forward/backward, weight tying, generation, KV-cache ↔ full-forward
equivalence, RoPE properties, RMSNorm, SwiGLU param-match). **GitHub Actions** runs
it on Python 3.9 / 3.11 / 3.12 for every push and pull request.

---

## Configuration

Defaults (set in `GPTConfig` / `train.py`, all overridable as flags):

| Flag | Default | Meaning |
|---|---|---|
| `--vocab_size` | 1024 | BPE target vocabulary size |
| `--block_size` | 256 | Context length (tokens) |
| `--n_layer` / `--n_head` / `--n_embd` | 6 / 6 / 384 | Model shape (`n_embd` must divide by `n_head`) |
| `--dropout` | 0.2 | Dropout probability |
| `--batch_size` | 64 | Sequences per micro-batch |
| `--grad_accum_steps` | 1 | Micro-batches per optimizer step |
| `--max_iters` | 5000 | Total training iterations |
| `--learning_rate` / `--min_lr` | 3e-4 / 3e-5 | Peak / final LR (cosine decay) |
| `--warmup_iters` / `--lr_decay_iters` | 100 / 5000 | LR schedule |
| `--weight_decay` / `--grad_clip` | 0.1 / 1.0 | Regularization / stability |
| `--device` / `--dtype` | `auto` / `auto` | `cuda` / `mps` / `cpu`; precision |
| `--seed` | 1337 | Reproducibility |

---

## Limitations & roadmap

This is a **teaching** repo, so a few things are deliberately simple:

- **Small scale.** The models are tiny and the default corpus (TinyShakespeare,
  ~1 MB) is too small to reward much capacity — perfect for learning, not for a
  capable chatbot. For a larger byte-level benchmark, `python data/download.py
  --dataset enwik8` is wired up (it's 100 MB — use `--bytes` for a laptop slice,
  then `train.py --data_dir data/enwik8`).
- **Single device.** No multi-GPU / distributed training — one CUDA / MPS / CPU
  device at a time.

Generation is **unbounded**: a sliding-window KV-cache keeps the last `block_size`
tokens, and RoPE's relative positions stay valid as the window slides, so you can
sample far past the training context at a fixed cost per token.

See [AGENTS.md](AGENTS.md) for a deeper handoff (architecture, conventions,
gotchas, and remaining ideas).

---

## Acknowledgements

Inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) and
[minbpe](https://github.com/karpathy/minbpe), and the papers
[*Attention Is All You Need*](https://arxiv.org/abs/1706.03762),
[*RoFormer (RoPE)*](https://arxiv.org/abs/2104.09864),
[*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467), and
[*GLU Variants Improve Transformer (SwiGLU)*](https://arxiv.org/abs/2002.05202).
Reimplemented from scratch for learning.

## License

[MIT](LICENSE) © 2026 Varad More
#   t r a n s f o r m e r - a r c h i t e c t u r e - l a b  
 