# AGENTS.md — handoff for AI coding agents

Context and conventions for an AI agent picking up this repo. Human-facing docs
live in [README.md](README.md); this file is the operational brief. Last updated
**2026-06-17**.

---

## 1. What this project is

`nanogpt-from-scratch` is an **educational, from-scratch GPT** (decoder-only
Transformer) in PyTorch. Goals, in priority order:

1. **Readability** — the code *is* the tutorial. Heavy comments, no training
   frameworks (no HF `Trainer`, no Lightning). Favor clarity over cleverness.
2. **Runs on low compute** — must work on the maintainer's Apple-Silicon MacBook
   (MPS), a single consumer GPU, or CPU. No multi-GPU assumptions.
3. **Honest, measured changes** — architecture changes ship as small PRs, each
   with a measured A/B result added to the README.

Public MIT repo: `github.com/varad-more/nanogpt-from-scratch`.

## 2. Current state (as of 2026-06-17)

The model is a **modern, Llama-style** decoder. All four modernization steps plus
CI are on `main`:

| Component | Status | Where |
|---|---|---|
| KV-cache (fast generation) | ✅ | `model.py` `CausalSelfAttention` / `GPT.generate` |
| RoPE (rotary positions) | ✅ | `model.py` `RotaryEmbedding`, `apply_rotary` |
| RMSNorm (vs LayerNorm) | ✅ | `model.py` `RMSNorm` |
| SwiGLU MLP (vs GELU) | ✅ | `model.py` `MLP` |
| CI (pytest on push/PR) | ✅ | `.github/workflows/ci.yml` |

**Git note:** these were developed as a stack of PRs (#1–#5). On GitHub the
stacked PRs merged into each other's *feature branches* instead of `main`
(a common stacked-PR pitfall), so only KV-cache reached `main` via PR #1. The
rest were brought to `main` by a **local merge on 2026-06-17 that has not been
pushed** — run `git push origin main` to publish. The `feat/*` branches on
origin have tangled merge history and can be deleted once `main` is pushed.

## 3. File map

| File | Role |
|---|---|
| `model.py` | The whole model: `GPTConfig`, `RotaryEmbedding`/`apply_rotary`, `RMSNorm`, `CausalSelfAttention` (KV-cache + RoPE), `MLP` (SwiGLU), `Block`, `GPT` (incl. `generate`). |
| `tokenizer.py` | `ByteBPETokenizer` — pure-stdlib **byte-level** BPE (base vocab = 256 bytes; lossless on any UTF-8), GPT-2-style pre-tokenization with a catch-all, versioned `save`/`load`, plus `train`/`encode`/`decode`. |
| `train.py` | Framework-free loop: data prep + caching, AdamW (decoupled WD groups), cosine LR + warmup, grad clip/accum, `torch.amp` (CUDA only), periodic eval, best-val checkpointing. |
| `sample.py` | Loads `out/ckpt.pt` + tokenizer, generates with temp/top-k/top-p. |
| `eval.py` | Standalone eval of a checkpoint on a split: loss / perplexity / bits-per-char (decodes the split to get chars/token). |
| `plot.py` | Plot the train/val curve from `<out_dir>/metrics.csv` to a PNG (matplotlib, dev dep). |
| `notebooks/walkthrough.ipynb` | Annotated Colab tutorial (clones repo, trains, evals, samples, plots). Colab badge in README points here on `main`. |
| `data/download.py` | Fetches TinyShakespeare → `data/tinyshakespeare/input.txt`. |
| `tests/` | `pytest` suite (model + tokenizer), CPU-only, runs in seconds. |

## 4. How to run (verify your changes)

The maintainer's virtualenv is at `.venv/` (Python 3.9.6, torch 2.8, numpy 2.0).
Use it directly:

```bash
.venv/bin/python -m pytest -q            # full suite — must stay green (22 tests)
.venv/bin/python data/download.py        # one-time dataset fetch
# fast smoke train (CPU, ~1 min):
.venv/bin/python train.py --device cpu --n_layer 2 --n_embd 64 --block_size 64 \
    --batch_size 8 --max_iters 200 --eval_interval 100 --lr_decay_iters 200
.venv/bin/python sample.py --prompt "ROMEO:" --max_new_tokens 200
```

Reference (paper-style) run — TinyShakespeare, 11.02M params, seed 1337:

```bash
.venv/bin/python train.py --device mps --vocab_size 1024 --n_layer 6 --n_head 6 \
  --n_embd 384 --block_size 256 --batch_size 32 --max_iters 2000 \
  --lr_decay_iters 2000 --learning_rate 5e-4 --min_lr 5e-5 --dropout 0.2 \
  --weight_decay 0.1 --eval_interval 200 --eval_iters 40 --seed 1337
```

## 5. Measured results (reproducible, MPS/float32)

Same data/config/seed; validation loss in nats/token and bits-per-char (BPC):

| Architecture | Best val ↓ | BPC | Note |
|---|---:|---:|---|
| baseline (learned abs positions) | 3.608 | 2.05 | best @ iter 1800 |
| + RoPE | 3.436 | 1.95 | best @ iter 800; main win |
| + RMSNorm | 3.433 | 1.95 | ≈ neutral; simpler/cheaper |
| + SwiGLU (current default) | 3.453 | 1.96 | overfits @ iter 600 on this 1 MB corpus |

- **Best on this corpus: RoPE+RMSNorm = 3.433 / 1.95 BPC.** SwiGLU is correct/modern
  but over-capacity for TinyShakespeare → memorizes faster.
- KV-cache: **~3.8× faster** generation (50→189 tok/s) with **bit-identical** greedy output.
- Tokenizer compression (vocab 1024): 1.12M chars → 0.44M tokens (2.54 chars/token).

## 6. Conventions (follow these)

- **Commits OMIT the `Co-Authored-By` trailer.** Maintainer preference — do not add it.
- **One change = one small PR**, each with a measured README result where relevant.
- Match the surrounding **heavy-comment style**; the code teaches.
- Keep **MPS/CPU in float32**; `torch.amp` autocast + `GradScaler` are CUDA-only on purpose.
- Support **all of CUDA / MPS / CPU** — never assume a backend.
- Don't commit datasets/caches/checkpoints: `data/**/*.bin`, `data/**/input.txt`,
  `tokenizer.json`, `out/`, `*.pt` are git-ignored (regenerated by download+train).

## 7. Gotchas (real, observed on this project)

- **MPS thermal throttling.** Back-to-back training runs roughly halve throughput
  (~18k → ~8k tok/s). Don't read perf regressions from sustained runs.
- **Mixed precision is a no-op on MPS** — fp32 vs fp16/bf16 were within noise; the
  AMP win is CUDA Tensor-Core-specific. Keep MPS/CPU float32.
- **Block-buffered logs.** Training stdout redirected to a file buffers in ~8 KB
  chunks, so a long run's log can look empty mid-run. Use the process clock /
  checkpoint mtime to gauge progress, or `tee` to a TTY.
- **Checkpoints are architecture-specific.** `state_dict` keys differ across the
  arch steps (e.g. removing `wpe`, RMSNorm vs LayerNorm, SwiGLU vs GELU). Old
  checkpoints won't load into the modern model — retrain when the architecture changes.
- **Tokenizer cache is versioned.** The byte-level tokenizer (`byte-bpe-v1`)
  refuses to load an older char-level `tokenizer.json` (raises `ValueError`);
  `train.py` catches that and rebuilds. After a tokenizer change the `*.bin`
  token caches are stale — pass `--rebuild` (or delete `data/**/*.bin`).
- **Local-only checkpoints.** `out/ckpt.pt` and `out_rope/`, `out_rmsnorm/`,
  `out_swiglu/`, `out_byte/` exist on the maintainer's machine only (git-ignored).
  A fresh clone has none — train to regenerate.

## 8. Prioritized next steps

Roughly in value order:

- ✅ **Byte-level BPE tokenizer** — DONE (`ByteBPETokenizer`, base vocab = 256
  bytes, lossless on any UTF-8, versioned cache). Fixed the unknown-char gap.
- ✅ **Training UX & eval** — DONE on `feat/training-eval`: `eval.py`
  (loss/perplexity/BPC), `--init_from` checkpoint resume (weights+optimizer+iter),
  and CSV logging (`<out_dir>/metrics.csv`) + `plot.py` for the training curve.
- ✅ **Reach/pedagogy** — DONE: `notebooks/walkthrough.ipynb` (annotated Colab
  tutorial) + a Colab badge in the README.
- ✅ **Scale / 2nd dataset** — DONE: `data/download.py --dataset enwik8 [--bytes N]`
  (the standard byte-level bits-per-byte benchmark); train with `--data_dir data/enwik8`.
- ✅ **Sliding-window KV-cache** — DONE: attention caps the cache at `block_size`
  and evicts oldest; RoPE rotates by *absolute* position (tables extend on demand),
  so generation runs indefinitely at fixed per-token cost.
- ✅ **Re-tune** — investigated: dropout **0.2 is the sweet spot** for the modern
  model; 0.3 over-regularizes (byte-level val 3.47 vs 3.41). The model is
  data-bound (val bottoms ~iter 600 then overfits regardless), and best-val
  checkpointing already keeps the optimum. Untested lever: a shorter LR schedule.
- ✅ **CUDA/Nvidia** — already supported (autocast, TF32, fused AdamW, pinned
  memory, `--compile`, Flash-Attn via SDPA) — see §10. Just `python train.py`.

The roadmap is essentially complete. Open ideas: enwik8 benchmarking *at scale*
(needs a real GPU), more sampling strategies, a shorter-schedule re-tune.

## 9. Definition of done for a change

- `pytest -q` green (add/adjust tests for new behavior).
- Runs on MPS *and* CPU (smoke-test both if the change touches model/training).
- README updated if user-facing; measured result added if it changes quality/speed.
- Commit message describes the *why*, no co-author trailer.

## 10. CUDA / Nvidia GPU support

Fully supported and **auto-detected** — `python train.py` picks CUDA when
available (`pick_device`), or force it with `--device cuda`. The CUDA-specific
fast paths are already wired in:

- **Mixed precision** — `torch.amp.autocast` + `GradScaler` (bf16 when supported,
  else fp16). Deliberately a no-op on MPS/CPU, which stay float32.
- **TF32** matmuls on Ampere+ (`torch.backends.cuda.matmul.allow_tf32`).
- **Fused AdamW** — `configure_optimizers` sets `fused=True` on CUDA.
- **Pinned memory + non-blocking host→device copies** in `get_batch`.
- **`torch.compile`** via `--compile` — CUDA-only; ignored on MPS/CPU.
- **Flash-Attention** kernels through `F.scaled_dot_product_attention`.

Only requirement: a CUDA-enabled PyTorch build (install `torch` from the CUDA
wheel index). Choose precision with `--dtype bfloat16|float16` (default `auto`).
