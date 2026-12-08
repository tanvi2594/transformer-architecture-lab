"""
train.py
========

Training loop for the minimal GPT in `model.py`. No external training framework
(no HF Trainer, no Lightning) — just PyTorch, so you can see exactly what every
step does.

What it does, in order:
    1. Load the raw text corpus (default: TinyShakespeare).
    2. Train (or load) the byte-level BPE tokenizer.
    3. Encode the corpus once and cache it to disk as a uint16 binary, split
       into train/val.
    4. Build the GPT, an AdamW optimizer, and a cosine LR schedule with warmup.
    5. Train with mixed precision (torch.amp), gradient accumulation, and
       gradient clipping, evaluating on the held-out split periodically and
       checkpointing the best model.

Cross-platform by design — it auto-selects CUDA (e.g. an A10G), Apple Silicon
MPS, or CPU. See the README for ready-to-run presets for laptops/Macs.

Examples
--------
    # Good defaults for a single consumer GPU (A10G):
    python train.py

    # Small + fast, suitable for a MacBook (Apple Silicon) or CPU:
    python train.py --n_layer 4 --n_head 4 --n_embd 128 --block_size 128 \
        --batch_size 16 --max_iters 2000 --eval_interval 200

    # Force a device:
    python train.py --device mps      # Apple Silicon GPU
    python train.py --device cpu

    # Resume / continue from a saved checkpoint (restores weights, optimizer
    # state and iteration count; raise --max_iters to train further):
    python train.py --init_from out/ckpt.pt --max_iters 4000
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer


# ---------------------------------------------------------------------------- #
# Arguments
# ---------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a minimal GPT.")

    # data / io
    p.add_argument("--data_dir", type=str, default="data/tinyshakespeare",
                   help="directory containing input.txt (and where caches are written)")
    p.add_argument("--out_dir", type=str, default="out",
                   help="where to write checkpoints")
    p.add_argument("--rebuild", action="store_true",
                   help="force re-training the tokenizer and re-encoding the data")
    p.add_argument("--init_from", type=str, default="scratch",
                   help="'scratch' (default), or a checkpoint path to resume training from")

    # tokenizer / model shape (GPTConfig)
    p.add_argument("--vocab_size", type=int, default=1024, help="BPE target vocab size")
    p.add_argument("--block_size", type=int, default=256, help="context length (tokens)")
    p.add_argument("--n_layer", type=int, default=6)
    p.add_argument("--n_head", type=int, default=6)
    p.add_argument("--n_embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--bias", action="store_true", help="use bias in Linear layers")

    # optimization
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum_steps", type=int, default=1,
                   help="accumulate grads over N micro-batches (raises effective batch size)")
    p.add_argument("--max_iters", type=int, default=5000)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=3e-5, help="final LR after cosine decay")
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--lr_decay_iters", type=int, default=5000,
                   help="iteration at which LR reaches min_lr (usually == max_iters)")
    p.add_argument("--weight_decay", type=float, default=1e-1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--grad_clip", type=float, default=1.0, help="0 disables clipping")

    # eval / logging
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--eval_iters", type=int, default=200)
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--always_save", action="store_true",
                   help="save a checkpoint at every eval, not just on val improvement")

    # system
    p.add_argument("--device", type=str, default="auto",
                   help="auto | cuda | mps | cpu")
    p.add_argument("--dtype", type=str, default="auto",
                   help="auto | float32 | bfloat16 | float16 (mixed precision)")
    p.add_argument("--compile", action="store_true",
                   help="use torch.compile (CUDA only; speeds up after a warmup)")
    p.add_argument("--seed", type=int, default=1337)

    return p.parse_args()


# ---------------------------------------------------------------------------- #
# Device / precision helpers
# ---------------------------------------------------------------------------- #
def pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(arg: str, device_type: str) -> str:
    if arg != "auto":
        return arg
    # Mixed precision really pays off on CUDA. Prefer bfloat16 when supported
    # (no loss scaling needed, very stable); otherwise float16. On MPS/CPU we
    # default to float32 for maximum stability and compatibility.
    if device_type == "cuda":
        return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    return "float32"


# ---------------------------------------------------------------------------- #
# Data preparation: tokenizer + encoded train/val binaries
# ---------------------------------------------------------------------------- #
def prepare_data(args: argparse.Namespace):
    """Ensure tokenizer + train.bin/val.bin exist; (re)build them if needed.

    Returns the loaded tokenizer.
    """
    input_path = os.path.join(args.data_dir, "input.txt")
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"{input_path} not found. Run `python data/download.py` first."
        )

    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    train_bin = os.path.join(args.data_dir, "train.bin")
    val_bin = os.path.join(args.data_dir, "val.bin")
    meta_path = os.path.join(args.data_dir, "meta.txt")

    # Decide whether we can reuse the cache. We re-build if forced, if anything
    # is missing, or if the cached vocab_size differs from what's requested.
    cached_vocab = None
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            try:
                cached_vocab = int(f.read().strip())
            except ValueError:
                cached_vocab = None

    cache_ok = (
        not args.rebuild
        and os.path.exists(tok_path)
        and os.path.exists(train_bin)
        and os.path.exists(val_bin)
        and cached_vocab == args.vocab_size
    )

    if cache_ok:
        try:
            tok = ByteBPETokenizer.load(tok_path)
            print(f"[data] using cached tokenizer + binaries (vocab_size={cached_vocab})")
            return tok
        except Exception as e:
            # e.g. an older char-level cache or a corrupt file: fall through and
            # rebuild from scratch instead of crashing.
            print(f"[data] cached tokenizer is incompatible ({e}); rebuilding...")

    print("[data] building tokenizer and encoding corpus (this runs once)...")
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"[data] corpus: {len(text):,} characters")

    tok = ByteBPETokenizer()
    tok.train(text, vocab_size=args.vocab_size, verbose=True)
    tok.save(tok_path)
    print(f"[data] tokenizer trained: {tok.vocab_size} tokens -> {tok_path}")

    ids = tok.encode(text)
    print(f"[data] encoded corpus: {len(ids):,} tokens "
          f"({len(text) / max(len(ids), 1):.2f} chars/token compression)")

    # 90/10 train/val split.
    n = len(ids)
    split = int(n * 0.9)
    train_ids = np.array(ids[:split], dtype=np.uint16)
    val_ids = np.array(ids[split:], dtype=np.uint16)
    train_ids.tofile(train_bin)
    val_ids.tofile(val_bin)
    with open(meta_path, "w") as f:
        f.write(str(args.vocab_size))
    print(f"[data] wrote {len(train_ids):,} train / {len(val_ids):,} val tokens")
    return tok


def make_get_batch(args, device, device_type):
    """Return a `get_batch(split)` closure.

    We memory-map the binaries each call (a tiny, leak-free pattern from
    nanoGPT) so even large corpora don't need to fit in RAM.
    """
    train_bin = os.path.join(args.data_dir, "train.bin")
    val_bin = os.path.join(args.data_dir, "val.bin")

    def get_batch(split: str):
        path = train_bin if split == "train" else val_bin
        data = np.memmap(path, dtype=np.uint16, mode="r")
        # Random starting offsets for each sequence in the batch.
        ix = torch.randint(len(data) - args.block_size, (args.batch_size,))
        # x is the input sequence; y is the same sequence shifted by one (the
        # next-token target for every position).
        x = torch.stack([
            torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix
        ])
        y = torch.stack([
            torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix
        ])
        if device_type == "cuda":
            # Async host->device copy with pinned memory.
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y

    return get_batch


# ---------------------------------------------------------------------------- #
# Learning-rate schedule: linear warmup then cosine decay to min_lr
# ---------------------------------------------------------------------------- #
def get_lr(it: int, args: argparse.Namespace) -> float:
    # 1) Linear warmup for the first `warmup_iters` steps.
    if it < args.warmup_iters:
        return args.learning_rate * (it + 1) / (args.warmup_iters + 1)
    # 2) After the decay horizon, hold at the minimum LR.
    if it > args.lr_decay_iters:
        return args.min_lr
    # 3) In between, cosine-decay from learning_rate down to min_lr.
    decay_ratio = (it - args.warmup_iters) / (args.lr_decay_iters - args.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return args.min_lr + coeff * (args.learning_rate - args.min_lr)


# ---------------------------------------------------------------------------- #
# Main
# ---------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = pick_device(args.device)
    device_type = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")
    dtype = pick_dtype(args.dtype, device_type)
    print(f"[sys] device={device}  dtype={dtype}")

    os.makedirs(args.out_dir, exist_ok=True)

    # ---- resume? load the checkpoint's config so model + data match it ----
    resume_ckpt = None
    if args.init_from != "scratch":
        print(f"[init] resuming from {args.init_from}")
        resume_ckpt = torch.load(args.init_from, map_location=device)
        saved = resume_ckpt["config"]
        # The rebuilt model must have the saved shape/vocab to load the weights.
        args.vocab_size = saved["vocab_size"]
        args.block_size = saved["block_size"]
        args.n_layer, args.n_head, args.n_embd = saved["n_layer"], saved["n_head"], saved["n_embd"]
        args.dropout, args.bias = saved["dropout"], saved["bias"]

    # Allow TF32 matmuls on Ampere+ GPUs for a free speedup.
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ---- data ----
    tokenizer = prepare_data(args)
    get_batch = make_get_batch(args, device, device_type)

    # ---- mixed-precision context + gradient scaler ----
    # autocast runs eligible ops in lower precision. We only enable it on CUDA;
    # on MPS/CPU we run in float32 (autocast there is either unhelpful or flaky).
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    if device_type == "cuda" and dtype != "float32":
        ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    else:
        ctx = nullcontext()
    # GradScaler is only needed for float16 (bfloat16 has enough range without it).
    scaler = torch.amp.GradScaler(enabled=(device_type == "cuda" and dtype == "float16"))

    # ---- model ----
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        bias=args.bias,
    )
    model = GPT(config).to(device)

    if args.compile:
        if device_type == "cuda":
            print("[sys] compiling model with torch.compile ...")
            model = torch.compile(model)
        else:
            print("[sys] --compile ignored (only supported on CUDA here)")

    optimizer = model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.learning_rate,
        betas=(args.beta1, args.beta2),
        device_type=device_type,
    )

    # Restore weights, optimizer state and iteration count when resuming, so
    # training continues smoothly (Adam moments and the LR schedule pick up where
    # they left off) instead of restarting cold.
    start_iter = 0
    best_val_loss = float("inf")
    if resume_ckpt is not None:
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(resume_ckpt["model"])
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
        start_iter = resume_ckpt.get("iter", 0)
        best_val_loss = resume_ckpt.get("val_loss", float("inf"))
        print(f"[init] resumed at iter {start_iter} (best val {best_val_loss:.4f})")

    # ---- evaluation helper ----
    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        """Average the loss over several random batches of each split."""
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                xb, yb = get_batch(split)
                with ctx:
                    _, loss = model(xb, yb)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # ---- CSV metrics log (consumed by plot.py) ----
    csv_path = os.path.join(args.out_dir, "metrics.csv")
    fresh_log = resume_ckpt is None or not os.path.exists(csv_path)
    csv_file = open(csv_path, "w" if fresh_log else "a", newline="")
    csv_writer = csv.writer(csv_file)
    if fresh_log:
        csv_writer.writerow(["iter", "train_loss", "val_loss", "lr"])

    # ---- training loop ----
    print(f"[train] {'resuming' if resume_ckpt is not None else 'starting'}: "
          f"iters {start_iter}..{args.max_iters}, "
          f"effective batch = {args.batch_size * args.grad_accum_steps} sequences")
    t0 = time.time()
    running_tokens = 0

    for it in range(start_iter, args.max_iters + 1):
        # Set this step's learning rate on every param group.
        lr = get_lr(it, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # ---- periodic evaluation + checkpointing ----
        if it % args.eval_interval == 0:
            losses = estimate_loss()
            print(f"[eval] iter {it}: train {losses['train']:.4f} | "
                  f"val {losses['val']:.4f} | lr {lr:.2e}")
            csv_writer.writerow([it, f"{losses['train']:.6f}", f"{losses['val']:.6f}", f"{lr:.6e}"])
            csv_file.flush()
            if losses["val"] < best_val_loss or args.always_save:
                best_val_loss = min(best_val_loss, losses["val"])
                ckpt = {
                    "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": config.__dict__,
                    "iter": it,
                    "val_loss": losses["val"],
                    "args": vars(args),
                }
                ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
                torch.save(ckpt, ckpt_path)
                print(f"[eval] saved checkpoint -> {ckpt_path}")

        if it == args.max_iters:
            break

        # ---- one optimization step (with gradient accumulation) ----
        optimizer.zero_grad(set_to_none=True)
        for micro in range(args.grad_accum_steps):
            xb, yb = get_batch("train")
            with ctx:
                _, loss = model(xb, yb)
                # Scale so the accumulated gradient equals the mean over the
                # full effective batch.
                loss = loss / args.grad_accum_steps
            scaler.scale(loss).backward()
            running_tokens += xb.numel()

        # Gradient clipping (unscale first so the clip threshold is in real units).
        if args.grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        scaler.step(optimizer)
        scaler.update()

        # ---- lightweight logging ----
        if it % args.log_interval == 0:
            # loss.item() here is the last micro-batch's scaled loss; multiply
            # back up to report a comparable per-batch number.
            lossf = loss.item() * args.grad_accum_steps
            dt = time.time() - t0
            tok_per_sec = running_tokens / dt if dt > 0 else 0.0
            print(f"[train] iter {it}: loss {lossf:.4f} | "
                  f"{tok_per_sec / 1e3:.1f}k tok/s | {dt:.1f}s elapsed")

    csv_file.close()
    print(f"[train] done. best val loss: {best_val_loss:.4f}")
    print(f"[train] metrics -> {csv_path}  (plot: python plot.py --csv {csv_path})")
    print(f"[train] sample from the model with:\n"
          f"    python sample.py --out_dir {args.out_dir} "
          f"--tokenizer {os.path.join(args.data_dir, 'tokenizer.json')} "
          f"--prompt \"ROMEO:\"")


if __name__ == "__main__":
    main()
