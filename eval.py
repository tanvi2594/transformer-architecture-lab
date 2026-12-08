"""
eval.py
=======

Evaluate a trained checkpoint on a dataset split and report the metrics that
matter: average cross-entropy **loss** (nats/token), **perplexity**, and the
tokenizer-independent **bits-per-character (BPC)**.

Unlike the numbers printed during training (which come from whatever batches the
loop happened to see), this is a standalone, repeatable measurement you can point
at any checkpoint.

Examples
--------
    python eval.py                                  # out/ckpt.pt on the val split
    python eval.py --split train --eval_iters 200
    python eval.py --ckpt out_byte/ckpt.pt
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a GPT checkpoint (loss / perplexity / bits-per-char)."
    )
    p.add_argument("--ckpt", type=str, default=None,
                   help="checkpoint path (default: <out_dir>/ckpt.pt)")
    p.add_argument("--out_dir", type=str, default="out")
    p.add_argument("--data_dir", type=str, default="data/tinyshakespeare")
    p.add_argument("--tokenizer", type=str, default=None,
                   help="tokenizer.json for bits-per-char (default: <data_dir>/tokenizer.json)")
    p.add_argument("--split", type=str, default="val", choices=["val", "train"])
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_iters", type=int, default=200,
                   help="number of random batches to average the loss over")
    p.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def pick_device(arg: str) -> str:
    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    # ---- load checkpoint + model ----
    ckpt_path = args.ckpt or os.path.join(args.out_dir, "ckpt.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path} (train first)")
    ckpt = torch.load(ckpt_path, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    # ---- load the token split (memory-mapped, like training) ----
    bin_path = os.path.join(args.data_dir, f"{args.split}.bin")
    if not os.path.exists(bin_path):
        raise FileNotFoundError(f"{bin_path} not found. Run train.py to build the cache.")
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    block = config.block_size

    # ---- average the loss over several random batches ----
    losses = torch.zeros(args.eval_iters)
    for k in range(args.eval_iters):
        ix = torch.randint(len(data) - block, (args.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + block].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block].astype(np.int64)) for i in ix])
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        losses[k] = loss.item()
    loss = losses.mean().item()
    perplexity = math.exp(loss)

    # ---- bits-per-char (tokenizer-independent), if a tokenizer is available ----
    # BPC = (loss / ln 2) / (chars per token). We get chars/token by decoding the
    # split back to text — exact, and works for any tokenizer.
    tok_path = args.tokenizer or os.path.join(args.data_dir, "tokenizer.json")
    bpc = chars_per_token = None
    if os.path.exists(tok_path):
        tok = ByteBPETokenizer.load(tok_path)
        chars_per_token = len(tok.decode(data.tolist())) / len(data)
        bpc = loss / math.log(2) / chars_per_token

    # ---- report ----
    print(f"checkpoint : {ckpt_path} (iter {ckpt.get('iter', '?')})")
    print(f"split      : {args.split}  ({len(data):,} tokens, block_size {block})")
    print(f"loss       : {loss:.4f} nats/token  (mean over {args.eval_iters} batches)")
    print(f"perplexity : {perplexity:.2f}")
    if bpc is not None:
        print(f"bits/char  : {bpc:.3f}  ({chars_per_token:.2f} chars/token)")
    else:
        print(f"bits/char  : (skipped — no tokenizer at {tok_path})")


if __name__ == "__main__":
    main()
