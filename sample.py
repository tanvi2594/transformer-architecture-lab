"""
sample.py
=========

Load a trained checkpoint and generate text from the model.

Examples
--------
    # Continue a prompt with default sampling:
    python sample.py --prompt "ROMEO:"

    # More adventurous sampling, several samples:
    python sample.py --prompt "To be, or not to be" \
        --num_samples 3 --temperature 0.9 --top_k 200 --top_p 0.95

    # Start from an empty prompt (model invents its own opening):
    python sample.py --prompt ""
"""

from __future__ import annotations

import argparse
import os

import torch

from model import GPT, GPTConfig
from tokenizer import ByteBPETokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample text from a trained GPT.")
    p.add_argument("--out_dir", type=str, default="out",
                   help="directory containing ckpt.pt")
    p.add_argument("--ckpt", type=str, default=None,
                   help="explicit checkpoint path (overrides --out_dir/ckpt.pt)")
    p.add_argument("--tokenizer", type=str, default="data/tinyshakespeare/tokenizer.json",
                   help="path to the tokenizer.json used during training")
    p.add_argument("--prompt", type=str, default="\n",
                   help="conditioning text (use \"\" for an unconditioned sample)")
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=200)
    p.add_argument("--top_p", type=float, default=None,
                   help="nucleus sampling threshold in (0,1); default off")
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


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    # ---- load tokenizer ----
    if not os.path.exists(args.tokenizer):
        raise FileNotFoundError(f"tokenizer not found: {args.tokenizer}")
    tokenizer = ByteBPETokenizer.load(args.tokenizer)

    # ---- load checkpoint ----
    ckpt_path = args.ckpt or os.path.join(args.out_dir, "ckpt.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path} (train first)")
    ckpt = torch.load(ckpt_path, map_location=device)

    config = GPTConfig(**ckpt["config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    print(f"[sample] loaded {ckpt_path} (iter {ckpt.get('iter', '?')}, "
          f"val_loss {ckpt.get('val_loss', float('nan')):.4f})")

    # ---- encode the prompt ----
    if args.prompt == "":
        # No prompt: seed with a single newline so generation has somewhere to start.
        start_ids = tokenizer.encode("\n")
    else:
        start_ids = tokenizer.encode(args.prompt)
    if len(start_ids) == 0:
        start_ids = tokenizer.encode("\n")
    idx = torch.tensor([start_ids], dtype=torch.long, device=device)

    # ---- generate ----
    for s in range(args.num_samples):
        out = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        text = tokenizer.decode(out[0].tolist())
        print(f"\n===== sample {s + 1}/{args.num_samples} =====")
        print(text)
    print("\n" + "=" * 40)


if __name__ == "__main__":
    main()
