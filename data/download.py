"""
data/download.py
================

Download a training corpus into ``data/<dataset>/input.txt``.

Datasets
--------
  tinyshakespeare  (~1 MB, default)  — the complete works of Shakespeare; the
                                       canonical tiny corpus for sanity checks.
  enwik8           (~100 MB)         — the first 100M bytes of English Wikipedia,
                                       the standard **byte-level "bits-per-byte"**
                                       benchmark. Pairs naturally with this repo's
                                       byte-level tokenizer. It is large and really
                                       meant for a GPU — use ``--bytes`` to grab a
                                       smaller slice for a laptop.

Usage
-----
    python data/download.py                              # tinyshakespeare
    python data/download.py --dataset enwik8             # full enwik8 (100 MB)
    python data/download.py --dataset enwik8 --bytes 5000000   # a 5 MB slice

Then train on it by pointing ``--data_dir`` at the folder:
    python train.py --data_dir data/enwik8 --vocab_size 1024 ...

Only the standard library is used (urllib + zipfile), so there are no extra deps.
"""

from __future__ import annotations

import argparse
import io
import os
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))

URLS = {
    "tinyshakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "enwik8": "http://mattmahoney.net/dc/enwik8.zip",
}


def _preview(path: str) -> None:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        preview = f.read(200)
    print("\n--- preview ---")
    print(preview)
    print("--- end preview ---")


def download_tinyshakespeare(out_path: str, max_bytes: int | None = None) -> None:
    print(f"downloading TinyShakespeare from:\n  {URLS['tinyshakespeare']}")
    urllib.request.urlretrieve(URLS["tinyshakespeare"], out_path)
    if max_bytes:  # optional truncation, for symmetry with enwik8
        with open(out_path, "rb") as f:
            data = f.read(max_bytes)
        with open(out_path, "wb") as f:
            f.write(data)


def download_enwik8(out_path: str, max_bytes: int | None = None) -> None:
    print(f"downloading enwik8 (~36 MB zip, unzips to 100 MB) from:\n  {URLS['enwik8']}")
    with urllib.request.urlopen(URLS["enwik8"]) as resp:
        zipped = resp.read()
    with zipfile.ZipFile(io.BytesIO(zipped)) as z:
        raw = z.read("enwik8")          # the 100M-byte corpus
    if max_bytes:
        raw = raw[:max_bytes]
        print(f"  keeping the first {max_bytes:,} bytes")
    with open(out_path, "wb") as f:     # enwik8 is valid UTF-8; write bytes verbatim
        f.write(raw)


def main() -> None:
    p = argparse.ArgumentParser(description="Download a training corpus.")
    p.add_argument("--dataset", choices=sorted(URLS), default="tinyshakespeare")
    p.add_argument("--bytes", type=int, default=None,
                   help="keep only the first N bytes (handy for a laptop-sized enwik8 slice)")
    args = p.parse_args()

    out_dir = os.path.join(HERE, args.dataset)
    out_path = os.path.join(out_dir, "input.txt")
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(out_path):
        print(f"already downloaded: {out_path} ({os.path.getsize(out_path):,} bytes)")
        print("delete it to re-download (e.g. to change --bytes).")
        return

    {"tinyshakespeare": download_tinyshakespeare, "enwik8": download_enwik8}[args.dataset](
        out_path, args.bytes
    )
    print(f"saved to {out_path} ({os.path.getsize(out_path):,} bytes)")
    _preview(out_path)


if __name__ == "__main__":
    main()
