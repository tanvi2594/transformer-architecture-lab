"""
tokenizer.py
============

A minimal, dependency-free **byte-level BPE** (Byte-Pair Encoding) tokenizer.

What "byte-level BPE" means here
--------------------------------
The base vocabulary is the **256 possible byte values** (0–255). We then
repeatedly merge the most frequent *adjacent pair* of symbols into a single new
symbol; each merge adds one entry to the vocabulary. After
`vocab_size - 256` merges we stop.

Why byte-level (instead of char-level)?
    - Every possible string — emoji, accents, code, any language — is just a
      sequence of UTF-8 bytes, and every byte (0–255) is already in the base
      vocabulary. So this tokenizer can encode **anything** and always
      round-trips losslessly. A char-level tokenizer can only represent
      characters it happened to see during training; byte-level has no such gap.
    - BPE still learns common subwords (" the", "ing", "'s", ...), so text
      becomes *fewer* tokens than bytes. Fewer tokens => the model's fixed
      context window covers more text, and training/inference is cheaper.

This follows the GPT-2 recipe (Sennrich et al., 2016; Radford et al., 2019): we
first split text into chunks with a regex (so merges never cross obvious
boundaries like spaces), then run BPE over each chunk's UTF-8 bytes, weighting
pair counts by chunk frequency. Pure Python + the standard library, fast enough
to train on a ~1 MB corpus in a few seconds on a laptop.
"""

from __future__ import annotations

import json
import re
from collections import Counter


# GPT-2-style pre-tokenization pattern, written so it works with Python's
# built-in `re` module (no `regex`/`\p{L}` dependency). It splits text into:
#   - common English contractions ('s, 'll, 've, ...)
#   - runs of letters, optionally preceded by a single leading space
#   - runs of digits, optionally preceded by a single leading space
#   - runs of punctuation, optionally preceded by a single leading space
#   - runs of whitespace
#   - a final catch-all (`[\s\S]`) so *every* character is captured — without it,
#     stragglers such as "_" would be silently dropped, breaking lossless
#     round-trips. Keeping a leading space attached to a word ("the" vs " the") is
#     the GPT-2 trick that lets the model learn word boundaries without a marker.
GPT_SPLIT_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+|[\s\S]"""
)

# The base vocabulary is always the 256 byte values.
NUM_BYTES = 256


def _get_pairs(counts: Counter, chunk_symbols: dict[str, list[int]],
               chunk_freqs: dict[str, int]) -> Counter:
    """Count every adjacent symbol pair across all chunks, weighted by frequency."""
    counts.clear()
    for chunk, symbols in chunk_symbols.items():
        freq = chunk_freqs[chunk]
        for pair in zip(symbols, symbols[1:]):
            counts[pair] += freq
    return counts


def _merge(symbols: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `symbols` with `new_id`."""
    merged: list[int] = []
    i = 0
    n = len(symbols)
    while i < n:
        # If this position starts the pair, emit the merged id and skip two.
        if i < n - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
            merged.append(new_id)
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return merged


class ByteBPETokenizer:
    """A trainable byte-level BPE tokenizer.

    Attributes
    ----------
    vocab : dict[int, bytes]
        Maps a token id to the *bytes* it represents. Ids 0..255 are the raw
        single bytes; merged tokens are the concatenation of their two children.
    merges : dict[tuple[int, int], int]
        Maps an ordered (left_id, right_id) pair to the new id it merges into.
        Insertion order == merge priority (earlier merges are applied first).
    """

    # Bumped if the on-disk format changes; load() checks it so an older
    # char-level cache fails loudly instead of decoding into garbage.
    FORMAT = "byte-bpe-v1"

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(NUM_BYTES)}
        self.pattern = GPT_SPLIT_PATTERN
        self._encode_cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ------------------------------------------------------------------ #
    # Pre-tokenization
    # ------------------------------------------------------------------ #
    def _pretokenize(self, text: str) -> list[str]:
        """Split raw text into chunks (each a string) that BPE never merges across."""
        return self.pattern.findall(text)

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn the BPE merges from `text` until reaching `vocab_size` tokens.

        Parameters
        ----------
        text : str
            The raw training corpus.
        vocab_size : int
            Target vocabulary size (256 base bytes + learned merges). Must be
            >= 256.
        """
        if vocab_size < NUM_BYTES:
            raise ValueError(
                f"vocab_size={vocab_size} must be >= {NUM_BYTES} (the byte base "
                f"vocabulary). Increase vocab_size."
            )

        # 1) Reset to the base vocabulary: every possible byte.
        self.vocab = {i: bytes([i]) for i in range(NUM_BYTES)}
        self.merges = {}

        # 2) Pre-tokenize into chunks and count how often each chunk appears.
        chunk_freqs = Counter(self._pretokenize(text))

        # 3) Represent each *unique* chunk as a list of byte ids (its UTF-8
        #    bytes). Working on unique chunks weighted by frequency keeps training
        #    fast.
        chunk_symbols: dict[str, list[int]] = {
            chunk: list(chunk.encode("utf-8")) for chunk in chunk_freqs
        }

        num_merges = vocab_size - NUM_BYTES
        next_id = NUM_BYTES
        pair_counts: Counter = Counter()

        for i in range(num_merges):
            _get_pairs(pair_counts, chunk_symbols, chunk_freqs)
            if not pair_counts:
                if verbose:
                    print(f"[bpe] no more pairs to merge; stopping at {next_id} tokens")
                break

            # Most frequent adjacent pair becomes the next token.
            best_pair = max(pair_counts, key=pair_counts.get)
            self.merges[best_pair] = next_id
            self.vocab[next_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Apply the merge everywhere so the next iteration sees the new symbol.
            chunk_symbols = {
                chunk: _merge(symbols, best_pair, next_id)
                for chunk, symbols in chunk_symbols.items()
            }

            if verbose and (i + 1) % 100 == 0:
                a, b = best_pair
                print(
                    f"[bpe] merge {i + 1}/{num_merges}: "
                    f"({self.vocab[a]!r}, {self.vocab[b]!r}) -> "
                    f"{self.vocab[next_id]!r}  (count={pair_counts[best_pair]})"
                )
            next_id += 1

        # Encoding results may have changed; drop any stale cache.
        self._encode_cache.clear()

    # ------------------------------------------------------------------ #
    # Encoding / decoding
    # ------------------------------------------------------------------ #
    def _encode_chunk(self, chunk: str) -> list[int]:
        """BPE-encode a single pre-tokenized chunk into a list of token ids."""
        if chunk in self._encode_cache:
            return self._encode_cache[chunk]

        # Seed with raw byte ids — every byte 0..255 is a valid base token, so
        # there is never an "unknown" symbol to drop.
        symbols = list(chunk.encode("utf-8"))

        # Greedily apply the highest-priority (lowest merge-index) applicable
        # merge until no learned pair remains.
        while len(symbols) >= 2:
            best_pair = None
            best_rank = None
            for pair in zip(symbols, symbols[1:]):
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break  # no learned merge applies anymore
            symbols = _merge(symbols, best_pair, self.merges[best_pair])

        self._encode_cache[chunk] = symbols
        return symbols

    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of token ids (lossless for any UTF-8)."""
        ids: list[int] = []
        for chunk in self._pretokenize(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode a list of token ids back into a string."""
        # Concatenate the bytes for each token, then decode as UTF-8. errors=
        # "replace" only matters if you decode a truncated/arbitrary id list; a
        # full encode->decode round-trip is exact.
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        """Save the tokenizer to a JSON file."""
        # The 256-byte base is implicit, so we only store the merges as an
        # ordered list of [left_id, right_id] (priority == position). The full
        # vocab is reconstructed deterministically on load.
        merges = [list(pair) for pair, _ in sorted(self.merges.items(), key=lambda kv: kv[1])]
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": self.FORMAT, "merges": merges}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ByteBPETokenizer":
        """Load a tokenizer previously written by `save`."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != cls.FORMAT:
            raise ValueError(
                f"{path} is not a {cls.FORMAT} tokenizer (found "
                f"format={data.get('format')!r}). If this is an older char-level "
                f"cache, re-run training with --rebuild."
            )
        tok = cls()
        next_id = NUM_BYTES
        for left, right in data["merges"]:
            tok.merges[(left, right)] = next_id
            tok.vocab[next_id] = tok.vocab[left] + tok.vocab[right]
            next_id += 1
        return tok


if __name__ == "__main__":
    # Tiny self-test / demo when run directly: python tokenizer.py
    sample = "the café costs 3 coins — pay_now! 🎉 " * 50
    tok = ByteBPETokenizer()
    tok.train(sample, vocab_size=300, verbose=True)
    s = "the café 🎉"
    ids = tok.encode(s)
    print("vocab size :", tok.vocab_size)
    print("text       :", repr(s))
    print("ids        :", ids)
    print("decoded    :", repr(tok.decode(ids)))
    assert tok.decode(tok.encode(s)) == s, "round-trip failed!"
    print("round-trip OK (including unicode + emoji)")
