"""Unit tests for the byte-level BPE tokenizer.

Run with:  pytest -q
These tests are pure-Python (no torch) and run in well under a second.
"""

import os
import sys

# Make the project root importable when running `pytest` from anywhere.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizer import ByteBPETokenizer  # noqa: E402


SAMPLE = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
) * 20


def make_tokenizer(vocab_size=320):
    tok = ByteBPETokenizer()
    tok.train(SAMPLE, vocab_size=vocab_size)
    return tok


def test_round_trip_is_lossless():
    tok = make_tokenizer()
    text = "To be, or not to be"
    assert tok.decode(tok.encode(text)) == text


def test_round_trip_handles_any_unicode():
    """The whole point of byte-level: encode/decode is lossless even for text
    (emoji, accents, CJK, underscores) the tokenizer never saw in training —
    something the old char-level tokenizer could not guarantee."""
    tok = make_tokenizer()  # trained on ASCII Shakespeare only
    for text in ["café 🎉 piñata", "snake_case_var", "日本語のテキスト", "😀💡🔥", "_"]:
        assert tok.decode(tok.encode(text)) == text


def test_base_vocab_is_256_bytes():
    # Before any training, the base vocabulary is exactly the 256 byte values.
    assert ByteBPETokenizer().vocab_size == 256


def test_vocab_size_is_respected():
    tok = make_tokenizer(vocab_size=320)
    assert tok.vocab_size <= 320          # never exceeds the requested target
    assert tok.vocab_size > 256           # larger than the byte base => merges happened


def test_bpe_compresses_versus_bytes():
    tok = make_tokenizer(vocab_size=400)
    text = "the question of the mind to suffer the slings"
    n_tokens = len(tok.encode(text))
    # BPE should use fewer tokens than there are raw bytes.
    assert n_tokens < len(text.encode("utf-8"))


def test_save_and_load(tmp_path):
    tok = make_tokenizer()
    path = os.path.join(tmp_path, "tok.json")
    tok.save(path)

    loaded = ByteBPETokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size

    text = "Whether 'tis nobler in the mind"
    # The reloaded tokenizer must encode identically to the original.
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_empty_string():
    tok = make_tokenizer()
    assert tok.encode("") == []
    assert tok.decode([]) == ""


def test_vocab_size_too_small_raises():
    import pytest
    tok = ByteBPETokenizer()
    with pytest.raises(ValueError):
        tok.train(SAMPLE, vocab_size=100)  # fewer than the 256-byte base


def test_load_rejects_wrong_format(tmp_path):
    """An older/foreign tokenizer file (no byte-bpe format marker) must fail
    loudly rather than silently decode into garbage."""
    import json
    import pytest

    path = os.path.join(tmp_path, "old.json")
    with open(path, "w") as f:
        json.dump({"chars": ["a", "b"], "merges": []}, f)  # old char-level shape
    with pytest.raises(ValueError):
        ByteBPETokenizer.load(path)
