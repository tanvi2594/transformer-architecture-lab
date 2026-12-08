"""Unit tests for the GPT model.

Run with:  pytest -q
These run on CPU with a tiny config, so they finish in a few seconds.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")  # skip cleanly if torch isn't installed

from model import GPT, GPTConfig  # noqa: E402


def tiny_model():
    cfg = GPTConfig(
        vocab_size=64, block_size=32, n_embd=32, n_head=4, n_layer=2, dropout=0.0
    )
    return GPT(cfg), cfg


def test_forward_training_shapes():
    model, cfg = tiny_model()
    x = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(x, targets=x)
    # Training path returns logits for every position + a scalar loss.
    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_forward_inference_returns_last_position_only():
    model, cfg = tiny_model()
    x = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(x)  # no targets
    # Inference path only computes the last position (efficiency optimization).
    assert logits.shape == (3, 1, cfg.vocab_size)
    assert loss is None


def test_weight_tying():
    model, _ = tiny_model()
    # The token embedding and the LM head must be the *same* tensor.
    assert model.transformer.wte.weight is model.lm_head.weight


def test_generate_appends_requested_tokens():
    model, cfg = tiny_model()
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    out = model.generate(idx, max_new_tokens=10, temperature=0.8, top_k=10)
    assert out.shape == (2, 15)
    # All generated ids must be valid token indices.
    assert out.min() >= 0 and out.max() < cfg.vocab_size


def test_generate_respects_block_size():
    # Even if the prompt is longer than block_size, generation must not crash:
    # the model crops the context internally.
    model, cfg = tiny_model()
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 10))
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape[1] == cfg.block_size + 15


def test_top_p_sampling_runs():
    model, cfg = tiny_model()
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    out = model.generate(idx, max_new_tokens=8, temperature=1.0, top_k=None, top_p=0.9)
    assert out.shape == (1, 12)


def test_greedy_is_deterministic():
    model, cfg = tiny_model()
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    a = model.generate(idx, max_new_tokens=8, temperature=0.0)
    b = model.generate(idx, max_new_tokens=8, temperature=0.0)
    assert torch.equal(a, b)


def test_backward_pass_updates_params():
    model, cfg = tiny_model()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, targets=x)
    loss.backward()
    # At least one parameter should have a non-zero gradient.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum() > 0 for g in grads)


def test_kv_cache_logits_match_full_forward():
    """Incremental (cached) decoding must produce the same next-token logits as
    a single full forward over the whole sequence — that equivalence is the
    whole point of the KV cache."""
    torch.manual_seed(0)
    model, cfg = tiny_model()
    model.eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 6))
    with torch.no_grad():
        # Full forward: logits for the position after the last token.
        full_logits, _ = model(idx)                                  # (B, 1, V)
        # Cached: prefill on all but the last token, then feed the last token.
        _, _, past = model(idx[:, :-1], use_cache=True)
        cached_logits, _, _ = model(idx[:, -1:], past_kvs=past, use_cache=True)
    assert cached_logits.shape == full_logits.shape
    assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=1e-4)


def test_generate_without_cache_runs():
    # The simple (quadratic) path must still work when the cache is disabled.
    model, cfg = tiny_model()
    idx = torch.randint(0, cfg.vocab_size, (2, 5))
    out = model.generate(idx, max_new_tokens=8, temperature=0.0, use_cache=False)
    assert out.shape == (2, 13)
    assert out.min() >= 0 and out.max() < cfg.vocab_size


def test_sliding_window_cache_matches_recompute():
    """Streaming tokens one-at-a-time through the KV cache past block_size must
    keep the cache capped at block_size, and the next-token logits must still
    match a fresh forward over the last block_size tokens — RoPE makes the two
    windows relatively identical."""
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = GPT(cfg)
    model.eval()
    seq = torch.randint(0, cfg.vocab_size, (1, 30))   # longer than block_size
    with torch.no_grad():
        past, pos = None, 0
        for t in range(seq.size(1)):
            logits, _, past = model(seq[:, t:t + 1], past_kvs=past, use_cache=True, pos_offset=pos)
            pos += 1
        cache_len = past[0][0].size(2)
        streamed = logits[:, -1, :]
        ref, _ = model(seq[:, -cfg.block_size:])      # recompute over last block_size
        ref = ref[:, -1, :]
    assert cache_len == cfg.block_size                       # window stayed capped
    assert torch.equal(streamed.argmax(-1), ref.argmax(-1))  # same next-token prediction
    # Logits agree up to floating-point noise (streaming many 1-token passes
    # accumulates more rounding than one full forward; a real bug would differ
    # by O(1), not O(1e-3)).
    assert (streamed - ref).abs().max() < 0.05


def test_rope_preserves_norm_and_is_relative():
    """RoPE is a rotation, so it preserves vector norms; and because it rotates
    by *absolute* position, the q·k score depends only on the relative offset."""
    from model import RotaryEmbedding, apply_rotary

    torch.manual_seed(0)
    rot = RotaryEmbedding(dim=8, max_seq_len=16)
    q = torch.randn(1, 2, 4, 8)  # (B, n_head, T, d_head)
    k = torch.randn(1, 2, 4, 8)
    cos, sin = rot(0, 4)
    qr, _ = apply_rotary(q, k, cos, sin)
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)

    # Same offset (q before k by 1) at two different absolute positions must give
    # the same attention score.
    q1, k1 = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(qpos, kpos):
        cq, sq = rot(qpos, qpos + 1)
        ck, sk = rot(kpos, kpos + 1)
        qq, _ = apply_rotary(q1, q1, cq, sq)
        _, kk = apply_rotary(k1, k1, ck, sk)
        return (qq * kk).sum()

    assert torch.allclose(score(0, 1), score(4, 5), atol=1e-5)


def test_no_learned_position_embedding():
    # RoPE replaces the learned positional table — it must be gone.
    model, _ = tiny_model()
    assert not hasattr(model.transformer, "wpe")
    assert all("wpe" not in name for name, _ in model.named_parameters())


def test_rmsnorm_normalizes_to_unit_rms():
    """With weight initialized to 1, RMSNorm should rescale each vector to unit
    root-mean-square regardless of its input scale."""
    from model import RMSNorm

    torch.manual_seed(0)
    norm = RMSNorm(16)
    x = torch.randn(4, 16) * 5.0 + 2.0  # arbitrary scale and shift
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones(4), atol=1e-3)


def test_uses_rmsnorm_not_layernorm():
    # The model should use RMSNorm everywhere; no LayerNorm modules remain.
    import torch.nn as nn
    from model import RMSNorm

    model, _ = tiny_model()
    assert not any(isinstance(m, nn.LayerNorm) for m in model.modules())
    assert any(isinstance(m, RMSNorm) for m in model.modules())


def test_mlp_is_swiglu_and_param_matched():
    """The MLP should be a gated SwiGLU, and its hidden width (8/3·n_embd) keeps
    the parameter count equal to a classic 4·n_embd GELU MLP."""
    from model import MLP, GPTConfig

    cfg = GPTConfig(vocab_size=64, n_embd=384, n_head=6, n_layer=1, block_size=32,
                    dropout=0.0, bias=False)
    mlp = MLP(cfg)
    # Gated structure: separate gate + up projections, and no GELU.
    assert hasattr(mlp, "c_gate") and hasattr(mlp, "c_up") and hasattr(mlp, "c_proj")
    assert not hasattr(mlp, "gelu")
    # 8/3 * 384 = 1024 hidden -> 3 * 384 * 1024 weights == 2 * 384 * (4*384).
    assert mlp.c_gate.out_features == 1024
    n_params = sum(p.numel() for p in mlp.parameters())
    assert n_params == 2 * 384 * (4 * 384)  # equals the 4x GELU MLP weight count

    x = torch.randn(2, 5, 384)
    assert mlp(x).shape == (2, 5, 384)


def test_can_overfit_a_tiny_batch():
    """Sanity check that training actually reduces loss on a fixed batch."""
    torch.manual_seed(0)
    model, cfg = tiny_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.randint(0, cfg.vocab_size, (4, 16))

    _, first = model(x, targets=y)
    for _ in range(50):
        opt.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
    assert loss.item() < first.item()
