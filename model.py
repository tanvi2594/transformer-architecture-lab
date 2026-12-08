"""
model.py
========

A minimal GPT (decoder-only Transformer) implemented from scratch in PyTorch.

The whole model lives in this one file and is heavily commented so you can read
it top-to-bottom and understand every piece. The architecture is the standard
"GPT-2 style" decoder:

    tokens ──► token embedding ──► [Transformer Block] x N ──► RMSNorm ──► LM head ──► logits
                                    (RoPE rotates q/k inside attention)

Key design choices:
    * learned token embeddings + rotary position embeddings (RoPE) applied to
      queries/keys inside attention (no learned positional table)
    * causal multi-head self-attention via F.scaled_dot_product_attention
      (fast, numerically stable, uses Flash Attention kernels when available)
    * a KV cache for fast autoregressive generation
    * pre-norm Transformer blocks with RMSNorm (*before* attention/MLP)
    * gated SwiGLU feed-forward network (in place of the classic GELU MLP)
    * weight tying between the token embedding and the LM head

It is intentionally small and runs on a single consumer GPU (A10G), an Apple
Silicon Mac (MPS), or even CPU for tiny configs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------- #
# Configuration
# ---------------------------------------------------------------------------- #
@dataclass
class GPTConfig:
    """Hyperparameters that define the model's shape.

    These are deliberately the only knobs you need to size a GPT:
        vocab_size : number of distinct tokens the tokenizer can produce
        block_size : maximum context length (how many tokens the model can attend to)
        n_embd     : embedding / hidden dimension (a.k.a. d_model)
        n_head     : number of attention heads (n_embd must be divisible by it)
        n_layer    : number of stacked Transformer blocks
        dropout    : dropout probability used throughout (0.0 disables it)
        bias       : whether Linear layers use a bias term (RMSNorm never does)
    """
    vocab_size: int
    block_size: int = 256
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.1
    bias: bool = True


# ---------------------------------------------------------------------------- #
# Rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------- #
class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE).

    Instead of *adding* a learned position vector to the token embeddings (the
    GPT-2 way), RoPE *rotates* each query and key vector by an angle proportional
    to its absolute position. Because the dot product of two rotated vectors
    depends only on the difference of their angles, attention scores end up
    depending on the *relative* offset between tokens. That generalizes better,
    extrapolates to longer contexts, and adds **zero learnable parameters**.
    (Su et al., 2021 — "RoFormer"; used by Llama, Mistral, Qwen, ...)

    We precompute the per-position cos/sin tables (initially up to `max_seq_len`)
    and slice them at run time, extending them on demand if generation runs past
    that — e.g. a sliding-window KV cache decoding beyond `block_size`.
    """

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        assert dim % 2 == 0, "RoPE needs an even head dimension"
        self.dim = dim
        self.base = base
        self._build(max_seq_len)

    def _build(self, seq_len: int) -> None:
        """(Re)compute the cos/sin tables for positions [0, seq_len)."""
        device = self.cos.device if hasattr(self, "cos") else torch.device("cpu")
        # One frequency per dimension-pair: low dims rotate fast, high dims slow
        # (a smooth spectrum of wavelengths, like sinusoidal position encodings).
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim))
        pos = torch.arange(seq_len, device=device).float()                 # (S,)
        freqs = torch.outer(pos, inv_freq)                                 # (S, dim/2)
        # Repeat each angle so it covers both halves of the vector (the pairing
        # used by `_rotate_half` below).
        emb = torch.cat((freqs, freqs), dim=-1)                            # (S, dim)
        # Non-persistent buffers: they move with .to(device) but aren't saved in
        # the checkpoint (they're cheap to recompute and contain no learning).
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self._len = seq_len

    def forward(self, start: int, end: int):
        """Return the cos/sin tables for absolute positions [start, end).

        If `end` exceeds what we've precomputed (long/sliding-window generation),
        grow the tables — RoPE has no hard length limit.
        """
        if end > self._len:
            self._build(max(end, self._len * 2))
        return self.cos[start:end], self.sin[start:end]  # each (T, dim)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map (x1, x2) -> (-x2, x1) over the last dim — the pairing RoPE rotates."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q: torch.Tensor, k: torch.Tensor,
                 cos: torch.Tensor, sin: torch.Tensor):
    """Rotate the query and key tensors in place of position embeddings.

    q, k     : (B, n_head, T, d_head)
    cos, sin : (T, d_head) — broadcast over batch and heads.
    """
    cos = cos[None, None, :, :].to(q.dtype)
    sin = sin[None, None, :, :].to(q.dtype)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


# ---------------------------------------------------------------------------- #
# Normalization (RMSNorm)
# ---------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """Root-mean-square LayerNorm (Zhang & Sennrich, 2019).

    Like `LayerNorm`, but it only rescales each vector by its root-mean-square —
    it skips the mean-subtraction (re-centering) *and* the bias, keeping just a
    learned per-dimension gain. That's cheaper and works as well in practice,
    which is why Llama / Mistral / T5 use it:

        RMSNorm(x) = x / sqrt(mean(x²) + eps) · weight
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute the normalization in float32 for stability (it matters under
        # mixed precision on CUDA), then cast the result back to the input dtype.
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(input_dtype)


# ---------------------------------------------------------------------------- #
# Causal multi-head self-attention
# ---------------------------------------------------------------------------- #
class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal (autoregressive) mask.

    The math, in one block:

        For an input sequence X (shape T x C) we compute three linear
        projections — queries Q, keys K, values V — then for each query
        position we take a softmax-weighted average of the values, where the
        weights come from query·key similarity:

            Attention(Q, K, V) = softmax( (Q Kᵀ) / sqrt(d_head) + M ) V

        - The dot product Q·K measures how relevant each key (past token) is
          to each query (current token).
        - We divide by sqrt(d_head) so the dot products don't grow large with
          dimension, which would push softmax into tiny-gradient regions.
        - M is the causal mask: it sets the weight of any *future* position to
          -inf so position t can only attend to positions <= t. This is what
          makes the model autoregressive (it can't peek ahead).
        - "Multi-head" means we do all of the above in parallel across n_head
          independent subspaces of size d_head = C / n_head, then concatenate.

    We implement the masked-softmax-weighted-average with
    F.scaled_dot_product_attention, which fuses it into a single fast,
    memory-efficient kernel (Flash Attention on supported GPUs) and applies the
    causal mask for us via `is_causal=True`.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        # One big linear projects the input to Q, K and V at once (3 * n_embd),
        # which is cheaper than three separate matmuls.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection that mixes the per-head results back together.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.block_size = config.block_size

    def forward(self, x: torch.Tensor, rope=None, past_kv=None, use_cache: bool = False):
        B, T, C = x.shape  # batch, sequence length, embedding dim

        # Project and split into Q, K, V, each of shape (B, T, C).
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # Reshape (B, T, C) -> (B, n_head, T, d_head) so attention runs per-head.
        d_head = C // self.n_head
        q = q.view(B, T, self.n_head, d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, d_head).transpose(1, 2)

        # Rotary position embeddings: rotate q and k by their absolute positions
        # *before* caching, so cached keys carry their own position and any new
        # query attends with the correct relative offset.
        if rope is not None:
            cos, sin = rope
            q, k = apply_rotary(q, k, cos, sin)

        # KV-cache: during incremental generation we pass only the *new* token(s)
        # in `x` and prepend the keys/values already computed for earlier
        # positions. This is the trick that makes generation fast — we never
        # recompute attention for tokens we've already processed.
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        # Sliding window: never let the cache grow past block_size — keep only the
        # most recent block_size keys/values. Because RoPE rotated each key by its
        # *absolute* position, the surviving keys stay valid after eviction, so
        # generation can run indefinitely at a fixed memory/compute cost per step.
        if use_cache and k.size(2) > self.block_size:
            k = k[:, :, -self.block_size:, :]
            v = v[:, :, -self.block_size:, :]
        present = (k, v) if use_cache else None

        # The causal mask is only needed when there is more than one query
        # position (training, or the cache "prefill" pass). When decoding a
        # single new token against a cache, that one query legitimately attends
        # to *every* cached key — they are all in its past — so no mask applies.
        # This path therefore supports prefill followed by one-token-at-a-time
        # decoding, which is exactly what generate() does.
        is_causal = q.size(2) > 1
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        # Re-assemble heads: (B, n_head, T, d_head) -> (B, T, C).
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Final output projection + residual dropout. `present` is the updated
        # (key, value) cache for this layer (None unless use_cache=True).
        return self.resid_dropout(self.c_proj(y)), present


# ---------------------------------------------------------------------------- #
# Position-wise feed-forward network (SwiGLU MLP)
# ---------------------------------------------------------------------------- #
class MLP(nn.Module):
    """Position-wise feed-forward network with a SwiGLU gate (Shazeer, 2020).

    Modern Transformers (Llama, Mistral, PaLM) replace the classic
    Linear → GELU → Linear MLP with a *gated* variant:

        SwiGLU(x) = ( SiLU(x·W_gate) ⊙ (x·W_up) ) · W_down

    One branch (`c_up`) carries the signal; the other (`c_gate`, squashed by the
    SiLU/swish non-linearity) learns a per-unit gate that modulates it elementwise
    (⊙). This data-dependent gating is more expressive than a fixed activation.

    A SwiGLU has *three* matrices instead of two, so to keep the parameter count
    equal to the usual 4·n_embd GELU MLP we set the hidden width to 8/3·n_embd
    (three matrices of that width cost the same as two 4·n_embd matrices). This is
    where most of the model's parameters live.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        # 8/3 * n_embd matches the param budget of a 4*n_embd GELU MLP; round to
        # a multiple of 8 for tidy shapes. (At n_embd=384 this is exactly 1024.)
        hidden = int(8 * config.n_embd / 3)
        hidden = (hidden + 7) // 8 * 8
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.c_up = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.c_gate(x)) * self.c_up(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


# ---------------------------------------------------------------------------- #
# Transformer block (pre-norm)
# ---------------------------------------------------------------------------- #
class Block(nn.Module):
    """One pre-norm Transformer block.

    "Pre-norm" means we normalize the input *before* each sub-layer and add the
    sub-layer's output back as a residual:

        x = x + Attention(RMSNorm(x))
        x = x + MLP(RMSNorm(x))

    Pre-norm (vs. the original post-norm) gives much more stable gradients in
    deep stacks and is what every modern GPT uses. The residual ("+ x") paths
    form a clean gradient highway from the loss all the way back to the input.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, rope=None, past_kv=None, use_cache: bool = False):
        # Pre-norm + attention, added back as a residual. The attention also
        # returns its updated KV cache so we can thread it through generation.
        attn_out, present = self.attn(self.ln_1(x), rope=rope, past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        # Pre-norm + MLP, added back as a residual.
        x = x + self.mlp(self.ln_2(x))
        return x, present


# ---------------------------------------------------------------------------- #
# The GPT model
# ---------------------------------------------------------------------------- #
class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        # The core modules, grouped for readability.
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),   # token embeddings
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=RMSNorm(config.n_embd),                          # final norm
        ))
        # Position information is injected by *rotating* q/k inside attention
        # (RoPE), so there is no learned positional-embedding table.
        self.rotary = RotaryEmbedding(config.n_embd // config.n_head, config.block_size)
        # Language-model head: projects hidden states to vocab-sized logits.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the input token embedding and the output projection are
        # the *same* matrix. This saves parameters and consistently improves
        # results — the geometry that maps tokens->vectors is reused to map
        # vectors->tokens. (Press & Wolf, 2017; used by GPT-2.)
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize all weights.
        self.apply(self._init_weights)
        # Apply a scaled init to the residual projections (GPT-2 trick): scaling
        # by 1/sqrt(2*n_layer) keeps the variance of the residual stream from
        # growing as we stack more layers.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        print(f"number of parameters: {self.get_num_params() / 1e6:.2f}M")

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self) -> int:
        """Return the total number of parameters. The token embedding is tied to
        the LM head (so it's counted once), and RoPE adds no learnable
        parameters, so this is also the non-embedding parameter count."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                past_kvs=None, use_cache: bool = False, pos_offset: int | None = None):
        """Run the model.

        Parameters
        ----------
        idx : LongTensor (B, T)
            A batch of token-id sequences. During cached generation this is just
            the new token(s) to append (often T == 1).
        targets : LongTensor (B, T), optional
            The next-token labels. If given, we also return the loss.
        past_kvs : list[tuple[Tensor, Tensor]], optional
            Per-layer cached (key, value) tensors from previous steps. When
            given, the new tokens in `idx` are positioned *after* the cached ones
            and attend back to them.
        use_cache : bool
            If True, also return the updated per-layer KV cache as a third value.
        pos_offset : int, optional
            Absolute position of the first token in `idx`. Defaults to the cache
            length; pass it explicitly for sliding-window decoding, where the
            cache is capped at block_size but positions keep growing.

        Returns
        -------
        logits : FloatTensor (B, T, vocab_size) during training, or (B, 1, vocab_size)
                 at inference (we only need the last position to predict the next token).
        loss   : scalar cross-entropy loss, or None if no targets were provided.
        present_kvs : the updated KV cache — returned **only** when use_cache=True.
        """
        B, T = idx.shape
        # Absolute position of the first token in `idx`. During cached decoding
        # the caller passes this in explicitly — it keeps growing even though a
        # sliding window caps the *cache* size — so RoPE always rotates by the
        # true position. Otherwise tokens start at 0 (or just after the cache for
        # a simple, non-sliding continuation).
        if pos_offset is None:
            pos_offset = 0 if past_kvs is None else past_kvs[0][0].size(2)
        if past_kvs is None:
            assert T <= self.config.block_size, (
                f"sequence length {T} exceeds block_size {self.config.block_size}"
            )

        # Token embeddings: (B, T) -> (B, T, n_embd). There is no positional
        # embedding to add here — position is injected inside attention by RoPE.
        tok_emb = self.transformer.wte(idx)
        x = self.transformer.drop(tok_emb)

        # Rotary cos/sin for the absolute positions of these tokens, computed
        # once and shared across all layers.
        rope = self.rotary(pos_offset, pos_offset + T)

        # Pass through the stack of Transformer blocks (threading RoPE and the
        # KV cache), then the final norm.
        presents = [] if use_cache else None
        for i, block in enumerate(self.transformer.h):
            past = past_kvs[i] if past_kvs is not None else None
            x, present = block(x, rope=rope, past_kv=past, use_cache=use_cache)
            if use_cache:
                presents.append(present)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # Training: compute logits for every position and the cross-entropy
            # loss against the shifted-by-one targets.
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        else:
            # Inference: only the last position is needed to sample the next
            # token, so we skip the (potentially large) head matmul on the rest.
            logits = self.lm_head(x[:, [-1], :])  # (B, 1, vocab_size)
            loss = None

        if use_cache:
            return logits, loss, presents
        return logits, loss

    # ------------------------------------------------------------------ #
    # Optimizer setup
    # ------------------------------------------------------------------ #
    def configure_optimizers(self, weight_decay: float, learning_rate: float,
                             betas: tuple[float, float], device_type: str):
        """Build an AdamW optimizer with sensible weight-decay groups.

        Convention (from GPT-2/nanoGPT): apply weight decay to matrices that
        participate in matmuls (all >=2D tensors: Linear/Embedding weights), but
        NOT to 1D tensors (RMSNorm gains, all biases). Decaying biases and
        norms tends to hurt.
        """
        decay_params = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        # Use the fused AdamW kernel on CUDA (faster); fall back elsewhere.
        use_fused = device_type == "cuda"
        extra = {"fused": True} if use_fused else {}
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra)
        return optimizer

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None,
                 top_p: float | None = None, use_cache: bool = True) -> torch.Tensor:
        """Autoregressively sample `max_new_tokens` tokens given a context `idx`.

        Sampling controls (combine freely):
            temperature : scales the logits before softmax. <1 sharpens the
                          distribution (more confident/repetitive), >1 flattens
                          it (more random/creative). temperature -> 0 approaches
                          greedy argmax.
            top_k       : keep only the k most likely tokens, renormalize, sample.
            top_p       : "nucleus" sampling — keep the smallest set of tokens
                          whose cumulative probability exceeds p, then sample.
            use_cache   : reuse cached keys/values so each new token costs a
                          forward over a *single* position instead of the whole
                          context — a large speedup with identical output. Set
                          False to fall back to the simple (quadratic) path.

        Returns the input with `max_new_tokens` appended (shape (B, T+max_new_tokens)).
        """
        self.eval()
        block_size = self.config.block_size
        past_kvs = None
        pos_offset = 0          # absolute position of the next token (cached path)
        for _ in range(max_new_tokens):
            if not use_cache:
                # Simple path: re-run the full forward over the (cropped) context
                # every step. Easy to read, but quadratic in sequence length.
                idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
                logits, _ = self(idx_cond)
            elif past_kvs is None:
                # Prefill: process the prompt once (cropped to the last block_size
                # tokens). RoPE only cares about relative offsets, so we re-base
                # the window to position 0 and continue from its length.
                idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]
                logits, _, past_kvs = self(idx_cond, use_cache=True)
                pos_offset = idx_cond.size(1)
            else:
                # Decode one new token at its absolute position. Attention slides
                # the window so the cache never exceeds block_size, while the
                # position keeps growing — so generation runs indefinitely at a
                # fixed cost per token (RoPE extends its tables as needed).
                logits, _, past_kvs = self(idx[:, -1:], past_kvs=past_kvs,
                                           use_cache=True, pos_offset=pos_offset)
                pos_offset += 1

            # Logits that predict the next token live at the last position.
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Temperature <= 0 means greedy decoding (just take the argmax).
            if temperature <= 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature

                # Optional top-k filtering: drop everything below the k-th best.
                if top_k is not None:
                    k = min(top_k, logits.size(-1))
                    kth_vals = torch.topk(logits, k, dim=-1).values[:, -1:]  # (B, 1)
                    logits = logits.masked_fill(logits < kth_vals, float("-inf"))

                # Optional top-p (nucleus) filtering.
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cumulative = torch.cumsum(probs, dim=-1)
                    # Remove tokens once the cumulative prob *before* them already
                    # exceeds top_p; this always keeps at least the top-1 token.
                    remove = (cumulative - probs) > top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    # Scatter the filtered logits back to their original positions.
                    logits = torch.full_like(logits, float("-inf"))
                    logits.scatter_(-1, sorted_idx, sorted_logits)

                # Convert to probabilities and sample one token.
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)

            idx = torch.cat((idx, next_id), dim=1)

        return idx


if __name__ == "__main__":
    # Quick shape/forward sanity check: python model.py
    cfg = GPTConfig(vocab_size=100, block_size=32, n_embd=64, n_head=4, n_layer=2, dropout=0.0)
    model = GPT(cfg)
    x = torch.randint(0, 100, (2, 16))
    logits, loss = model(x, targets=x)
    print("logits:", logits.shape, "loss:", float(loss))
    out = model.generate(x[:, :1], max_new_tokens=10, temperature=0.8, top_k=20, top_p=0.95)
    print("generated:", out.shape)
