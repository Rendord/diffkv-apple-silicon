"""Reference attention over the compressed cache.

This is the numerical ground truth the Metal attention kernel gets tested against. It reproduces
what the kernel must do -- walk high-precision tokens, then low-precision ones, dequantizing each on
the fly and skipping pruned tokens -- without any of the layout or parallelism concerns.
"""

from __future__ import annotations

import numpy as np

from .importance import Tier
from .pages import PageConfig
from .quant import quantize, dequantize


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def compress_cache(
    keys: np.ndarray,
    values: np.ndarray,
    tiers: np.ndarray,
    cfg: PageConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Round-trip a KV cache through its assigned precision tiers.

    ``keys`` and ``values`` are ``[n_kv_heads, n_tokens, head_dim]``. Returns dequantized tensors of
    the same shape, with pruned token slots zeroed. Pruned tokens are excluded from attention by
    :func:`attention_over_compressed`, not by their stored value, so the zeros are inert.
    """
    k_hat = np.zeros_like(keys, dtype=np.float32)
    v_hat = np.zeros_like(values, dtype=np.float32)

    for tier, spec in ((Tier.HIGH, cfg.high), (Tier.LOW, cfg.low)):
        mask = tiers == tier
        if not mask.any():
            continue
        k_hat[mask] = dequantize(*quantize(keys[mask], spec.key_bits))
        v_hat[mask] = dequantize(*quantize(values[mask], spec.value_bits))

    return k_hat, v_hat


def attention_over_compressed(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    tiers: np.ndarray,
    kv_group_size: int,
    causal: bool = True,
) -> np.ndarray:
    """Attention with pruned tokens masked out.

    ``queries`` is ``[n_query_heads, n_queries, head_dim]``; ``keys``/``values`` are
    ``[n_kv_heads, n_tokens, head_dim]``. Returns ``[n_query_heads, n_queries, head_dim]``.
    """
    n_q_heads, n_queries, head_dim = queries.shape
    n_kv_heads, n_tokens, _ = keys.shape

    if n_q_heads != n_kv_heads * kv_group_size:
        raise ValueError(
            f"{n_q_heads} query heads != {n_kv_heads} KV heads x group {kv_group_size}"
        )

    scale = 1.0 / np.sqrt(head_dim)
    out = np.zeros_like(queries, dtype=np.float32)

    for qh in range(n_q_heads):
        kv = qh // kv_group_size
        logits = (queries[qh].astype(np.float32) @ keys[kv].astype(np.float32).T) * scale

        # Pruned tokens are unreachable; a real kernel simply never visits their pages.
        logits[:, tiers[kv] == Tier.PRUNED] = -np.inf

        if causal:
            # Queries are the trailing ``n_queries`` positions of the sequence.
            q_pos = np.arange(n_queries) + (n_tokens - n_queries)
            logits[np.arange(n_tokens)[None, :] > q_pos[:, None]] = -np.inf

        # A query whose every key was pruned would produce all -inf; keep it finite and zeroed.
        all_masked = np.isneginf(logits).all(axis=-1)
        logits[all_masked] = 0.0

        probs = softmax(logits, axis=-1)
        probs[all_masked] = 0.0
        out[qh] = probs @ values[kv].astype(np.float32)

    return out


def reference_attention(
    queries: np.ndarray,
    keys: np.ndarray,
    values: np.ndarray,
    kv_group_size: int,
    causal: bool = True,
) -> np.ndarray:
    """Uncompressed FP16-cache attention -- the quality baseline."""
    tiers = np.full(keys.shape[:2], Tier.HIGH, dtype=np.int8)
    return attention_over_compressed(queries, keys, values, tiers, kv_group_size, causal)


def attention_probs(
    queries: np.ndarray,
    keys: np.ndarray,
    kv_group_size: int,
) -> np.ndarray:
    """Causal attention probabilities, ``[n_query_heads, n_tokens, n_tokens]``.

    Importance scoring needs the score matrix that a fused attention kernel does not return. This
    materializes it, which is fine for the reference and is exactly the cost the Metal path has to
    avoid paying.
    """
    n_q_heads, n_tokens, head_dim = queries.shape
    n_kv_heads = keys.shape[0]
    scale = 1.0 / np.sqrt(head_dim)

    probs = np.zeros((n_q_heads, n_tokens, n_tokens), dtype=np.float32)
    causal_mask = np.arange(n_tokens)[None, :] > np.arange(n_tokens)[:, None]

    for qh in range(n_q_heads):
        kv = qh // kv_group_size
        logits = (queries[qh].astype(np.float32) @ keys[kv].astype(np.float32).T) * scale
        logits[causal_mask] = -np.inf
        probs[qh] = softmax(logits, axis=-1)

    return probs
