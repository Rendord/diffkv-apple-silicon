"""Attention over the packed KV cache, decomposed into two well-parallelized kernels.

The single-kernel version launched one thread per query head -- twelve threads on a 32-core GPU --
and forced a host round trip every layer to accumulate importance scores. This splits the work so
each stage has real parallelism and everything stays resident on the GPU:

1. ``logits`` -- one thread per (query head, token), dequantizing keys and taking the dot product.
2. softmax in MLX over the concatenated high and low logits, which yields the attention
   probabilities the importance scorer needs without a second pass over the cache.
3. ``weighted_values`` -- one thread per (query head, feature), summing values across tokens.

Splitting the softmax out also removes the need to merge per-tier partials: both tiers land in one
logit vector and are normalized together, so the result is exact by construction rather than by
rescaling.
"""

from __future__ import annotations

import mlx.core as mx

_LOGITS_SOURCE = """
    uint t = thread_position_in_grid.x;
    uint qh = thread_position_in_grid.y;

    uint n_tokens = k_scale_shape[1];
    uint n_q_heads = q_shape[0];
    if (t >= n_tokens || qh >= n_q_heads) { return; }

    const uint dim = DIM;
    const uint bits = KBITS;
    const uint kgroups = KGROUPS;
    const uint gsize = dim / kgroups;
    const uint per_word = 32u / bits;
    const uint words = dim / per_word;
    const uint mask = (1u << bits) - 1u;

    uint kv = qh / GROUP;

    // Pruned and out-of-tier tokens are unreachable; a real paged kernel never visits their pages.
    if (valid[kv * n_tokens + t] == 0) {
        logits[qh * n_tokens + t] = -INFINITY;
        return;
    }

    uint meta = (kv * n_tokens + t) * kgroups;
    uint base = (kv * n_tokens + t) * words;

    float dot = 0.0f;
    for (uint j = 0; j < dim; ++j) {
        uint word = k_codes[base + j / per_word];
        uint code = (word >> (bits * (j % per_word))) & mask;
        uint g = j / gsize;
        dot += q[qh * dim + j] * (float(code) * float(k_scale[meta + g]) + float(k_zero[meta + g]));
    }

    logits[qh * n_tokens + t] = dot * qscale[0];
"""

_VALUES_SOURCE = """
    uint j = thread_position_in_grid.x;
    uint qh = thread_position_in_grid.y;

    uint n_tokens = v_scale_shape[1];
    uint n_q_heads = probs_shape[0];
    const uint dim = DIM;
    if (j >= dim || qh >= n_q_heads) { return; }

    const uint bits = VBITS;
    const uint vgroups = VGROUPS;
    const uint gsize = dim / vgroups;
    const uint per_word = 32u / bits;
    const uint words = dim / per_word;
    const uint mask = (1u << bits) - 1u;
    const uint g = j / gsize;

    uint kv = qh / GROUP;
    uint word_idx = j / per_word;
    uint shift = bits * (j % per_word);

    float acc = 0.0f;
    for (uint t = 0; t < n_tokens; ++t) {
        float p = probs[qh * n_tokens + t];
        if (p == 0.0f) { continue; }

        uint code = (v_codes[(kv * n_tokens + t) * words + word_idx] >> shift) & mask;
        uint meta = (kv * n_tokens + t) * vgroups + g;
        acc += p * (float(code) * float(v_scale[meta]) + float(v_zero[meta]));
    }

    out[qh * dim + j] = acc;
"""

_logits_kernel = mx.fast.metal_kernel(
    name="diffkv_logits",
    input_names=["q", "k_codes", "k_scale", "k_zero", "valid", "qscale"],
    output_names=["logits"],
    source=_LOGITS_SOURCE,
)

_values_kernel = mx.fast.metal_kernel(
    name="diffkv_weighted_values",
    input_names=["probs", "v_codes", "v_scale", "v_zero"],
    output_names=["out"],
    source=_VALUES_SOURCE,
)


def _tile(n: int, limit: int = 32) -> int:
    return min(n, limit)


def packed_logits(
    q: mx.array,
    k_codes: mx.array,
    k_scale: mx.array,
    k_zero: mx.array,
    valid: mx.array,
    *,
    key_bits: int,
    kv_group_size: int,
    key_groups: int = 1,
    scale: float | None = None,
) -> mx.array:
    """Attention logits against packed keys, ``[n_query_heads, n_tokens]``.

    Invalid tokens come back as ``-inf`` so they vanish under a subsequent softmax.
    """
    n_q_heads, head_dim = q.shape
    n_tokens = k_scale.shape[1]
    if scale is None:
        scale = head_dim**-0.5

    (logits,) = _logits_kernel(
        inputs=[q.astype(mx.float32), k_codes, k_scale, k_zero, valid,
                mx.array([scale], dtype=mx.float32)],
        template=[("DIM", head_dim), ("KBITS", key_bits), ("KGROUPS", key_groups),
                  ("GROUP", kv_group_size)],
        grid=(n_tokens, n_q_heads, 1),
        threadgroup=(_tile(n_tokens), _tile(n_q_heads), 1),
        output_shapes=[(n_q_heads, n_tokens)],
        output_dtypes=[mx.float32],
    )
    return logits


def weighted_values(
    probs: mx.array,
    v_codes: mx.array,
    v_scale: mx.array,
    v_zero: mx.array,
    *,
    value_bits: int,
    kv_group_size: int,
    head_dim: int,
    value_groups: int = 1,
) -> mx.array:
    """``sum_t probs[t] * value[t]`` over packed values, ``[n_query_heads, head_dim]``."""
    n_q_heads = probs.shape[0]

    (out,) = _values_kernel(
        inputs=[probs.astype(mx.float32), v_codes, v_scale, v_zero],
        template=[("DIM", head_dim), ("VBITS", value_bits), ("VGROUPS", value_groups),
                  ("GROUP", kv_group_size)],
        grid=(head_dim, n_q_heads, 1),
        threadgroup=(_tile(head_dim), _tile(n_q_heads), 1),
        output_shapes=[(n_q_heads, head_dim)],
        output_dtypes=[mx.float32],
    )
    return out


def two_tier_attention(
    q: mx.array,
    high,
    low,
    high_valid: mx.array,
    low_valid: mx.array,
    *,
    kv_group_size: int,
    head_dim: int,
    scale: float | None = None,
    low_occupied: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Exact attention across both precision tiers.

    ``high`` and ``low`` are tier stores exposing packed codes and metadata. Returns
    ``(out, probs_high, probs_low)``; the probabilities are the attention distribution over each
    tier's tokens, already normalized against the combined mass, and feed importance scoring
    directly.
    """
    # An empty tier is skipped outright -- with the low tier disabled this halves the work, and a
    # kernel over an all-invalid mask produces nothing but -inf.
    use_low = low_occupied and low is not None

    logits_high = packed_logits(
        q, high.k_codes, high.k_scale, high.k_zero, high_valid,
        key_bits=high.key_bits, key_groups=high.key_groups,
        kv_group_size=kv_group_size, scale=scale,
    )
    if use_low:
        logits_low = packed_logits(
            q, low.k_codes, low.k_scale, low.k_zero, low_valid,
            key_bits=low.key_bits, key_groups=low.key_groups,
            kv_group_size=kv_group_size, scale=scale,
        )
        # One softmax over the union of both tiers: exact, with no partial-merge rescaling.
        joint = mx.concatenate([logits_high, logits_low], axis=1)
    else:
        joint = logits_high
    n_high = logits_high.shape[1]

    peak = mx.max(joint, axis=1, keepdims=True)
    # A head whose every token is pruned would give -inf here; keep the row finite and all-zero.
    peak = mx.where(mx.isneginf(peak), 0.0, peak)
    weights = mx.exp(joint - peak)
    total = mx.sum(weights, axis=1, keepdims=True)
    probs = weights / mx.maximum(total, 1e-30)

    probs_high = probs[:, :n_high]
    out = weighted_values(
        probs_high, high.v_codes, high.v_scale, high.v_zero,
        value_bits=high.value_bits, value_groups=high.value_groups,
        kv_group_size=kv_group_size, head_dim=head_dim,
    )

    if use_low:
        probs_low = probs[:, n_high:]
        out = out + weighted_values(
            probs_low, low.v_codes, low.v_scale, low.v_zero,
            value_bits=low.value_bits, value_groups=low.value_groups,
            kv_group_size=kv_group_size, head_dim=head_dim,
        )
    else:
        probs_low = mx.zeros_like(probs_high)

    return out, probs_high, probs_low
