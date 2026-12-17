"""Attention over the packed KV cache, in Metal. **Superseded by fast_attention.py.**

Kept as a reference implementation of the flash-style partial-merge approach: each tier produces an
unnormalized partial and ``combine_partials`` rescales them onto a shared maximum. It is correct and
still tested, but it launches one thread per query head, and the decode path uses the decomposed
kernels in ``fast_attention`` instead. Do not wire this back into the cache.


Emits attention scores as a side output. MLX's fused attention returns only the output, and a
separate scoring pass would re-read the whole cache to recompute numbers this kernel already has in
registers -- which is the memory the compression is meant to save.

Results are returned *unnormalized*, in flash-attention form: the partial output, the running max
logit, and the sum of exponentials. Two tiers compose by calling this once per tier and merging with
:func:`combine_partials`, which is what lets one kernel serve a cache whose key and value bit-widths
differ between tokens.
"""

from __future__ import annotations

import mlx.core as mx

_SOURCE = """
    uint qh = thread_position_in_grid.x;
    uint n_q_heads = q_shape[0];
    if (qh >= n_q_heads) { return; }

    const uint dim = DIM;
    const uint kbits = KBITS;
    const uint vbits = VBITS;
    const uint group = GROUP;
    const uint kgroups = KGROUPS;
    const uint vgroups = VGROUPS;
    const uint kgsize = dim / kgroups;
    const uint vgsize = dim / vgroups;

    const uint k_per_word = 32u / kbits;
    const uint v_per_word = 32u / vbits;
    const uint k_words = dim / k_per_word;
    const uint v_words = dim / v_per_word;
    const uint k_mask = (1u << kbits) - 1u;
    const uint v_mask = (1u << vbits) - 1u;

    uint n_tokens = k_scale_shape[1];
    uint kv = qh / group;
    float scale = qscale[0];

    // Pass 1: logits, tracking the running max for a numerically safe exponential.
    float m = -INFINITY;
    for (uint t = 0; t < n_tokens; ++t) {
        if (valid[kv * n_tokens + t] == 0) { scores[qh * n_tokens + t] = 0.0f; continue; }

        uint kmeta = (kv * n_tokens + t) * kgroups;
        uint kbase = (kv * n_tokens + t) * k_words;

        float dot = 0.0f;
        for (uint j = 0; j < dim; ++j) {
            uint word = k_codes[kbase + j / k_per_word];
            uint code = (word >> (kbits * (j % k_per_word))) & k_mask;
            uint g = j / kgsize;
            dot += q[qh * dim + j] * (float(code) * float(k_scale[kmeta + g])
                                      + float(k_zero[kmeta + g]));
        }

        float logit = dot * scale;
        scores[qh * n_tokens + t] = logit;
        m = max(m, logit);
    }

    // An all-pruned head contributes nothing; leave the partial at zero.
    if (isinf(m)) {
        m_out[qh] = -INFINITY;
        l_out[qh] = 0.0f;
        for (uint j = 0; j < dim; ++j) { out[qh * dim + j] = 0.0f; }
        return;
    }

    // Pass 2: exponentiate against the max and accumulate the value-weighted sum.
    float l = 0.0f;
    for (uint j = 0; j < dim; ++j) { out[qh * dim + j] = 0.0f; }

    for (uint t = 0; t < n_tokens; ++t) {
        if (valid[kv * n_tokens + t] == 0) { continue; }

        float p = exp(scores[qh * n_tokens + t] - m);
        scores[qh * n_tokens + t] = p;
        l += p;

        uint vmeta = (kv * n_tokens + t) * vgroups;
        uint vbase = (kv * n_tokens + t) * v_words;

        for (uint j = 0; j < dim; ++j) {
            uint word = v_codes[vbase + j / v_per_word];
            uint code = (word >> (vbits * (j % v_per_word))) & v_mask;
            uint g = j / vgsize;
            out[qh * dim + j] += p * (float(code) * float(v_scale[vmeta + g])
                                      + float(v_zero[vmeta + g]));
        }
    }

    m_out[qh] = m;
    l_out[qh] = l;
"""

_kernel = mx.fast.metal_kernel(
    name="diffkv_packed_attention",
    input_names=[
        "q",
        "k_codes",
        "k_scale",
        "k_zero",
        "v_codes",
        "v_scale",
        "v_zero",
        "valid",
        "qscale",
    ],
    output_names=["out", "m_out", "l_out", "scores"],
    source=_SOURCE,
)


def packed_attention(
    q: mx.array,
    k_codes: mx.array,
    k_scale: mx.array,
    k_zero: mx.array,
    v_codes: mx.array,
    v_scale: mx.array,
    v_zero: mx.array,
    valid: mx.array,
    *,
    key_bits: int,
    value_bits: int,
    kv_group_size: int,
    key_groups: int = 1,
    value_groups: int = 1,
    scale: float | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Unnormalized attention of one query per head against a packed cache.

    ``q`` is ``[n_query_heads, head_dim]``; the cache arrays are ``[n_kv_heads, n_tokens, ...]``.
    ``valid`` is a uint8 mask where zero marks a pruned token.

    Returns ``(out, m, l, scores)``: the partial output, the max logit, the sum of exponentials, and
    per-token ``exp(logit - m)``. Divide ``out`` by ``l`` for a single-tier result, or pass two of
    these to :func:`combine_partials`.
    """
    n_q_heads, head_dim = q.shape
    n_kv_heads, n_tokens = k_scale.shape[0], k_scale.shape[1]

    if n_q_heads != n_kv_heads * kv_group_size:
        raise ValueError(
            f"{n_q_heads} query heads != {n_kv_heads} KV heads x group {kv_group_size}"
        )
    for bits, name in ((key_bits, "key_bits"), (value_bits, "value_bits")):
        if 32 % bits:
            raise ValueError(f"{name} must divide 32, got {bits}")
        if head_dim % (32 // bits):
            raise ValueError(f"head_dim {head_dim} incompatible with {bits}-bit packing")

    if scale is None:
        scale = head_dim ** -0.5

    return _kernel(
        inputs=[
            q.astype(mx.float32),
            k_codes,
            k_scale,
            k_zero,
            v_codes,
            v_scale,
            v_zero,
            valid,
            mx.array([scale], dtype=mx.float32),
        ],
        template=[
            ("DIM", head_dim),
            ("KBITS", key_bits),
            ("VBITS", value_bits),
            ("GROUP", kv_group_size),
            ("KGROUPS", key_groups),
            ("VGROUPS", value_groups),
        ],
        grid=(n_q_heads, 1, 1),
        threadgroup=(min(n_q_heads, 256), 1, 1),
        output_shapes=[(n_q_heads, head_dim), (n_q_heads,), (n_q_heads,), (n_q_heads, n_tokens)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )


def combine_partials(
    out_a: mx.array,
    m_a: mx.array,
    l_a: mx.array,
    out_b: mx.array,
    m_b: mx.array,
    l_b: mx.array,
) -> mx.array:
    """Merge two unnormalized partials into the normalized attention output.

    Rescales both sides onto a shared maximum before summing, so a tier whose logits are far smaller
    cannot overflow or vanish when the two are combined.
    """
    m = mx.maximum(m_a, m_b)
    # An empty partial carries m = -inf; the correction term must go to zero, not NaN.
    corr_a = mx.where(mx.isneginf(m_a), 0.0, mx.exp(m_a - m))
    corr_b = mx.where(mx.isneginf(m_b), 0.0, mx.exp(m_b - m))

    l = l_a * corr_a + l_b * corr_b
    out = out_a * corr_a[:, None] + out_b * corr_b[:, None]
    return out / mx.maximum(l, 1e-30)[:, None]
