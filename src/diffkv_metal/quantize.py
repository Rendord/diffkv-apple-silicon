"""Asymmetric affine quantization and sub-byte packing, in Metal.

One thread per vector: it reduces min/max over the feature dimension, derives an FP16 scale and zero
point, then packs the codes into uint32 words. Correctness first -- a per-vector reduction inside a
single thread is not the fast shape, but it is the shape that is easy to check against
``diffkv_ref.quantize``.

Quantization deliberately happens against the *FP16* metadata rather than the FP32 values, matching
the reference, so the round trip carries no error the attention kernel would not also see.
"""

from __future__ import annotations

import mlx.core as mx

_SOURCE = """
    uint v = thread_position_in_grid.x;
    uint n_vectors = x_shape[0];
    if (v >= n_vectors) { return; }

    const uint dim = DIM;
    const uint bits = BITS;
    const uint groups = GROUPS;
    const uint gsize = dim / groups;
    const uint per_word = 32u / bits;
    const uint words = dim / per_word;
    const float levels = float((1u << bits) - 1u);

    uint base = v * dim;

    for (uint g = 0; g < groups; ++g) {
        uint start = g * gsize;
        float lo = x[base + start];
        float hi = lo;
        for (uint j = 1; j < gsize; ++j) {
            float t = x[base + start + j];
            lo = min(lo, t);
            hi = max(hi, t);
        }

        float s = (hi - lo) / levels;
        // A constant group has zero range; any nonzero scale reconstructs it via the zero point.
        if (s == 0.0f) { s = 1.0f; }

        scales[v * groups + g] = half(s);
        zeros[v * groups + g] = half(lo);
    }

    // Quantize against the metadata that dequantization will actually read.
    for (uint w = 0; w < words; ++w) {
        uint acc = 0u;
        for (uint k = 0; k < per_word; ++k) {
            uint j = w * per_word + k;
            uint g = j / gsize;
            float s_f = float(scales[v * groups + g]);
            float z_f = float(zeros[v * groups + g]);
            int q = int(rint((x[base + j] - z_f) / s_f));
            q = clamp(q, 0, int(levels));
            acc |= uint(q) << (bits * k);
        }
        codes[v * words + w] = acc;
    }
"""

_kernel = mx.fast.metal_kernel(
    name="diffkv_quantize_pack",
    input_names=["x"],
    output_names=["codes", "scales", "zeros"],
    source=_SOURCE,
)


def pack_bits_per_word(bits: int) -> int:
    """How many codes fit in one uint32 word."""
    if 32 % bits:
        raise ValueError(f"bits must divide 32, got {bits}")
    return 32 // bits


def quantize_pack(
    x: mx.array, bits: int, groups: int = 1
) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize ``[n_vectors, dim]`` to ``bits`` and pack into uint32 words.

    ``groups`` splits the feature axis into independently-scaled chunks. Finer grouping is what
    makes low bit-widths usable -- one outlier channel pollutes only its own chunk -- at the cost of
    proportionally more FP16 metadata.

    Returns ``(codes, scales, zeros)``: codes ``[n_vectors, dim * bits / 32]``, metadata
    ``[n_vectors, groups]``.

    Metadata is FP16, so a vector whose zero point or scale exceeds 65504 yields inf metadata and
    NaN on dequantization. The range is not checked here -- doing so would force a device sync on
    the hot path. Validate once with ``diffkv_ref.check_fp16_metadata`` when wiring up a new model.
    """
    if x.ndim != 2:
        raise ValueError(f"expected [n_vectors, dim], got shape {x.shape}")

    n_vectors, dim = x.shape
    per_word = pack_bits_per_word(bits)
    if dim % per_word:
        raise ValueError(f"dim {dim} must be a multiple of {per_word} for {bits}-bit packing")
    if dim % groups:
        raise ValueError(f"dim {dim} must be a multiple of {groups} groups")
    if (dim // groups) % per_word:
        raise ValueError(
            f"group size {dim // groups} must be a multiple of {per_word} so groups do not "
            f"straddle a packed word"
        )

    codes, scales, zeros = _kernel(
        inputs=[x.astype(mx.float32)],
        template=[("DIM", dim), ("BITS", bits), ("GROUPS", groups)],
        grid=(n_vectors, 1, 1),
        threadgroup=(min(n_vectors, 256), 1, 1),
        output_shapes=[(n_vectors, dim // per_word), (n_vectors, groups), (n_vectors, groups)],
        output_dtypes=[mx.uint32, mx.float16, mx.float16],
    )
    return codes, scales, zeros


def unpack_reference(
    codes: mx.array, scales: mx.array, zeros: mx.array, bits: int, dim: int, groups: int = 1
):
    """Dequantize packed codes on the host. Used only to check the kernel, never in the hot path."""
    import numpy as np

    per_word = pack_bits_per_word(bits)
    mask = (1 << bits) - 1
    words = np.array(codes, copy=False).astype(np.uint32)

    shifts = np.arange(per_word, dtype=np.uint32) * bits
    lanes = (words[..., None] >> shifts) & mask
    q = lanes.reshape(words.shape[0], -1)[:, :dim]

    n = words.shape[0]
    s = np.array(scales, copy=False).astype(np.float32).reshape(n, groups, 1)
    z = np.array(zeros, copy=False).astype(np.float32).reshape(n, groups, 1)
    out = q.reshape(n, groups, dim // groups).astype(np.float32) * s + z
    return out.reshape(n, dim)
