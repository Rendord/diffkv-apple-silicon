"""Asymmetric affine quantization, the primitive under DiffKV's K8V4 / K4V2 tiers.

Quantization is per vector -- one scale and zero point per token per head -- with metadata kept at
FP16. Keys always receive more bits than values: a key enters the shared softmax denominator and so
perturbs every token's score, while a value error only scales one token's contribution.
"""

from __future__ import annotations

import numpy as np

# Paper's two precision tiers, as (key_bits, value_bits).
K8V4 = (8, 4)
K4V2 = (4, 2)

# Values below 2 bits collapse accuracy to near zero (paper, §3.1 ablations).
MIN_VALUE_BITS = 2

# Largest finite FP16. Metadata is stored at FP16 (paper §4), so a vector whose zero point or scale
# exceeds this produces inf metadata and a cache full of NaN. Real KV activations sit far inside this
# range; the guard exists because the failure is silent at the point it is introduced.
FP16_MAX = 65504.0


def fp16_metadata_overflows(x: np.ndarray, bits: int) -> np.ndarray:
    """Per-vector mask of inputs whose FP16 scale or zero point would overflow.

    Not called on the hot path -- on the Metal side that would force a device sync. Use it when
    wiring up a new model, and in tests.
    """
    levels = (1 << bits) - 1
    xmin = x.min(axis=-1)
    xmax = x.max(axis=-1)
    return (np.abs(xmin) > FP16_MAX) | ((xmax - xmin) / levels > FP16_MAX)


def check_fp16_metadata(x: np.ndarray, bits: int) -> None:
    """Raise if any vector in ``x`` would overflow FP16 metadata at ``bits``."""
    bad = fp16_metadata_overflows(x, bits)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} of {bad.size} vectors exceed FP16 metadata range at {bits}-bit; "
            f"max |value| is {np.abs(x).max():.3g} against an FP16 limit of {FP16_MAX:g}"
        )



def quantize(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize the last axis of ``x`` to ``bits``, returning (codes, scale, zero).

    Codes are uint8 -- packing into sub-byte lanes happens in the page layout, not here. Scale and
    zero are FP16, matching the paper's metadata precision, and carry one fewer axis than ``x``.

    Values beyond FP16 range yield inf metadata and NaN on dequantization; see
    :func:`check_fp16_metadata`. The overflow is left to propagate rather than saturated, because a
    NaN surfaces immediately while a saturated value would be silently wrong.
    """
    if bits < 1 or bits > 8:
        raise ValueError(f"bits must be in [1, 8], got {bits}")

    levels = (1 << bits) - 1
    xmin = x.min(axis=-1, keepdims=True)
    xmax = x.max(axis=-1, keepdims=True)

    scale = (xmax - xmin) / levels
    # A constant vector has zero range; any nonzero scale reconstructs it exactly via the zero point.
    scale = np.where(scale == 0, 1.0, scale)

    scale16 = scale.astype(np.float16)
    zero16 = xmin.astype(np.float16)

    # Quantize against the FP16 metadata that dequantization will actually see, so the round trip
    # does not carry error the kernel would not have.
    codes = np.rint((x - zero16.astype(np.float32)) / scale16.astype(np.float32))
    codes = np.clip(codes, 0, levels).astype(np.uint8)

    return codes, scale16.squeeze(-1), zero16.squeeze(-1)


def dequantize(codes: np.ndarray, scale: np.ndarray, zero: np.ndarray) -> np.ndarray:
    """Inverse of :func:`quantize`, in FP32."""
    return codes.astype(np.float32) * scale[..., None].astype(np.float32) + zero[..., None].astype(
        np.float32
    )


def roundtrip(x: np.ndarray, bits: int) -> np.ndarray:
    """Quantize then dequantize -- the error a kernel reading this cache would observe."""
    return dequantize(*quantize(x, bits))


def quantize_grouped(
    x: np.ndarray, bits: int, groups: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize with the last axis split into ``groups`` chunks, each with its own scale and zero.

    Grouping is what makes low bit-widths survivable: one outlier channel pollutes only its own
    chunk instead of the whole vector. The reference implementation uses 1 group for 8-bit keys but
    2 for 4-bit values, 2 for 4-bit keys, and 4 for 2-bit values -- finer grouping as precision
    falls. Metadata cost scales with the group count, so this trades bytes for accuracy.

    Returns ``(codes, scale, zero)`` with codes shaped like ``x`` and metadata ``(*lead, groups)``.
    """
    *lead, dim = x.shape
    if dim % groups:
        raise ValueError(f"last axis {dim} not divisible by {groups} groups")

    grouped = x.reshape(*lead, groups, dim // groups)
    codes, scale, zero = quantize(grouped, bits)
    return codes.reshape(x.shape), scale, zero


def dequantize_grouped(
    codes: np.ndarray, scale: np.ndarray, zero: np.ndarray, groups: int
) -> np.ndarray:
    """Inverse of :func:`quantize_grouped`."""
    *lead, dim = codes.shape
    grouped = codes.reshape(*lead, groups, dim // groups)
    return dequantize(grouped, scale, zero).reshape(codes.shape)


def roundtrip_grouped(x: np.ndarray, bits: int, groups: int) -> np.ndarray:
    return dequantize_grouped(*quantize_grouped(x, bits, groups), groups)


def relative_error(x: np.ndarray, x_hat: np.ndarray) -> float:
    """Frobenius relative error, the summary statistic used across the reference tests."""
    denom = np.linalg.norm(x)
    if denom == 0:
        return 0.0
    return float(np.linalg.norm(x - x_hat) / denom)
