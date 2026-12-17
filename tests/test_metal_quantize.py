"""The Metal quantize/pack kernel, checked against the NumPy reference.

Equivalence here is exact, not approximate: both paths quantize against the same FP16 metadata with
the same rounding, so any discrepancy is a bug rather than a tolerance issue.
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from diffkv_metal import pack_bits_per_word, quantize_pack, unpack_reference
from diffkv_ref import check_fp16_metadata, dequantize, fp16_metadata_overflows, quantize

BIT_WIDTHS = [2, 4, 8]


def reference_roundtrip(x: np.ndarray, bits: int) -> np.ndarray:
    return dequantize(*quantize(x, bits))


def kernel_roundtrip(x: np.ndarray, bits: int) -> np.ndarray:
    codes, scales, zeros = quantize_pack(mx.array(x), bits)
    mx.eval(codes, scales, zeros)
    return unpack_reference(codes, scales, zeros, bits, x.shape[-1])


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_matches_reference_exactly(bits, rng):
    x = rng.standard_normal((16, 64)).astype(np.float32)
    assert np.array_equal(kernel_roundtrip(x, bits), reference_roundtrip(x, bits))


@pytest.mark.parametrize("bits", BIT_WIDTHS)
@pytest.mark.parametrize("shape", [(1, 32), (7, 128), (257, 64), (1024, 256)])
def test_matches_reference_across_shapes(bits, shape, rng):
    x = rng.standard_normal(shape).astype(np.float32)
    assert np.array_equal(kernel_roundtrip(x, bits), reference_roundtrip(x, bits))


@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_packed_shape_is_the_expected_density(bits, rng):
    dim = 128
    x = rng.standard_normal((8, dim)).astype(np.float32)
    codes, _, _ = quantize_pack(mx.array(x), bits)
    assert codes.shape == (8, dim * bits // 32)


@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_packing_actually_saves_memory(bits, rng):
    """The point of the exercise: packed codes plus metadata must beat FP16."""
    n, dim = 64, 128
    x = rng.standard_normal((n, dim)).astype(np.float32)
    codes, scales, zeros = quantize_pack(mx.array(x), bits)
    mx.eval(codes, scales, zeros)

    packed = codes.nbytes + scales.nbytes + zeros.nbytes
    fp16 = n * dim * 2
    assert packed < fp16
    # Metadata is two FP16 per vector, so density should be near the bit-width ratio.
    assert packed / fp16 == pytest.approx(bits / 16, abs=0.02)


@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_constant_vectors_survive(bits):
    x = np.concatenate([
        np.full((1, 64), 3.5, dtype=np.float32),
        np.zeros((1, 64), dtype=np.float32),
        np.full((1, 64), -2.25, dtype=np.float32),
    ])
    got = kernel_roundtrip(x, bits)
    assert np.allclose(got, x, atol=1e-3)


@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_codes_never_exceed_their_width(bits, rng):
    x = rng.standard_normal((32, 64)).astype(np.float32) * 100
    codes, _, _ = quantize_pack(mx.array(x), bits)
    mx.eval(codes)

    words = np.array(codes, copy=False)
    per_word = pack_bits_per_word(bits)
    mask = (1 << bits) - 1
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    lanes = (words[..., None] >> shifts) & mask
    assert lanes.max() <= mask


@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_wide_but_representable_magnitudes_round_trip(bits):
    """Realistic KV activations span orders of magnitude but stay well inside FP16 range."""
    x = np.array([[1e-4] * 32 + [1e3] * 32], dtype=np.float32)
    got = kernel_roundtrip(x, bits)
    assert np.isfinite(got).all()
    assert got[0, -1] == pytest.approx(1e3, rel=0.02)
    assert np.array_equal(got, reference_roundtrip(x, bits))


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_fp16_metadata_overflow_is_detected(bits):
    """Beyond FP16 range the metadata goes inf and the cache fills with NaN.

    The kernel does not guard -- that would cost a device sync per call -- so the guard is a
    separate check, and this pins both halves of that contract.
    """
    x = np.array([[1e-8] * 32 + [1e8] * 32], dtype=np.float32)

    assert fp16_metadata_overflows(x, bits).all()
    with pytest.raises(ValueError, match="FP16 metadata range"):
        check_fp16_metadata(x, bits)

    # Documented failure mode: NaN, not silently saturated values.
    assert np.isnan(kernel_roundtrip(x, bits)).any()


@pytest.mark.parametrize("bits", BIT_WIDTHS)
def test_values_just_inside_fp16_range_are_fine(bits, rng):
    x = (rng.random((8, 64)).astype(np.float32) * 60000) - 30000
    assert not fp16_metadata_overflows(x, bits).any()
    got = kernel_roundtrip(x, bits)
    assert np.isfinite(got).all()
    assert np.array_equal(got, reference_roundtrip(x, bits))


def test_rejects_dim_not_divisible_by_lane_count(rng):
    x = mx.array(rng.standard_normal((4, 30)).astype(np.float32))
    with pytest.raises(ValueError, match="multiple of"):
        quantize_pack(x, 4)  # 30 is not a multiple of 8


def test_rejects_bit_width_that_does_not_divide_32(rng):
    x = mx.array(rng.standard_normal((4, 64)).astype(np.float32))
    with pytest.raises(ValueError, match="divide 32"):
        quantize_pack(x, 3)


def test_rejects_non_2d_input(rng):
    x = mx.array(rng.standard_normal((2, 4, 8)).astype(np.float32))
    with pytest.raises(ValueError, match="n_vectors, dim"):
        quantize_pack(x, 4)


def test_runs_on_the_gpu():
    assert mx.default_device() == mx.Device(mx.gpu, 0)
