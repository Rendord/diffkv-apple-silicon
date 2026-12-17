"""Quantization primitives, and the paper's key/value asymmetry claim.

The asymmetry is conditional, not universal. It holds when attention scores span many orders of
magnitude -- the regime the paper measured on Llama3-8B (seven decades) -- and inverts when
attention is flat. Both directions are asserted here, because the conditionality *is* the mechanism:
key error matters because it perturbs a sharply-peaked softmax, so with no peak there is nothing to
perturb.
"""

from __future__ import annotations

import numpy as np
import pytest

from diffkv_ref import (
    Tier,
    attention_over_compressed,
    attention_probs,
    reference_attention,
    relative_error,
    roundtrip,
    quantize,
)

N_KV_HEADS, N_TOKENS, HEAD_DIM, GROUP = 4, 96, 64, 4

# Key/query norm scale controlling softmax sharpness. 1.5 puts attention scores across ~6 decades,
# approximating the seven the paper measured; 0.5 gives a nearly flat distribution.
PEAKED_SCALE = 1.5
FLAT_SCALE = 0.5


def _make_kv(scale: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    keys = (rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)) * scale).astype(np.float32)
    values = rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)).astype(np.float32)
    queries = (
        rng.standard_normal((N_KV_HEADS * GROUP, N_TOKENS, HEAD_DIM)) * scale
    ).astype(np.float32)
    return keys, values, queries


@pytest.fixture
def peaked():
    return _make_kv(PEAKED_SCALE)


@pytest.fixture
def flat():
    return _make_kv(FLAT_SCALE)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def score_decades(queries, keys) -> float:
    """Orders of magnitude spanned by the scores the final query assigns."""
    probs = attention_probs(queries, keys, GROUP)[:, -1, :]
    nonzero = probs[probs > 1e-30]
    return float(np.log10(nonzero.max() / nonzero.min()))


def attention_error(kv, key_bits: int, value_bits: int) -> float:
    """Relative error of the attention output with the cache quantized at the given widths."""
    keys, values, queries = kv
    tiers = np.full(keys.shape[:2], Tier.HIGH, dtype=np.int8)
    exact = reference_attention(queries, keys, values, GROUP)
    got = attention_over_compressed(
        queries, roundtrip(keys, key_bits), roundtrip(values, value_bits), tiers, GROUP
    )
    return relative_error(exact, got)


# --- primitives ----------------------------------------------------------------------------


def test_roundtrip_error_falls_as_bits_rise(rng):
    x = rng.standard_normal((32, 128)).astype(np.float32)
    errors = [relative_error(x, roundtrip(x, b)) for b in (2, 4, 8)]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.01, f"8-bit error unexpectedly large: {errors[2]}"


def test_constant_vector_is_exact():
    x = np.full((4, 16), 3.5, dtype=np.float32)
    assert relative_error(x, roundtrip(x, 2)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_codes_stay_in_range(bits, rng):
    codes, _, _ = quantize(rng.standard_normal((8, 64)).astype(np.float32), bits)
    assert codes.min() >= 0
    assert codes.max() <= (1 << bits) - 1


def test_metadata_drops_the_last_axis(rng):
    x = rng.standard_normal((3, 7, 64)).astype(np.float32)
    codes, scale, zero = quantize(x, 4)
    assert codes.shape == x.shape
    assert scale.shape == zero.shape == x.shape[:-1]


@pytest.mark.parametrize("bits", [0, 9, -1])
def test_rejects_unsupported_bit_widths(bits, rng):
    with pytest.raises(ValueError):
        quantize(rng.standard_normal((2, 8)).astype(np.float32), bits)


# --- the regimes are what we think they are --------------------------------------------------


def test_peaked_regime_approximates_the_papers_score_spread(peaked):
    keys, _, queries = peaked
    assert 4.0 < score_decades(queries, keys) < 9.0


def test_flat_regime_has_little_spread(flat):
    keys, _, queries = flat
    assert score_decades(queries, keys) < 2.0


# --- the paper's central claim -----------------------------------------------------------------
#
# K8V4 and K4V8 spend the same twelve bits per element pair, so the comparison isolates *where*
# those bits are spent.


def test_k8v4_beats_k4v8_when_attention_is_peaked(peaked):
    k8v4, k4v8 = attention_error(peaked, 8, 4), attention_error(peaked, 4, 8)
    assert k8v4 < k4v8, f"asymmetry did not reproduce: K8V4={k8v4:.4g} K4V8={k4v8:.4g}"


def test_k4v2_beats_k2v4_when_attention_is_peaked(peaked):
    k4v2, k2v4 = attention_error(peaked, 4, 2), attention_error(peaked, 2, 4)
    assert k4v2 < k2v4, f"asymmetry did not reproduce: K4V2={k4v2:.4g} K2V4={k2v4:.4g}"


def test_asymmetry_inverts_when_attention_is_flat(flat):
    """Guards the mechanism: with no peak to perturb, spending bits on keys is wasted.

    A synthetic harness that failed to reproduce this inversion would be evidence the setup is not
    exercising the effect the paper describes.
    """
    k8v4, k4v8 = attention_error(flat, 8, 4), attention_error(flat, 4, 8)
    assert k4v8 < k8v4


def test_key_precision_matters_more_as_attention_sharpens():
    """The K4V8 penalty should grow with score spread; K8V4 should be roughly flat."""
    errors = [(attention_error(_make_kv(s), 8, 4), attention_error(_make_kv(s), 4, 8))
              for s in (0.5, 1.0, 1.5, 2.0)]
    k8v4 = [a for a, _ in errors]
    k4v8 = [b for _, b in errors]
    assert k4v8 == sorted(k4v8), f"K4V8 error should rise with sharpness: {k4v8}"
    assert max(k8v4) - min(k8v4) < 0.01, f"K8V4 error should be regime-insensitive: {k8v4}"


def test_high_tier_beats_low_tier(peaked):
    """K8V4 must be clearly better than K4V2, or the two-tier design has no point."""
    assert attention_error(peaked, 8, 4) < attention_error(peaked, 4, 2)


def test_one_bit_values_collapse_relative_to_two(peaked):
    """The paper's 2-bit floor for values."""
    v2, v1 = attention_error(peaked, 4, 2), attention_error(peaked, 4, 1)
    assert v1 > v2 * 1.3, f"expected a sharp drop at 1-bit values: V2={v2:.4g} V1={v1:.4g}"
