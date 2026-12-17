"""The Metal packed-attention kernel and two-tier composition.

Unlike the quantize kernel, equivalence here is approximate: the kernel accumulates in a different
order than NumPy, so float32 reassociation makes exact equality the wrong bar.
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from diffkv_metal import combine_partials, packed_attention, quantize_pack
from diffkv_ref import (
    Tier,
    attention_over_compressed,
    dequantize,
    quantize,
    relative_error,
)

N_KV_HEADS, N_TOKENS, HEAD_DIM, GROUP = 2, 48, 64, 3
N_Q_HEADS = N_KV_HEADS * GROUP
TIERS = [(8, 4), (4, 2)]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def kv(rng):
    k = rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)).astype(np.float32)
    v = rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)).astype(np.float32)
    q = rng.standard_normal((N_Q_HEADS, HEAD_DIM)).astype(np.float32)
    return k, v, q


def pack_cache(k, v, key_bits, value_bits):
    """Quantize and pack a whole cache, reshaped for the kernel."""
    n_kv, n_tok, dim = k.shape
    kc, ks, kz = quantize_pack(mx.array(k.reshape(-1, dim)), key_bits)
    vc, vs, vz = quantize_pack(mx.array(v.reshape(-1, dim)), value_bits)
    return (
        kc.reshape(n_kv, n_tok, -1), ks.reshape(n_kv, n_tok), kz.reshape(n_kv, n_tok),
        vc.reshape(n_kv, n_tok, -1), vs.reshape(n_kv, n_tok), vz.reshape(n_kv, n_tok),
    )


def run_kernel(k, v, q, valid, key_bits, value_bits):
    cache = pack_cache(k, v, key_bits, value_bits)
    out, m, l, scores = packed_attention(
        mx.array(q), *cache, mx.array(valid.astype(np.uint8)),
        key_bits=key_bits, value_bits=value_bits, kv_group_size=GROUP,
    )
    mx.eval(out, m, l, scores)
    return out, m, l, scores


def reference(k, v, q, tiers, key_bits, value_bits):
    """Reference attention with the same dequantized cache the kernel sees."""
    n_kv, n_tok, dim = k.shape
    k_hat = dequantize(*quantize(k.reshape(-1, dim), key_bits)).reshape(k.shape)
    v_hat = dequantize(*quantize(v.reshape(-1, dim), value_bits)).reshape(v.shape)
    return attention_over_compressed(q[:, None, :], k_hat, v_hat, tiers, GROUP, causal=False)[:, 0, :]


# --- single tier -------------------------------------------------------------------------------


@pytest.mark.parametrize("key_bits,value_bits", TIERS)
def test_matches_reference(kv, key_bits, value_bits):
    k, v, q = kv
    valid = np.ones((N_KV_HEADS, N_TOKENS))
    out, _, l, _ = run_kernel(k, v, q, valid, key_bits, value_bits)

    got = np.array(out) / np.array(l)[:, None]
    want = reference(k, v, q, np.full(k.shape[:2], Tier.HIGH, dtype=np.int8), key_bits, value_bits)
    assert relative_error(want, got) < 1e-5


@pytest.mark.parametrize("key_bits,value_bits", TIERS)
def test_scores_are_attention_probabilities(kv, key_bits, value_bits):
    k, v, q = kv
    valid = np.ones((N_KV_HEADS, N_TOKENS))
    _, _, l, scores = run_kernel(k, v, q, valid, key_bits, value_bits)

    probs = np.array(scores) / np.array(l)[:, None]
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert (probs >= 0).all()


def test_pruned_tokens_are_excluded(kv, rng):
    k, v, q = kv
    valid = (rng.random((N_KV_HEADS, N_TOKENS)) > 0.4)
    out, _, l, scores = run_kernel(k, v, q, valid, 8, 4)

    tiers = np.where(valid, Tier.HIGH, Tier.PRUNED).astype(np.int8)
    got = np.array(out) / np.array(l)[:, None]
    want = reference(k, v, q, tiers, 8, 4)
    assert relative_error(want, got) < 1e-5

    # Pruned columns must carry no weight at all.
    probs = np.array(scores)
    for kv_head in range(N_KV_HEADS):
        for qh in range(kv_head * GROUP, (kv_head + 1) * GROUP):
            assert probs[qh][~valid[kv_head]].sum() == 0.0


def test_fully_pruned_head_yields_an_empty_partial(kv):
    k, v, q = kv
    valid = np.zeros((N_KV_HEADS, N_TOKENS))
    out, m, l, _ = run_kernel(k, v, q, valid, 8, 4)

    assert np.all(np.array(l) == 0.0)
    assert np.all(np.isneginf(np.array(m)))
    assert np.all(np.array(out) == 0.0)


def test_gqa_heads_in_a_group_see_the_same_keys(kv):
    """Query heads sharing a KV head must attend over an identical key set."""
    k, v, q = kv
    q_shared = np.repeat(q[:1], N_Q_HEADS, axis=0)  # every head asks the same question
    valid = np.ones((N_KV_HEADS, N_TOKENS))
    _, _, l, scores = run_kernel(k, v, q_shared, valid, 8, 4)

    probs = np.array(scores) / np.array(l)[:, None]
    for kv_head in range(N_KV_HEADS):
        group = probs[kv_head * GROUP : (kv_head + 1) * GROUP]
        assert np.allclose(group, group[0], atol=1e-6)
    # Different KV heads should not coincide.
    assert not np.allclose(probs[0], probs[GROUP], atol=1e-3)


# --- two-tier composition ----------------------------------------------------------------------


def test_two_tiers_compose_to_the_mixed_reference(kv, rng):
    """The real shape of the thing: some tokens K8V4, some K4V2, one attention output."""
    k, v, q = kv
    tiers = rng.choice(
        [Tier.HIGH, Tier.LOW, Tier.PRUNED], size=(N_KV_HEADS, N_TOKENS), p=[0.3, 0.5, 0.2]
    ).astype(np.int8)

    high = run_kernel(k, v, q, tiers == Tier.HIGH, 8, 4)
    low = run_kernel(k, v, q, tiers == Tier.LOW, 4, 2)
    got = combine_partials(high[0], high[1], high[2], low[0], low[1], low[2])
    mx.eval(got)

    # Reference: each token dequantized at its own tier.
    n_kv, n_tok, dim = k.shape
    k_hat = np.zeros_like(k)
    v_hat = np.zeros_like(v)
    for tier, (kb, vb) in ((Tier.HIGH, (8, 4)), (Tier.LOW, (4, 2))):
        mask = tiers == tier
        if mask.any():
            k_hat[mask] = dequantize(*quantize(k[mask], kb))
            v_hat[mask] = dequantize(*quantize(v[mask], vb))
    want = attention_over_compressed(q[:, None, :], k_hat, v_hat, tiers, GROUP, causal=False)[:, 0, :]

    assert relative_error(want, np.array(got)) < 1e-5


def test_composition_is_order_independent(kv, rng):
    k, v, q = kv
    tiers = rng.choice([Tier.HIGH, Tier.LOW], size=(N_KV_HEADS, N_TOKENS)).astype(np.int8)
    a = run_kernel(k, v, q, tiers == Tier.HIGH, 8, 4)
    b = run_kernel(k, v, q, tiers == Tier.LOW, 4, 2)

    ab = np.array(combine_partials(a[0], a[1], a[2], b[0], b[1], b[2]))
    ba = np.array(combine_partials(b[0], b[1], b[2], a[0], a[1], a[2]))
    assert np.allclose(ab, ba, atol=1e-6)


def test_composition_with_one_empty_tier_matches_the_other_alone(kv):
    """An empty partial carries m = -inf; the merge must not produce NaN."""
    k, v, q = kv
    full = run_kernel(k, v, q, np.ones((N_KV_HEADS, N_TOKENS)), 8, 4)
    empty = run_kernel(k, v, q, np.zeros((N_KV_HEADS, N_TOKENS)), 4, 2)

    merged = np.array(combine_partials(full[0], full[1], full[2], empty[0], empty[1], empty[2]))
    alone = np.array(full[0]) / np.array(full[2])[:, None]

    assert np.isfinite(merged).all()
    assert np.allclose(merged, alone, atol=1e-6)


def test_composition_survives_widely_separated_logits(kv):
    """Rescaling onto a shared max is what keeps a far-smaller tier from vanishing or overflowing."""
    k, v, q = kv
    a = run_kernel(k * 40.0, v, q, np.ones((N_KV_HEADS, N_TOKENS)), 8, 4)
    b = run_kernel(k * 0.01, v, q, np.ones((N_KV_HEADS, N_TOKENS)), 4, 2)

    merged = np.array(combine_partials(a[0], a[1], a[2], b[0], b[1], b[2]))
    assert np.isfinite(merged).all()


# --- validation --------------------------------------------------------------------------------


def test_rejects_mismatched_group_size(kv):
    k, v, q = kv
    cache = pack_cache(k, v, 8, 4)
    with pytest.raises(ValueError, match="query heads"):
        packed_attention(
            mx.array(q), *cache, mx.ones((N_KV_HEADS, N_TOKENS), dtype=mx.uint8),
            key_bits=8, value_bits=4, kv_group_size=GROUP + 1,
        )


def test_rejects_bit_width_that_does_not_divide_32(kv):
    k, v, q = kv
    cache = pack_cache(k, v, 8, 4)
    with pytest.raises(ValueError, match="divide 32"):
        packed_attention(
            mx.array(q), *cache, mx.ones((N_KV_HEADS, N_TOKENS), dtype=mx.uint8),
            key_bits=3, value_bits=4, kv_group_size=GROUP,
        )
