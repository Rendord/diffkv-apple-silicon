"""The decomposed logits / weighted-values kernels.

These replaced a single kernel that launched one thread per query head. Correctness is checked
directly here rather than only through the cache, so a regression points at the kernel instead of
at everything downstream of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from diffkv_metal.fast_attention import packed_logits, two_tier_attention, weighted_values
from diffkv_metal.quantize import quantize_pack
from diffkv_ref import Tier, relative_error, roundtrip_grouped

N_KV_HEADS, N_TOKENS, HEAD_DIM, GROUP = 2, 96, 128, 6
N_Q_HEADS = N_KV_HEADS * GROUP
SCALE = HEAD_DIM**-0.5


@dataclass
class Store:
    key_bits: int
    value_bits: int
    key_groups: int
    value_groups: int
    k_codes: mx.array
    k_scale: mx.array
    k_zero: mx.array
    v_codes: mx.array
    v_scale: mx.array
    v_zero: mx.array


def pack(k, v, bits, groups) -> Store:
    (kb, vb), (kg, vg) = bits, groups
    n_kv, n_tok, dim = k.shape
    kc, ks, kz = quantize_pack(mx.array(k.reshape(-1, dim)), kb, kg)
    vc, vs, vz = quantize_pack(mx.array(v.reshape(-1, dim)), vb, vg)
    return Store(kb, vb, kg, vg,
                 kc.reshape(n_kv, n_tok, -1), ks.reshape(n_kv, n_tok, kg), kz.reshape(n_kv, n_tok, kg),
                 vc.reshape(n_kv, n_tok, -1), vs.reshape(n_kv, n_tok, vg), vz.reshape(n_kv, n_tok, vg))


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    k = (rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)) * 1.5).astype(np.float32)
    v = rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)).astype(np.float32)
    q = (rng.standard_normal((N_Q_HEADS, HEAD_DIM)) * 1.5).astype(np.float32)
    return k, v, q


# --- logits ------------------------------------------------------------------------------------


@pytest.mark.parametrize("bits,groups", [(8, 1), (4, 2), (2, 4), (8, 4)])
def test_logits_match_reference(data, bits, groups):
    k, v, q = data
    store = pack(k, v, (bits, 4), (groups, 1))
    valid = mx.ones((N_KV_HEADS, N_TOKENS), dtype=mx.uint8)

    got = np.array(packed_logits(mx.array(q), store.k_codes, store.k_scale, store.k_zero, valid,
                                 key_bits=bits, key_groups=groups,
                                 kv_group_size=GROUP, scale=SCALE))

    k_hat = roundtrip_grouped(k.reshape(-1, HEAD_DIM), bits, groups).reshape(k.shape)
    want = np.stack([(q[h] @ k_hat[h // GROUP].T) * SCALE for h in range(N_Q_HEADS)])
    assert relative_error(want, got) < 1e-5


def test_invalid_tokens_become_negative_infinity(data):
    k, v, q = data
    store = pack(k, v, (8, 4), (1, 2))
    mask = np.zeros((N_KV_HEADS, N_TOKENS), dtype=np.uint8)
    mask[:, ::2] = 1

    got = np.array(packed_logits(mx.array(q), store.k_codes, store.k_scale, store.k_zero,
                                 mx.array(mask), key_bits=8, key_groups=1,
                                 kv_group_size=GROUP, scale=SCALE))
    for h in range(N_Q_HEADS):
        kv = h // GROUP
        assert np.isneginf(got[h][mask[kv] == 0]).all()
        assert np.isfinite(got[h][mask[kv] == 1]).all()


# --- weighted values ---------------------------------------------------------------------------


@pytest.mark.parametrize("bits,groups", [(8, 1), (4, 2), (2, 4)])
def test_weighted_values_match_reference(data, bits, groups):
    k, v, q = data
    store = pack(k, v, (8, bits), (1, groups))

    rng = np.random.default_rng(1)
    probs = rng.random((N_Q_HEADS, N_TOKENS)).astype(np.float32)
    probs /= probs.sum(axis=1, keepdims=True)

    got = np.array(weighted_values(mx.array(probs), store.v_codes, store.v_scale, store.v_zero,
                                   value_bits=bits, value_groups=groups,
                                   kv_group_size=GROUP, head_dim=HEAD_DIM))

    v_hat = roundtrip_grouped(v.reshape(-1, HEAD_DIM), bits, groups).reshape(v.shape)
    want = np.stack([probs[h] @ v_hat[h // GROUP] for h in range(N_Q_HEADS)])
    assert relative_error(want, got) < 1e-5


def test_zero_probability_tokens_contribute_nothing(data):
    """The kernel skips p == 0; that shortcut must not change the result."""
    k, v, q = data
    store = pack(k, v, (8, 4), (1, 2))

    rng = np.random.default_rng(2)
    probs = rng.random((N_Q_HEADS, N_TOKENS)).astype(np.float32)
    probs[:, ::3] = 0.0
    probs /= probs.sum(axis=1, keepdims=True)

    got = np.array(weighted_values(mx.array(probs), store.v_codes, store.v_scale, store.v_zero,
                                   value_bits=4, value_groups=2,
                                   kv_group_size=GROUP, head_dim=HEAD_DIM))
    v_hat = roundtrip_grouped(v.reshape(-1, HEAD_DIM), 4, 2).reshape(v.shape)
    want = np.stack([probs[h] @ v_hat[h // GROUP] for h in range(N_Q_HEADS)])
    assert relative_error(want, got) < 1e-5


# --- two-tier composition ------------------------------------------------------------------------


def reference_two_tier(k, v, q, tiers, high_bits, low_bits, high_groups, low_groups):
    k_hat, v_hat = np.zeros_like(k), np.zeros_like(v)
    for tier, (kb, vb), (kg, vg) in ((Tier.HIGH, high_bits, high_groups),
                                     (Tier.LOW, low_bits, low_groups)):
        m = tiers == tier
        if m.any():
            k_hat[m] = roundtrip_grouped(k[m], kb, kg)
            v_hat[m] = roundtrip_grouped(v[m], vb, vg)

    out = np.zeros((N_Q_HEADS, HEAD_DIM), np.float32)
    for h in range(N_Q_HEADS):
        kv = h // GROUP
        logits = (q[h] @ k_hat[kv].T) * SCALE
        logits[tiers[kv] == Tier.PRUNED] = -np.inf
        p = np.exp(logits - logits.max())
        p /= p.sum()
        out[h] = p @ v_hat[kv]
    return out


@pytest.mark.parametrize("frac_low", [0.0, 0.1, 0.5, 1.0])
def test_two_tier_matches_reference(data, frac_low):
    k, v, q = data
    rng = np.random.default_rng(3)
    tiers = np.full(k.shape[:2], Tier.HIGH, dtype=np.int8)
    for h in range(N_KV_HEADS):
        tiers[h, rng.permutation(N_TOKENS)[: int(N_TOKENS * frac_low)]] = Tier.LOW

    high = pack(k, v, (8, 4), (1, 2))
    low = pack(k, v, (4, 2), (2, 4))
    out, _, _ = two_tier_attention(
        mx.array(q), high, low,
        mx.array((tiers == Tier.HIGH).astype(np.uint8)),
        mx.array((tiers == Tier.LOW).astype(np.uint8)),
        kv_group_size=GROUP, head_dim=HEAD_DIM, scale=SCALE,
        low_occupied=bool((tiers == Tier.LOW).any()),
    )
    want = reference_two_tier(k, v, q, tiers, (8, 4), (4, 2), (1, 2), (2, 4))
    assert relative_error(want, np.array(out)) < 1e-5


def test_skipping_an_empty_low_tier_changes_nothing(data):
    """The low_occupied fast path must be an optimization, not a behaviour change."""
    k, v, q = data
    tiers = np.full(k.shape[:2], Tier.HIGH, dtype=np.int8)
    high, low = pack(k, v, (8, 4), (1, 2)), pack(k, v, (4, 2), (2, 4))
    hv = mx.array((tiers == Tier.HIGH).astype(np.uint8))
    lv = mx.array(np.zeros_like(tiers, dtype=np.uint8))

    args = dict(kv_group_size=GROUP, head_dim=HEAD_DIM, scale=SCALE)
    skipped, _, _ = two_tier_attention(mx.array(q), high, low, hv, lv, low_occupied=False, **args)
    computed, _, _ = two_tier_attention(mx.array(q), high, low, hv, lv, low_occupied=True, **args)
    assert relative_error(np.array(computed), np.array(skipped)) < 1e-6


def test_probabilities_are_a_distribution(data):
    k, v, q = data
    rng = np.random.default_rng(4)
    tiers = rng.choice([Tier.HIGH, Tier.LOW], size=k.shape[:2]).astype(np.int8)
    high, low = pack(k, v, (8, 4), (1, 2)), pack(k, v, (4, 2), (2, 4))

    _, ph, pl = two_tier_attention(
        mx.array(q), high, low,
        mx.array((tiers == Tier.HIGH).astype(np.uint8)),
        mx.array((tiers == Tier.LOW).astype(np.uint8)),
        kv_group_size=GROUP, head_dim=HEAD_DIM, scale=SCALE,
    )
    total = np.array(ph) + np.array(pl)
    assert np.allclose(total.sum(axis=1), 1.0, atol=1e-5)
    assert (total >= 0).all()


def test_fully_pruned_head_yields_zeros(data):
    k, v, q = data
    high, low = pack(k, v, (8, 4), (1, 2)), pack(k, v, (4, 2), (2, 4))
    zeros = mx.array(np.zeros((N_KV_HEADS, N_TOKENS), dtype=np.uint8))

    out, ph, pl = two_tier_attention(mx.array(q), high, low, zeros, zeros,
                                     kv_group_size=GROUP, head_dim=HEAD_DIM, scale=SCALE)
    assert np.isfinite(np.array(out)).all()
    assert np.allclose(np.array(out), 0.0)
    assert np.allclose(np.array(ph) + np.array(pl), 0.0)
