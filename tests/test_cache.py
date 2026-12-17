"""The DiffKV cache, checked against the NumPy reference.

The cache composes two kernels, a tier assignment, and a demotion policy. Its equivalence to the
reference is exact to float32 rounding at every tier mix -- which is what made it possible to
attribute the end-to-end quality collapse to the K4V2 tier itself rather than to a plumbing bug.
"""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from diffkv_metal.cache import DiffKVCache
from diffkv_ref import Tier, relative_error, roundtrip_grouped

N_KV_HEADS, N_TOKENS, HEAD_DIM, GROUP = 2, 96, 128, 6
N_Q_HEADS = N_KV_HEADS * GROUP
SCALE = HEAD_DIM**-0.5


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    k = (rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)) * 1.5).astype(np.float32)
    v = rng.standard_normal((N_KV_HEADS, N_TOKENS, HEAD_DIM)).astype(np.float32)
    q = (rng.standard_normal((N_Q_HEADS, HEAD_DIM)) * 1.5).astype(np.float32)
    return k, v, q


HIGH_GROUPS = (1, 2)
LOW_GROUPS = (2, 4)


def build(k, v, tiers, high_bits=(8, 4), low_bits=(4, 2),
          high_groups=HIGH_GROUPS, low_groups=LOW_GROUPS):
    cache = DiffKVCache(1.0, 0.02, window=0, high_bits=high_bits, low_bits=low_bits,
                        high_groups=high_groups, low_groups=low_groups)
    cache.n_kv_heads, cache.head_dim = k.shape[0], k.shape[2]
    cache._pending_k = [mx.array(k)[None]]
    cache._pending_v = [mx.array(v)[None]]
    cache.offset = k.shape[1]
    cache.assign_initial_tiers(np.ones(k.shape[:2]))
    cache.tiers = tiers
    cache.compress()
    return cache


def reference(k, v, q, tiers, high_bits, low_bits,
              high_groups=HIGH_GROUPS, low_groups=LOW_GROUPS):
    k_hat, v_hat = np.zeros_like(k), np.zeros_like(v)
    for tier, (kb, vb), (kg, vg) in (
        (Tier.HIGH, high_bits, high_groups),
        (Tier.LOW, low_bits, low_groups),
    ):
        mask = tiers == tier
        if mask.any():
            k_hat[mask] = roundtrip_grouped(k[mask], kb, kg)
            v_hat[mask] = roundtrip_grouped(v[mask], vb, vg)

    out = np.zeros((N_Q_HEADS, HEAD_DIM), np.float32)
    for h in range(N_Q_HEADS):
        kv = h // GROUP
        logits = (q[h] @ k_hat[kv].T) * SCALE
        logits[tiers[kv] == Tier.PRUNED] = -np.inf
        p = np.exp(logits - logits.max())
        p /= p.sum()
        out[h] = p @ v_hat[kv]
    return out


def attend(cache, q):
    return np.array(cache.attend(mx.array(q)[None, :, None, :], SCALE))[0, :, 0, :]


# --- equivalence -------------------------------------------------------------------------------


@pytest.mark.parametrize("high_bits", [(8, 8), (8, 4), (4, 4), (4, 2)])
@pytest.mark.parametrize("high_groups", [(1, 1), (1, 2), (2, 4), (4, 4)])
def test_uniform_tier_matches_reference(data, high_bits, high_groups):
    k, v, q = data
    tiers = np.full(k.shape[:2], Tier.HIGH, dtype=np.int8)
    cache = build(k, v, tiers, high_bits=high_bits, high_groups=high_groups)
    ref = reference(k, v, q, tiers, high_bits, (4, 2), high_groups=high_groups)
    assert relative_error(ref, attend(cache, q)) < 1e-5


@pytest.mark.parametrize("frac_low", [0.0, 0.02, 0.5, 1.0])
def test_mixed_tiers_match_reference(data, frac_low):
    k, v, q = data
    rng = np.random.default_rng(1)
    tiers = np.full(k.shape[:2], Tier.HIGH, dtype=np.int8)
    for h in range(N_KV_HEADS):
        tiers[h, rng.permutation(N_TOKENS)[: int(N_TOKENS * frac_low)]] = Tier.LOW

    cache = build(k, v, tiers)
    assert relative_error(reference(k, v, q, tiers, (8, 4), (4, 2)), attend(cache, q)) < 1e-5


def test_pruned_tokens_match_reference(data):
    k, v, q = data
    rng = np.random.default_rng(2)
    tiers = rng.choice([Tier.HIGH, Tier.LOW, Tier.PRUNED], size=k.shape[:2],
                       p=[0.4, 0.4, 0.2]).astype(np.int8)
    cache = build(k, v, tiers)
    assert relative_error(reference(k, v, q, tiers, (8, 4), (4, 2)), attend(cache, q)) < 1e-5


# --- tiering policy ----------------------------------------------------------------------------


def test_recent_window_is_forced_high(data):
    k, v, _ = data
    cache = DiffKVCache(1e9, 1e9, window=16)
    cache.n_kv_heads, cache.head_dim = N_KV_HEADS, HEAD_DIM
    cache.assign_initial_tiers(np.zeros((N_KV_HEADS, N_TOKENS)))
    assert np.all(cache.tiers[:, -16:] == Tier.HIGH)
    assert np.all(cache.tiers[:, :-16] == Tier.PRUNED)


def test_low_tier_disabled_promotes_survivors_to_high():
    """With the low tier off, alpha_low is the retention threshold -- the paper's Qwen2.5-7B mode."""
    cache = DiffKVCache(1.0, 0.02, window=0, enable_low_tier=False)
    cache.n_kv_heads, cache.head_dim = N_KV_HEADS, HEAD_DIM
    n = 200
    scores = np.tile(np.linspace(0, 1, n), (N_KV_HEADS, 1))
    cache.assign_initial_tiers(scores)
    assert not (cache.tiers == Tier.LOW).any()
    assert (cache.tiers == Tier.HIGH).any()
    assert (cache.tiers == Tier.PRUNED).any()


def test_demotion_steps_one_level_with_low_tier_on():
    cache = DiffKVCache(1.0, 0.02, window=0, enable_low_tier=True)
    cache.n_kv_heads = 1
    cache.tiers = np.array([[Tier.HIGH] * 4], dtype=np.int8)
    cache.score_sum = np.array([[1e-9, 5.0, 5.0, 5.0]])
    cache.score_count = np.ones((1, 4))

    cache._demote_one(exclude_from=4)
    assert cache.tiers[0, 0] == Tier.LOW, "must not skip straight to PRUNED"
    cache._demote_one(exclude_from=4)
    assert cache.tiers[0, 0] == Tier.PRUNED


def test_demotion_prunes_directly_when_low_tier_is_off():
    cache = DiffKVCache(1.0, 0.02, window=0, enable_low_tier=False)
    cache.n_kv_heads = 1
    cache.tiers = np.array([[Tier.HIGH] * 4], dtype=np.int8)
    cache.score_sum = np.array([[1e-9, 5.0, 5.0, 5.0]])
    cache.score_count = np.ones((1, 4))

    cache._demote_one(exclude_from=4)
    assert cache.tiers[0, 0] == Tier.PRUNED, "no intermediate tier to fall into"


def test_tier_counts_sum_to_all_slots(data):
    k, v, _ = data
    rng = np.random.default_rng(3)
    tiers = rng.choice([Tier.HIGH, Tier.LOW, Tier.PRUNED], size=k.shape[:2]).astype(np.int8)
    cache = build(k, v, tiers)
    assert sum(cache.tier_counts().values()) == N_KV_HEADS * N_TOKENS


def test_append_grows_the_cache_and_defaults_to_high(data):
    k, v, _ = data
    cache = build(k, v, np.full(k.shape[:2], Tier.HIGH, dtype=np.int8))
    before = cache.tiers.shape[1]

    key = mx.array(np.random.default_rng(4).standard_normal((1, N_KV_HEADS, 1, HEAD_DIM)).astype(np.float32))
    val = mx.array(np.random.default_rng(5).standard_normal((1, N_KV_HEADS, 1, HEAD_DIM)).astype(np.float32))
    cache.append(key, val)

    assert cache.tiers.shape[1] == before + 1
    assert np.all(cache.tiers[:, -1] == Tier.HIGH)
    assert cache.high.k_codes.shape[1] == before + 1
