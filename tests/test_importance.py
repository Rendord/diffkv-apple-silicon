"""Token importance scoring, tier assignment, and the generation-phase demotion path."""

from __future__ import annotations

import numpy as np
import pytest

from diffkv_ref import (
    RECENT_WINDOW,
    Tier,
    assign_tiers,
    attention_probs,
    demote,
    tier_counts,
    token_scores,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def causal_probs(n_q_heads, n_tokens, head_dim, group, rng, scale=1.5):
    q = (rng.standard_normal((n_q_heads, n_tokens, head_dim)) * scale).astype(np.float32)
    k = (rng.standard_normal((n_q_heads // group, n_tokens, head_dim)) * scale).astype(np.float32)
    return attention_probs(q, k, group)


# --- scoring -------------------------------------------------------------------------------


def test_scores_collapse_query_heads_onto_kv_heads(rng):
    attn = causal_probs(16, 48, 32, 4, rng)
    scores = token_scores(attn, kv_group_size=4)
    assert scores.shape == (4, 48)


def test_gqa_combines_by_maximum_not_mean():
    """One query head caring strongly is enough to retain a token."""
    n = 4
    attn = np.zeros((2, n, n), dtype=np.float32)
    # Head 0 ignores token 0; head 1 attends to it heavily.
    for j in range(n):
        attn[0, j, j] = 1.0
        attn[1, j, 0] = 1.0

    scores = token_scores(attn, kv_group_size=2)
    per_head = np.array([attn[h].sum(axis=0) / (n - np.arange(n)) for h in range(2)])
    assert scores[0, 0] == pytest.approx(per_head[:, 0].max())
    assert scores[0, 0] > per_head[:, 0].mean()


def test_uniform_attention_gives_scores_near_the_reference(rng):
    """With uniform causal attention, token i's score should sit near the 1/i reference."""
    n = 64
    attn = np.tril(np.ones((1, n, n), dtype=np.float32))
    attn /= attn.sum(axis=-1, keepdims=True)
    scores = token_scores(attn, kv_group_size=1)[0]

    position = np.arange(1, n + 1)
    # Within an order of magnitude of 1/i across the middle of the sequence.
    mid = slice(4, n - 4)
    assert np.all(scores[mid] < 10.0 / position[mid])
    assert np.all(scores[mid] > 0.1 / position[mid])


def test_rejects_group_size_that_does_not_divide(rng):
    attn = causal_probs(16, 16, 32, 4, rng)
    with pytest.raises(ValueError):
        token_scores(attn, kv_group_size=3)


def test_rejects_non_square_attention():
    with pytest.raises(ValueError):
        token_scores(np.zeros((2, 4, 5), dtype=np.float32), kv_group_size=1)


# --- tier assignment -----------------------------------------------------------------------


def test_recent_window_is_always_high_precision(rng):
    scores = np.zeros((2, 200), dtype=np.float32)  # nothing earns retention on merit
    tiers = assign_tiers(scores, alpha_high=1.0, alpha_low=0.02)
    assert np.all(tiers[:, -RECENT_WINDOW:] == Tier.HIGH)
    assert np.all(tiers[:, :-RECENT_WINDOW] == Tier.PRUNED)


def test_thresholds_split_into_three_tiers():
    n = 300
    position = np.arange(1, n + 1)
    scores = np.stack([
        np.full(n, 5.0) / position,    # well above alpha_high
        np.full(n, 0.05) / position,   # between the two
        np.full(n, 0.001) / position,  # below alpha_low
    ]).astype(np.float32)

    tiers = assign_tiers(scores, alpha_high=1.0, alpha_low=0.02, recent_window=0)
    assert np.all(tiers[0] == Tier.HIGH)
    assert np.all(tiers[1] == Tier.LOW)
    assert np.all(tiers[2] == Tier.PRUNED)


def test_equal_alphas_disable_the_low_tier():
    """The paper does exactly this for Qwen2.5-7B."""
    n = 200
    scores = (np.random.default_rng(0).random((3, n)) / np.arange(1, n + 1)).astype(np.float32)
    tiers = assign_tiers(scores, alpha_high=0.5, alpha_low=0.5, recent_window=0)
    assert not (tiers == Tier.LOW).any()


def test_rejects_inverted_alphas():
    with pytest.raises(ValueError):
        assign_tiers(np.zeros((1, 8), dtype=np.float32), alpha_high=0.1, alpha_low=1.0)


def test_threshold_loosens_with_position():
    """The mechanical basis of length adaptivity: the same score survives later, not earlier.

    The *empirical* claim -- that longer sequences retain proportionally less -- does not show up on
    synthetic iid attention, which has no positional decay for the 1/i threshold to track. It needs
    a real model's attention to demonstrate; see the spec's open items.
    """
    n = 512
    constant = 0.0123  # deliberately off any exact threshold boundary
    alpha_high, alpha_low = 1.0, 0.02
    scores = np.full((1, n), constant, dtype=np.float32)
    tiers = assign_tiers(scores, alpha_high, alpha_low, recent_window=0)

    # A constant score crosses threshold alpha / i at the first position i >= alpha / score.
    low_at = int(np.ceil(alpha_low / constant))    # 2
    high_at = int(np.ceil(alpha_high / constant))  # 82

    assert tiers[0, 0] == Tier.PRUNED, "position 1 is below even the low threshold"
    assert tiers[0, low_at - 1] == Tier.LOW
    assert tiers[0, high_at - 2] == Tier.LOW, "still low just before the high boundary"
    assert tiers[0, high_at - 1] == Tier.HIGH
    assert tiers[0, -1] == Tier.HIGH

    # Exactly two transitions, both at the predicted positions.
    switches = np.flatnonzero(np.diff(tiers[0].astype(int))) + 2
    assert list(switches) == [low_at, high_at]


# --- demotion ------------------------------------------------------------------------------


def test_demotion_steps_down_one_level_at_a_time():
    scores = np.array([[1e-9, 1.0, 1.0, 1.0]], dtype=np.float32)
    tiers = np.array([[Tier.HIGH, Tier.HIGH, Tier.HIGH, Tier.HIGH]], dtype=np.int8)

    demote(tiers, scores, head=0, alpha_high=1.0, alpha_low=0.02)
    assert tiers[0, 0] == Tier.LOW, "should demote HIGH -> LOW, not straight to PRUNED"

    demote(tiers, scores, head=0, alpha_high=1.0, alpha_low=0.02)
    assert tiers[0, 0] == Tier.PRUNED


def test_demotion_spares_tokens_above_threshold():
    scores = np.array([[10.0, 10.0, 10.0, 10.0]], dtype=np.float32)
    tiers = np.full((1, 4), Tier.HIGH, dtype=np.int8)
    demote(tiers, scores, head=0, alpha_high=1.0, alpha_low=0.02)
    assert np.all(tiers == Tier.HIGH)


def test_demotion_targets_the_weakest_token():
    scores = np.array([[5.0, 5.0, 1e-9, 5.0]], dtype=np.float32)
    tiers = np.full((1, 4), Tier.HIGH, dtype=np.int8)
    demote(tiers, scores, head=0, alpha_high=1.0, alpha_low=0.02)
    assert tiers[0, 2] == Tier.LOW
    assert list(tiers[0, [0, 1, 3]]) == [Tier.HIGH] * 3


def test_demotion_is_a_noop_on_an_empty_tier():
    tiers = np.full((1, 4), Tier.PRUNED, dtype=np.int8)
    demote(tiers, np.zeros((1, 4), dtype=np.float32), 0, 1.0, 0.02)
    assert np.all(tiers == Tier.PRUNED)
