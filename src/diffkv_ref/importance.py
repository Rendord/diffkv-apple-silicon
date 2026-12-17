"""Token importance scoring and the high / low / pruned assignment.

A token's significance is the mean attention it receives from later queries. Under GQA the query
heads sharing a KV head are combined by maximum, not mean -- one head caring strongly is enough to
retain a token. Scores are compared against the uniform-attention reference ``1/i`` scaled by two
calibrated constants.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np

# Recent tokens are always kept at high precision, so nothing is compressed before its scores have
# had a chance to accumulate.
RECENT_WINDOW = 64


class Tier(IntEnum):
    PRUNED = 0
    LOW = 1
    HIGH = 2


def token_scores(attn: np.ndarray, kv_group_size: int) -> np.ndarray:
    """Per-KV-head importance of every token, from a causal attention matrix.

    ``attn`` is ``[n_query_heads, n_tokens, n_tokens]``, row = query, column = key, rows summing to
    one below the causal diagonal. Returns ``[n_kv_heads, n_tokens]``.

    Token ``i`` receives scores from queries ``j >= i``; its significance is the mean of those
    ``n - i`` values.
    """
    n_q_heads, n, n2 = attn.shape
    if n != n2:
        raise ValueError(f"attention must be square, got {attn.shape}")
    if n_q_heads % kv_group_size:
        raise ValueError(f"{n_q_heads} query heads not divisible by group size {kv_group_size}")

    # Sum down each column, then divide by the number of queries that could attend to it. The
    # causal mask means entries above the diagonal are zero and contribute nothing.
    received = attn.sum(axis=1)
    counts = n - np.arange(n)
    per_query_head = received / counts

    # GQA: collapse each group of query heads onto its KV head by maximum.
    n_kv_heads = n_q_heads // kv_group_size
    grouped = per_query_head.reshape(n_kv_heads, kv_group_size, n)
    return grouped.max(axis=1)


def assign_tiers(
    scores: np.ndarray,
    alpha_high: float,
    alpha_low: float,
    recent_window: int = RECENT_WINDOW,
) -> np.ndarray:
    """Map importance scores to tiers, returning a ``Tier``-valued array shaped like ``scores``.

    Thresholds are ``alpha / i`` against 1-indexed position, which makes the policy
    sequence-length adaptive on its own: short sequences retain proportionally more.

    Setting ``alpha_low`` equal to ``alpha_high`` disables the low tier, which is what the paper
    does for Qwen2.5-7B.
    """
    if alpha_low > alpha_high:
        raise ValueError(f"alpha_low {alpha_low} must not exceed alpha_high {alpha_high}")

    n = scores.shape[-1]
    position = np.arange(1, n + 1, dtype=np.float64)

    tiers = np.full(scores.shape, Tier.PRUNED, dtype=np.int8)
    tiers[scores >= alpha_low / position] = Tier.LOW
    tiers[scores >= alpha_high / position] = Tier.HIGH

    if recent_window > 0:
        tiers[..., max(0, n - recent_window) :] = Tier.HIGH

    return tiers


def demote(
    tiers: np.ndarray,
    scores: np.ndarray,
    head: int,
    alpha_high: float,
    alpha_low: float,
) -> None:
    """One generation-phase demotion step for a single KV head, in place.

    Algorithm 1: after a token ages out of the recent window and is placed, the lowest-scoring token
    already in that same tier is re-examined and may step down one level. Eviction is a gradual path
    ``HIGH -> LOW -> PRUNED``, never a single cliff.
    """
    n = tiers.shape[-1]
    position = np.arange(1, n + 1, dtype=np.float64)

    # Membership is snapshotted before any mutation: a token demoted HIGH -> LOW here must not be
    # re-examined as the LOW victim in the same step. Demotion is one level per step.
    candidates = [
        (tier, threshold, np.flatnonzero(tiers[head] == tier))
        for tier, threshold in ((Tier.HIGH, alpha_high), (Tier.LOW, alpha_low))
    ]

    for tier, threshold, members in candidates:
        if members.size == 0:
            continue
        victim = members[np.argmin(scores[head, members])]
        if scores[head, victim] < threshold / position[victim]:
            tiers[head, victim] = Tier(tier - 1)


def tier_counts(tiers: np.ndarray) -> dict[str, int]:
    """Total tokens per tier across all heads -- the raw input to the compression ratio."""
    return {
        "high": int((tiers == Tier.HIGH).sum()),
        "low": int((tiers == Tier.LOW).sum()),
        "pruned": int((tiers == Tier.PRUNED).sum()),
    }
