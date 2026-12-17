"""Unified pages, the bidirectional page table, the free list, and memory accounting."""

from __future__ import annotations

import numpy as np
import pytest

from diffkv_ref import (
    BidirectionalPageTable,
    CircularFreePageList,
    PrecisionSpec,
    Tier,
    account,
    fp16_bytes_per_token,
    make_page_config,
)

HEAD_DIM = 64


# --- per-token cost ---------------------------------------------------------------------------


def test_high_tier_costs_more_per_token_than_low():
    cfg = make_page_config(HEAD_DIM)
    assert cfg.high.bytes_per_token > cfg.low.bytes_per_token


def test_both_tiers_beat_the_fp16_baseline():
    cfg = make_page_config(HEAD_DIM)
    baseline = fp16_bytes_per_token(HEAD_DIM)
    assert cfg.high.bytes_per_token < baseline
    assert cfg.low.bytes_per_token < baseline


def test_key_and_value_bytes_follow_their_bit_widths():
    spec = PrecisionSpec(key_bits=8, value_bits=4, head_dim=128)
    assert spec.key_bytes == 128
    assert spec.value_bytes == 64
    assert spec.metadata_bytes == 8  # FP16 scale + zero, for each of K and V


def test_low_pages_hold_more_tokens_than_high_pages():
    """The bidirectional table's fixed entry length depends on this."""
    cfg = make_page_config(HEAD_DIM)
    assert cfg.tokens_per_low_page > cfg.tokens_per_high_page


def test_rejects_a_page_too_small_for_one_token():
    with pytest.raises(ValueError, match="too small"):
        make_page_config(HEAD_DIM, page_bytes=16)


def test_rejects_a_config_where_low_pages_hold_fewer_tokens():
    with pytest.raises(ValueError, match="at least as many"):
        make_page_config(HEAD_DIM, high_bits=(4, 2), low_bits=(8, 4))


# --- fixed overhead bites harder at small head_dim -----------------------------------------
#
# Scores, positions, and quantization metadata cost the same per token regardless of head_dim,
# while the payload scales with it. Small models therefore compress worse. This is the main reason
# a 1B model is not expected to hit the paper's 7B+ numbers.


@pytest.mark.parametrize("head_dim,expected_max", [(64, 0.50), (128, 0.45), (256, 0.42)])
def test_high_tier_ratio_improves_with_head_dim(head_dim, expected_max):
    cfg = make_page_config(head_dim)
    ratio = cfg.high.bytes_per_token / fp16_bytes_per_token(head_dim)
    assert ratio < expected_max


def test_fixed_overhead_share_shrinks_as_head_dim_grows():
    def overhead_share(head_dim):
        spec = make_page_config(head_dim).high
        fixed = spec.metadata_bytes + 8  # + score and position bytes
        return fixed / spec.bytes_per_token

    assert overhead_share(64) > overhead_share(128) > overhead_share(256)


# --- bidirectional page table ----------------------------------------------------------------


def test_table_grows_from_both_ends():
    table = BidirectionalPageTable(entries=8)
    table.push_high(10)
    table.push_high(11)
    table.push_low(90)
    table.push_low(91)

    assert table.high_pages == [10, 11]
    assert table.low_pages == [90, 91]
    assert table.n_pages == 4


def test_table_raises_when_the_ends_meet():
    table = BidirectionalPageTable(entries=2)
    table.push_high(1)
    table.push_low(2)
    with pytest.raises(MemoryError):
        table.push_high(3)


def test_empty_table_reports_nothing():
    table = BidirectionalPageTable(entries=4)
    assert table.high_pages == []
    assert table.low_pages == []
    assert table.n_pages == 0


# --- circular free list ------------------------------------------------------------------------


def test_allocation_and_recycling_wrap_around():
    free = CircularFreePageList(n_pages=4)
    first = [free.allocate() for _ in range(4)]
    assert sorted(first) == [0, 1, 2, 3]
    assert free.in_use == 4

    for page in first:
        free.recycle(page)
    assert free.in_use == 0

    second = [free.allocate() for _ in range(4)]
    assert sorted(second) == [0, 1, 2, 3]


def test_exhaustion_raises():
    free = CircularFreePageList(n_pages=2)
    free.allocate()
    free.allocate()
    with pytest.raises(MemoryError):
        free.allocate()


def test_peak_usage_is_tracked():
    free = CircularFreePageList(n_pages=8)
    pages = [free.allocate() for _ in range(5)]
    for page in pages:
        free.recycle(page)
    free.allocate()
    assert free.peak_in_use == 5


def test_over_recycling_raises():
    free = CircularFreePageList(n_pages=2)
    with pytest.raises(ValueError):
        free.recycle(0)


# --- end-to-end accounting -----------------------------------------------------------------


def _tiers(n_heads, n_tokens, high_frac, low_frac, rng):
    tiers = np.full((n_heads, n_tokens), Tier.PRUNED, dtype=np.int8)
    for head in range(n_heads):
        order = rng.permutation(n_tokens)
        n_high = int(n_tokens * high_frac)
        n_low = int(n_tokens * low_frac)
        tiers[head, order[:n_high]] = Tier.HIGH
        tiers[head, order[n_high : n_high + n_low]] = Tier.LOW
    return tiers


def test_all_high_precision_matches_the_per_token_cost():
    """With no pruning and no partial pages, accounting should track the analytic ratio."""
    cfg = make_page_config(HEAD_DIM)
    n_tokens = cfg.tokens_per_high_page * 10  # exact multiple: no partial-page waste
    tiers = np.full((4, n_tokens), Tier.HIGH, dtype=np.int8)

    report = account(tiers, cfg, n_layers=1)
    analytic = cfg.high.bytes_per_token / fp16_bytes_per_token(HEAD_DIM)
    assert report.ratio == pytest.approx(analytic, rel=0.02)


def test_pruning_reduces_the_ratio():
    cfg = make_page_config(HEAD_DIM)
    rng = np.random.default_rng(0)
    dense = _tiers(8, 512, 1.0, 0.0, rng)
    sparse = _tiers(8, 512, 0.25, 0.5, rng)

    assert account(sparse, cfg, 1).ratio < account(dense, cfg, 1).ratio


def test_everything_pruned_costs_nothing():
    cfg = make_page_config(HEAD_DIM)
    tiers = np.full((4, 128), Tier.PRUNED, dtype=np.int8)
    assert account(tiers, cfg, 1).allocated_bytes == 0


def test_report_scales_linearly_with_layers():
    cfg = make_page_config(HEAD_DIM)
    tiers = _tiers(8, 256, 0.3, 0.5, np.random.default_rng(0))
    one = account(tiers, cfg, n_layers=1)
    sixteen = account(tiers, cfg, n_layers=16)

    assert sixteen.allocated_bytes == one.allocated_bytes * 16
    assert sixteen.ratio == pytest.approx(one.ratio)


def test_partial_pages_are_counted_as_allocated():
    """A token past a page boundary costs a whole page. Real allocators do not round down."""
    cfg = make_page_config(HEAD_DIM)
    one_over = cfg.tokens_per_high_page + 1
    tiers = np.full((1, one_over), Tier.HIGH, dtype=np.int8)

    report = account(tiers, cfg, 1)
    assert report.high_pages == 2
    assert report.allocated_bytes == 2 * cfg.page_bytes


def test_tier_counts_sum_to_the_token_total():
    cfg = make_page_config(HEAD_DIM)
    tiers = _tiers(8, 300, 0.2, 0.3, np.random.default_rng(1))
    report = account(tiers, cfg, n_layers=4)
    assert report.high_tokens + report.low_tokens + report.pruned_tokens == 8 * 300 * 4
