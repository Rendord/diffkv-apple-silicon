"""Unified-page layout, ported from the reference implementation."""

from __future__ import annotations

import pytest

from diffkv_ref.paged_layout import (
    ALIGN,
    ALIGN_KV,
    TierSpec,
    block_bytes,
    choose_page_bytes,
    segment_offsets,
    tokens_per_page,
)

HEAD_DIM = 128
REFERENCE_TIERS = [TierSpec(8, 4, 1, 2), TierSpec(8, 4, 1, 1), TierSpec(4, 2, 2, 4), TierSpec(4, 2, 1, 1)]
OUR_TIERS = [TierSpec(8, 4, 1, 2), TierSpec(4, 2, 2, 4), TierSpec(8, 2, 2, 4)]


def test_reference_tier_set_page_size():
    page = choose_page_bytes(REFERENCE_TIERS, HEAD_DIM)
    assert page == 6784
    assert [tokens_per_page(t, page, HEAD_DIM) for t in REFERENCE_TIERS] == [32, 32, 52, 60]


def test_our_tier_set_page_size():
    page = choose_page_bytes(OUR_TIERS, HEAD_DIM)
    assert page == 6656
    assert [tokens_per_page(t, page, HEAD_DIM) for t in OUR_TIERS] == [31, 51, 34]


@pytest.mark.parametrize("tier", OUR_TIERS)
def test_tokens_per_page_is_the_largest_that_fits(tier):
    page = choose_page_bytes(OUR_TIERS, HEAD_DIM)
    n = tokens_per_page(tier, page, HEAD_DIM)
    assert block_bytes(tier, n, HEAD_DIM) <= page
    assert block_bytes(tier, n + 1, HEAD_DIM) > page


@pytest.mark.parametrize("tier", OUR_TIERS)
def test_segments_are_aligned_and_fit(tier):
    page = choose_page_bytes(OUR_TIERS, HEAD_DIM)
    n = tokens_per_page(tier, page, HEAD_DIM)
    off = segment_offsets(tier, n, HEAD_DIM)
    assert off.key == 0
    assert off.key_meta % ALIGN == 0
    assert off.value % ALIGN_KV == 0
    assert off.value_meta % ALIGN == 0
    assert off.score % ALIGN == 0
    assert off.key < off.key_meta < off.value < off.value_meta < off.score < off.position < off.end
    assert off.end <= page


@pytest.mark.parametrize("tier, n, want", [
    (TierSpec(8, 4, 1, 2), 31, (0, 3968, 4096, 6144, 6400, 6524, 6648)),
    (TierSpec(4, 2, 2, 4), 51, (0, 3264, 3712, 5376, 6208, 6412, 6616)),
    (TierSpec(8, 2, 2, 4), 34, (0, 4352, 4736, 5824, 6368, 6504, 6640)),
])
def test_segment_offsets_golden(tier, n, want):
    assert tokens_per_page(tier, 6656, HEAD_DIM) == n
    off = segment_offsets(tier, n, HEAD_DIM)
    assert (off.key, off.key_meta, off.value, off.value_meta, off.score, off.position, off.end) == want
    assert off.end <= block_bytes(tier, n, HEAD_DIM)


def test_segment_offsets_reject_bad_tier():
    with pytest.raises(ValueError):
        segment_offsets(TierSpec(3, 2, 1, 1), 4, HEAD_DIM)


def test_segment_sizes_are_in_page_order():
    assert TierSpec(8, 4, 1, 2).segment_sizes(HEAD_DIM) == (128, 4, 64, 8, 4, 4)


def test_rejects_bit_width_that_does_not_divide_16():
    with pytest.raises(ValueError):
        block_bytes(TierSpec(3, 2, 1, 1), 4, HEAD_DIM)
