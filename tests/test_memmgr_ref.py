"""NumPy reference for the on-GPU memory manager."""

from __future__ import annotations

import numpy as np
import pytest

from diffkv_ref import memmgr as ref

TH, TL = 3, 5


def make_geo(slots=2, layers=1, kv_heads=2, n_pages=None, max_seq=30):
    table_len = ref.table_len_for(max_seq, TH)
    heads = slots * layers * kv_heads
    return ref.Geometry(
        slots=slots, layers=layers, kv_heads=kv_heads,
        n_pages=n_pages if n_pages is not None else heads * table_len,
        tokens_high=TH, tokens_low=TL, table_len=table_len,
    )


def test_plus_one_reserve_always_suffices():
    for th in range(1, 9):
        for tl in range(th, 13):
            for length in range(1, 61):
                for nh in range(length + 1):
                    for nl in range(length - nh + 1):
                        need = -(-nh // th) + -(-nl // tl)
                        assert need <= -(-length // th) + 1


def test_active_heads_follow_slot_order():
    geo = make_geo(slots=3, layers=2, kv_heads=2)
    assert ref.active_heads(geo, [2, 0]).tolist() == [8, 9, 10, 11, 0, 1, 2, 3]


def test_allocate_takes_pages_from_ring_start():
    geo = make_geo()
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [0], [7])  # ceil(7/3) + 1 = 4 pages per head
    assert s.page_table[0, :4].tolist() == [0, 1, 2, 3]
    assert s.page_table[1, :4].tolist() == [4, 5, 6, 7]
    assert s.pages[:2].tolist() == [[4, 0], [4, 0]]
    assert s.tokens[:2].tolist() == [[7, 0], [7, 0]]
    assert s.ring_ptr.tolist() == [8, geo.n_pages]
    ref.check_invariants(s)


def test_compact_keeps_high_moves_low_right_and_recycles_rest():
    geo = make_geo()
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [0], [7])
    # head 0: 2 high (1 page) + 4 low (1 page) -> release 2; head 1: 6 high (2 pages) -> release 2
    ref.compact_prompt(s, [0], [2, 6], [4, 0])
    E = geo.table_len
    assert s.page_table[0, 0] == 0 and s.page_table[0, E - 1] == 3
    assert (s.page_table[0, 1:E - 1] == -1).all()
    assert s.page_table[1, :2].tolist() == [4, 5]
    assert s.pages[:2].tolist() == [[1, 1], [2, 0]]
    n = geo.n_pages
    assert [s.free_ring[(n + k) % n] for k in range(4)] == [1, 2, 6, 7]
    assert s.ring_ptr.tolist() == [8, n + 4]
    ref.check_invariants(s)


def test_append_adds_a_page_only_when_a_tier_is_full():
    geo = make_geo()
    s = ref.MemState.fresh(geo)
    n, E = geo.n_pages, geo.table_len
    ref.allocate_prompt(s, [0], [7])  # heads take 0-3 and 4-7
    ref.compact_prompt(s, [0], [3, 6], [0, 0])  # releases 1, 2, 3 and 6, 7
    assert s.ring_ptr.tolist() == [8, n + 5]
    ref.append_step(s, [0], [3, 6], [1, 0])  # head 0 gains a low page, head 1 nothing
    assert s.pages[:2].tolist() == [[1, 1], [2, 0]]
    assert s.page_table[0, E - 1] == 8
    assert s.ring_ptr.tolist() == [9, n + 5]
    ref.append_step(s, [0], [4, 7], [1, 0])  # both high tiers overflow their last page
    assert s.pages[:2].tolist() == [[2, 1], [3, 0]]
    assert s.page_table[0, :2].tolist() == [0, 9]
    assert s.page_table[1, :3].tolist() == [4, 5, 10]
    assert s.ring_ptr.tolist() == [11, n + 5]
    ref.check_invariants(s)


def test_append_table_overflow_leaves_state_unchanged():
    geo = make_geo()
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [0], [7])
    ref.compact_prompt(s, [0], [3, 6], [0, 0])
    before = s.snapshot()
    too_many = geo.table_len * TH + 1
    ref.append_step(s, [0], [3, too_many], [0, 0])  # only head 1 overflows
    assert s.status == ref.TABLE_OVERFLOW
    _assert_unchanged(before, s)


def test_append_out_of_pages_leaves_state_unchanged():
    geo = make_geo(n_pages=16)
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [0, 1], [7, 7])  # 4 heads x 4 pages: the whole pool
    ref.compact_prompt(s, [0, 1], [6] * 4, [1] * 4)  # each head keeps 3, releases 1
    before = s.snapshot()
    ref.append_step(s, [0, 1], [9] * 4, [6, 1, 1, 1])  # 5 new pages, 4 free
    assert s.status == ref.OUT_OF_PAGES
    _assert_unchanged(before, s)


def test_compact_low_pages_already_at_their_destination():
    geo = make_geo(slots=1, kv_heads=1, max_seq=9)  # table_len 5
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [0], [12])  # 5 pages fill the row: [0, 1, 2, 3, 4]
    ref.compact_prompt(s, [0], [2], [10])  # 1 high page, 2 low: entries 3, 4 stay in place
    assert geo.table_len == 5
    assert s.page_table[0].tolist() == [0, -1, -1, 3, 4]
    ref.check_invariants(s)


def test_compact_shifts_low_pages_right_over_their_source():
    geo = make_geo(slots=1, kv_heads=1, max_seq=12)  # table_len 6
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [0], [12])  # 5 pages: [0, 1, 2, 3, 4, -1]
    # 1 high page, 3 low: entry 1 is released; entries 2-4 move right by one onto [3, 6)
    ref.compact_prompt(s, [0], [1], [11])
    assert geo.table_len == 6
    assert s.page_table[0].tolist() == [0, -1, -1, 2, 3, 4]
    assert s.free_ring[0] == 1
    ref.check_invariants(s)


def _assert_unchanged(before: dict, s: ref.MemState) -> None:
    after = s.snapshot()
    for k in ("page_table", "tokens", "pages", "free_ring", "ring_ptr"):
        np.testing.assert_array_equal(after[k], before[k], err_msg=k)


def test_out_of_pages_leaves_state_unchanged():
    geo = make_geo(n_pages=5)
    s = ref.MemState.fresh(geo)
    before = s.snapshot()
    ref.allocate_prompt(s, [0], [7])
    assert s.status == ref.OUT_OF_PAGES
    _assert_unchanged(before, s)


def test_table_overflow_and_negative_release_flags():
    geo = make_geo()
    s = ref.MemState.fresh(geo)
    before = s.snapshot()
    ref.allocate_prompt(s, [0], [geo.table_len * TH])
    assert s.status == ref.TABLE_OVERFLOW
    _assert_unchanged(before, s)
    s.status = 0
    ref.allocate_prompt(s, [0], [7])
    before = s.snapshot()
    ref.compact_prompt(s, [0], [100, 0], [0, 0])
    assert s.status == ref.NEGATIVE_RELEASE
    _assert_unchanged(before, s)


@pytest.mark.parametrize("op", ["allocate", "compact", "append", "free"])
def test_flagged_state_ignores_later_operations(op):
    geo = make_geo()
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [1], [7])
    ref.compact_prompt(s, [1], [3, 6], [4, 0])
    ref.allocate_prompt(s, [0], [7])
    s.status = ref.OUT_OF_PAGES
    before = s.snapshot()
    if op == "allocate":
        ref.allocate_prompt(s, [1], [7])
    elif op == "compact":
        ref.compact_prompt(s, [0], [3, 6], [4, 0])
    elif op == "append":
        ref.append_step(s, [1], [10, 10], [4, 0])
    else:
        ref.free_request(s, [0, 1])
    after = s.snapshot()
    for k in before:
        np.testing.assert_array_equal(after[k], before[k], err_msg=k)


def _assert_ptr_in_range(s: ref.MemState) -> None:
    n2 = 2 * s.geo.n_pages
    start, end = (int(x) for x in s.ring_ptr)
    assert 0 <= start < n2 and 0 <= end < n2, f"ring_ptr {start, end} outside [0, {n2})"


def test_ring_pointers_stay_below_twice_the_pool_through_many_cycles():
    geo = make_geo(slots=2, kv_heads=2, n_pages=37)  # 37 does not divide 2**32
    s = ref.MemState.fresh(geo)
    rng = np.random.default_rng(0)
    heads = ref.active_heads(geo, [0, 1])
    allocated = 0
    for _ in range(200):
        lens = rng.integers(1, 20, size=2)
        ref.allocate_prompt(s, [0, 1], lens)
        assert s.status == 0
        allocated += int(s.pages[heads, 0].sum())
        _assert_ptr_in_range(s)
        ref.check_invariants(s)
        length = np.repeat(lens, geo.heads_per_slot)
        nh = rng.integers(0, length + 1)
        nl = rng.integers(0, length - nh + 1)
        ref.compact_prompt(s, [0, 1], nh, nl)
        assert s.status == 0
        _assert_ptr_in_range(s)
        ref.check_invariants(s)
        ref.free_request(s, [0, 1])
        _assert_ptr_in_range(s)
        ref.check_invariants(s)
    assert allocated > 10 * 2 * geo.n_pages


def test_allocate_and_free_across_the_pointer_wrap():
    geo = make_geo(slots=1, kv_heads=1, n_pages=10)
    n = geo.n_pages
    s = ref.MemState.fresh(geo)
    s.ring_ptr[:] = [2 * n - 3, n - 3]  # full ring, start three short of the wrap
    ref.allocate_prompt(s, [0], [27])  # ceil(27/3) + 1 = 10 pages: the whole pool
    assert s.status == 0
    _assert_ptr_in_range(s)
    assert s.ring_ptr.tolist() == [n - 3, n - 3]
    assert sorted(s.page_table[0, :10].tolist()) == list(range(n))
    ref.check_invariants(s)
    ref.free_request(s, [0])
    _assert_ptr_in_range(s)
    assert s.ring_ptr.tolist() == [n - 3, 2 * n - 3]
    ref.check_invariants(s)
    ref.allocate_prompt(s, [0], [27])
    assert s.status == 0
    _assert_ptr_in_range(s)
    ref.check_invariants(s)


def test_invariant_check_catches_a_double_owned_page():
    geo = make_geo()
    s = ref.MemState.fresh(geo)
    ref.allocate_prompt(s, [0], [7])
    s.page_table[1, 0] = s.page_table[0, 0]
    with pytest.raises(AssertionError):
        ref.check_invariants(s)
