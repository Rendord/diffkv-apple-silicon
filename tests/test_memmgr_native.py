"""Native memory manager: layout, state, scan, operations, CPU manager, payload."""

from __future__ import annotations

from pathlib import Path

import pytest

import numpy as np

from diffkv_ref import memmgr as ref
from diffkv_ref import paged_layout as pl

mm = pytest.importorskip("diffkv_memmgr", reason="build native/memmgr first (see CLAUDE.md)")


def test_metallib_is_built():
    assert Path(mm.default_metallib()).is_file()


HEAD_DIM = 128
OUR_TIERS = [pl.TierSpec(8, 4, 1, 2), pl.TierSpec(4, 2, 2, 4), pl.TierSpec(8, 2, 2, 4)]


def native_tier(t):
    return mm.TierSpec(t.key_bits, t.value_bits, t.key_groups, t.value_groups)


def test_native_page_size_matches_port():
    assert mm.choose_page_bytes([native_tier(t) for t in OUR_TIERS], HEAD_DIM) == \
        pl.choose_page_bytes(OUR_TIERS, HEAD_DIM)


def test_native_layout_matches_port():
    for page in range(800, 8001, 32):
        for t in OUR_TIERS:
            n = pl.tokens_per_page(t, page, HEAD_DIM)
            assert mm.tokens_per_page(native_tier(t), page, HEAD_DIM) == n
            assert mm.block_bytes(native_tier(t), n, HEAD_DIM) == pl.block_bytes(t, n, HEAD_DIM)
            o = pl.segment_offsets(t, n, HEAD_DIM)
            assert mm.segment_offsets(native_tier(t), n, HEAD_DIM) == \
                (o.key, o.key_meta, o.value, o.value_meta, o.score, o.position, o.end)


def test_fresh_state_matches_reference():
    from memmgr_helpers import geometry, native_geometry, native_snapshot, assert_same

    geo = geometry()
    state = mm.State(native_geometry(geo))
    assert_same(ref.MemState.fresh(geo).snapshot(), native_snapshot(state), "fresh")


def test_inputs_reject_bad_slots():
    from memmgr_helpers import geometry, native_geometry, stage

    state = mm.State(native_geometry(geometry()))
    with pytest.raises(ValueError):
        stage(state, [99], [5])
    with pytest.raises(ValueError):
        stage(state, [0, 0], [5, 5])


@pytest.mark.parametrize("n", [1, 31, 32, 33, 1023, 1024, 1025, 65536])
def test_scan_matches_cumsum(n):
    from memmgr_helpers import geometry, native_geometry

    state = mm.State(native_geometry(geometry()))
    gpu = mm.GpuManager(state)
    rng = np.random.default_rng(n)
    values = rng.integers(0, 40, size=n).astype(np.uint32)
    offsets, total = gpu.debug_scan(values)
    want = np.concatenate([[0], np.cumsum(values, dtype=np.uint64)[:-1]])
    np.testing.assert_array_equal(np.asarray(offsets, dtype=np.uint64), want)
    assert total == int(values.sum())


def test_round_trip_completes():
    from memmgr_helpers import geometry, native_geometry

    gpu = mm.GpuManager(mm.State(native_geometry(geometry())))
    gpu.round_trip()


def _gpu_and_ref(**geo_overrides):
    from memmgr_helpers import geometry, native_geometry

    geo = geometry(**geo_overrides)
    state = mm.State(native_geometry(geo))
    return geo, state, mm.GpuManager(state), ref.MemState.fresh(geo)


def _same(state, want):
    from memmgr_helpers import assert_same, native_snapshot

    assert_same(want.snapshot(), native_snapshot(state), "gpu")
    ref.check_invariants(want)


@pytest.mark.parametrize("sync", [False, True])
def test_gpu_allocate_matches_reference(sync):
    from memmgr_helpers import stage

    _, state, gpu, want = _gpu_and_ref()
    gpu.allocate_prompt(stage(state, [2, 0], [7, 13]), sync)
    ref.allocate_prompt(want, [2, 0], [7, 13])
    gpu.wait()
    _same(state, want)


@pytest.mark.parametrize("sync", [False, True])
def test_gpu_compact_matches_reference(sync):
    from memmgr_helpers import stage

    geo, state, gpu, want = _gpu_and_ref()
    heads = ref.active_heads(geo, [1, 3])
    rng = np.random.default_rng(0)
    nh = rng.integers(0, 20, size=heads.size)
    nl = rng.integers(0, 20 - nh + 1)
    for impl in ("gpu", "ref"):
        if impl == "gpu":
            gpu.allocate_prompt(stage(state, [1, 3], [20, 20]), sync)
            gpu.compact_prompt(stage(state, [1, 3], nh, nl), sync)
        else:
            ref.allocate_prompt(want, [1, 3], [20, 20])
            ref.compact_prompt(want, [1, 3], nh, nl)
    gpu.wait()
    _same(state, want)


@pytest.mark.parametrize("sync", [False, True])
def test_gpu_append_and_free_match_reference(sync):
    from memmgr_helpers import stage

    geo, state, gpu, want = _gpu_and_ref()
    heads = ref.active_heads(geo, [0])
    nh = np.full(heads.size, 6)
    nl = np.full(heads.size, 4)
    gpu.allocate_prompt(stage(state, [0], [12]), sync)
    ref.allocate_prompt(want, [0], [12])
    gpu.compact_prompt(stage(state, [0], nh, nl), sync)
    ref.compact_prompt(want, [0], nh, nl)
    for _ in range(6):
        nh = nh + 1
        nl = nl + (np.arange(heads.size) % 2)
        gpu.append_step(stage(state, [0], nh, nl), sync)
        ref.append_step(want, [0], nh, nl)
    gpu.free_request(stage(state, [0]), sync)
    ref.free_request(want, [0])
    gpu.wait()
    _same(state, want)


def test_gpu_out_of_pages_leaves_state_unchanged():
    from memmgr_helpers import native_snapshot, stage

    _, state, gpu, want = _gpu_and_ref(n_pages=10)
    before = native_snapshot(state)
    gpu.allocate_prompt(stage(state, [0], [40]))
    assert gpu.status() == mm.OUT_OF_PAGES
    after = native_snapshot(state)
    for k in ("page_table", "tokens", "pages", "free_ring", "ring_ptr"):
        np.testing.assert_array_equal(after[k], before[k])
    with pytest.raises(RuntimeError):
        gpu.check()
    gpu.clear_status()
    assert gpu.status() == 0


def test_gpu_rejects_wrong_input_lengths():
    from memmgr_helpers import stage

    _, state, gpu, _ = _gpu_and_ref()
    with pytest.raises(ValueError):
        gpu.compact_prompt(stage(state, [0], [1, 2], [3, 4]))

@pytest.mark.parametrize("threads", [1, 3, 8])
def test_cpu_manager_matches_reference_and_gpu(threads):
    from memmgr_helpers import Trio, geometry

    geo = geometry()
    trio = Trio(geo, cpu_threads=threads)
    heads = ref.active_heads(geo, [0, 2])
    rng = np.random.default_rng(threads)
    trio.allocate_prompt([0, 2], [25, 31])
    lens = np.repeat([25, 31], geo.heads_per_slot)
    nh = rng.integers(0, lens + 1)
    nl = rng.integers(0, lens - nh + 1)
    trio.compact_prompt([0, 2], nh, nl)
    for _ in range(5):
        nh = nh + 1
        trio.append_step([0, 2], nh, nl)
    trio.free_request([2])
    trio.free_request([0])


def test_payload_lands_in_assigned_slots():
    high, low = pl.TierSpec(8, 4, 1, 2), pl.TierSpec(4, 2, 2, 4)
    page = pl.choose_page_bytes(OUR_TIERS, HEAD_DIM)
    th, tl = pl.tokens_per_page(high, page, HEAD_DIM), pl.tokens_per_page(low, page, HEAD_DIM)
    prompt = 100
    table_len = ref.table_len_for(prompt, th)
    geo = ref.Geometry(slots=2, layers=2, kv_heads=2, n_pages=2 * 2 * 2 * table_len,
                       tokens_high=th, tokens_low=tl, table_len=table_len)
    state = mm.State(mm.Geometry(geo.slots, geo.layers, geo.kv_heads, geo.n_pages, th, tl,
                                 geo.table_len, page), allocate_pool=True)
    gpu = mm.GpuManager(state)
    payload = mm.Payload(state, native_tier(high), native_tier(low), HEAD_DIM, prompt)

    from memmgr_helpers import stage

    slots = [0, 1]
    heads = ref.active_heads(geo, slots)
    rng = np.random.default_rng(7)
    nh = rng.integers(0, prompt + 1, size=heads.size)
    nl = rng.integers(0, prompt - nh + 1)
    gpu.allocate_prompt(stage(state, slots, [prompt, prompt]))
    gpu.compact_prompt(stage(state, slots, nh, nl))
    gpu.write_payload(stage(state, slots), payload)
    gpu.check()

    pool, source = state.pool(), payload.source()
    table, tokens = state.page_table(), state.tokens()
    E = geo.table_len
    tiers = []
    for tier, per_page in ((high, th), (low, tl)):
        o = pl.segment_offsets(tier, per_page, HEAD_DIM)
        sizes = tier.segment_sizes(HEAD_DIM)
        src_off = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        tiers.append(((o.key, o.key_meta, o.value, o.value_meta, o.score, o.position),
                      sizes, src_off, sum(sizes), per_page))
    src_base = (0, prompt * tiers[0][3])
    for h in heads:
        n_high, n_low = (int(x) for x in tokens[h])
        for t in range(n_high + n_low):
            tier = 0 if t < n_high else 1
            u = t if tier == 0 else t - n_high
            offs, sizes, src_off, rec, per_page = tiers[tier]
            page_id = table[h, u // per_page] if tier == 0 else table[h, E - 1 - u // per_page]
            slot = u % per_page
            for s in range(6):
                dst = offs[s] + slot * sizes[s]
                src = src_base[tier] + u * rec + int(src_off[s])
                np.testing.assert_array_equal(pool[page_id, dst:dst + sizes[s]],
                                              source[src:src + sizes[s]])
