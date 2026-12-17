"""GPU, CPU and NumPy managers stay bit-identical through random operation sequences."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pytest

from diffkv_ref import memmgr as ref

mm = pytest.importorskip("diffkv_memmgr", reason="build native/memmgr first (see CLAUDE.md)")

from memmgr_helpers import (  # noqa: E402
    AFTER,
    MAX_PROMPT,
    REF_OPS,
    TRIO_OPS,
    Trio,
    assert_same,
    geometry,
    native_geometry,
    native_snapshot,
    random_op,
    stage,
)


@dataclass
class RunStats:
    clean: int = 0
    flags: int = 0
    max_active: int = 0


def run_random(trio: Trio, rng: np.random.Generator, n_ops: int, max_prompt: int = MAX_PROMPT) -> RunStats:
    """Run ``n_ops`` random valid operations, comparing all three managers after each."""
    geo = trio.ref.geo
    phase = {s: "empty" for s in range(geo.slots)}
    stats = RunStats()
    for _ in range(n_ops):
        pick = random_op(trio.ref, phase, rng, max_prompt)
        if pick is None:
            continue
        op, slots, args = pick
        stats.max_active = max(stats.max_active, len(slots) * geo.heads_per_slot)
        getattr(trio, TRIO_OPS[op])(slots, *args)
        if trio.ref.status:
            stats.flags |= trio.ref.status
            assert not trio.ref.status & ref.NEGATIVE_RELEASE, "valid compaction inputs broke the +1 reserve"
            trio.clear_status()
            continue
        stats.clean += 1
        for s in slots:
            phase[s] = AFTER[op]
    return stats


def flag_free_sequence(geo: ref.Geometry, rng: np.random.Generator, n_ops: int, max_prompt: int = MAX_PROMPT):
    """Valid operations generated on the reference alone, skipping any that would raise a flag."""
    state = ref.MemState.fresh(geo)
    phase = {s: "empty" for s in range(geo.slots)}
    ops = []
    for _ in range(n_ops):
        pick = random_op(state, phase, rng, max_prompt)
        if pick is None:
            continue
        op, slots, args = pick
        trial = copy.deepcopy(state)
        REF_OPS[op](trial, slots, *args)
        if trial.status:
            continue
        state = trial
        ops.append(pick)
        for s in slots:
            phase[s] = AFTER[op]
    return ops, state


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_random_sequences_stay_identical(seed, sync):
    trio = Trio(geometry(), cpu_threads=4, sync_pointers=sync)
    stats = run_random(trio, np.random.default_rng(seed), n_ops=120)
    assert stats.clean >= 40, f"only {stats.clean} operations ran clean; the sequence barely exercised the manager"


def test_large_random_sequence_spans_threadgroups():
    max_prompt = 150
    geo = geometry(slots=64, layers=4, kv_heads=8, max_prompt=max_prompt)
    assert geo.table_len > 32  # allocate's 2-D grid spans several threadgroups in x
    trio = Trio(geo, cpu_threads=8)
    stats = run_random(trio, np.random.default_rng(7), n_ops=60, max_prompt=max_prompt)
    assert stats.max_active > 1024, "no operation gave the scan more than one element per thread"
    assert stats.clean >= 30


def test_async_chain_without_host_waits_matches_reference():
    geo = geometry()
    ops, want = flag_free_sequence(geo, np.random.default_rng(11), n_ops=150)
    assert len(ops) >= 60
    native = native_geometry(geo)
    gpu_state, cpu_state = mm.State(native), mm.State(native)
    gpu, cpu = mm.GpuManager(gpu_state), mm.CpuManager(cpu_state, 4)
    staged = [(op, stage(gpu_state, slots, *args)) for op, slots, args in ops]
    for op, inputs in staged:
        getattr(gpu, TRIO_OPS[op])(inputs)
    gpu.wait()
    for op, slots, args in ops:
        getattr(cpu, TRIO_OPS[op])(stage(cpu_state, slots, *args))
    assert_same(want.snapshot(), native_snapshot(gpu_state), "gpu")
    assert_same(want.snapshot(), native_snapshot(cpu_state), "cpu")
    ref.check_invariants(want)


def test_tight_pool_exercises_out_of_pages():
    geo = geometry()
    trio = Trio(geometry(n_pages=geo.n_heads * 6), cpu_threads=4)
    stats = run_random(trio, np.random.default_rng(99), n_ops=120)
    assert stats.flags & ref.OUT_OF_PAGES, "the tight pool never ran out of pages"


def test_ring_pointers_wrap_many_times():
    geo = geometry()
    trio = Trio(geo, cpu_threads=2)
    rng = np.random.default_rng(5)
    all_slots = list(range(geo.slots))
    heads = ref.active_heads(geo, all_slots)
    allocated = 0
    for _ in range(30):
        trio.allocate_prompt(all_slots, [MAX_PROMPT] * geo.slots)
        allocated += int(trio.ref.pages[heads, 0].sum())
        nh = rng.integers(0, MAX_PROMPT + 1, size=heads.size)
        nl = rng.integers(0, MAX_PROMPT - nh + 1)
        trio.compact_prompt(all_slots, nh, nl)
        trio.free_request(all_slots)
        assert (trio.ref.ring_ptr < 2 * geo.n_pages).all()
    assert allocated > 3 * geo.n_pages


def test_pointer_wrap_at_twice_the_pool_agrees():
    geo = geometry(n_pages=37)
    n = geo.n_pages
    trio = Trio(geo, cpu_threads=2)
    trio.seed_ring_ptr(2 * n - 3, n - 3)  # full ring, start three short of the wrap
    trio.allocate_prompt([0], [9])  # 4 pages per head, 16 in all
    assert trio.ref.status == 0
    heads = ref.active_heads(geo, [0])
    trio.compact_prompt([0], np.full(heads.size, 4), np.full(heads.size, 3))
    trio.free_request([0])
    assert trio.ref.ring_ptr.tolist() == [13, n - 3 + 16]  # start crossed 2n; end did not
    trio.allocate_prompt([0, 1], [20, 20])  # 8 heads x 8 pages = 64 > 37
    assert trio.ref.status == ref.OUT_OF_PAGES


def test_flagged_state_ignores_later_operations_natively():
    geo = geometry(n_pages=40)
    trio = Trio(geo, cpu_threads=2)
    trio.allocate_prompt([1], [7])
    trio.allocate_prompt([0], [MAX_PROMPT])  # OUT_OF_PAGES
    assert trio.ref.status == ref.OUT_OF_PAGES
    before = trio.ref.snapshot()
    heads = ref.active_heads(geo, [1])
    trio.compact_prompt([1], np.full(heads.size, 4), np.full(heads.size, 3))
    trio.allocate_prompt([2], [3])
    trio.free_request([1])
    assert_same(before, trio.ref.snapshot(), "ref")


def test_append_overflow_on_one_head_changes_nothing():
    geo = geometry()
    trio = Trio(geo, cpu_threads=4)
    slots = [0, 1, 2]
    heads = ref.active_heads(geo, slots)
    trio.allocate_prompt(slots, [10, 10, 10])
    trio.compact_prompt(slots, np.full(heads.size, 6), np.full(heads.size, 4))
    before = trio.ref.snapshot()
    nh = np.full(heads.size, 7)
    nh[5] = geo.table_len * geo.tokens_high + 1
    trio.append_step(slots, nh, np.full(heads.size, 4))
    assert trio.ref.status == ref.TABLE_OVERFLOW
    want = {**before, "status": np.array([ref.TABLE_OVERFLOW], dtype=np.uint32)}
    assert_same(want, trio.ref.snapshot(), "ref")


def test_every_error_path_agrees_and_changes_nothing():
    geo = geometry(n_pages=10)
    trio = Trio(geo, cpu_threads=2)
    trio.allocate_prompt([0], [MAX_PROMPT])  # OUT_OF_PAGES
    assert trio.ref.status == ref.OUT_OF_PAGES
    trio.clear_status()
    trio.allocate_prompt([0], [geo.table_len * geo.tokens_high])  # TABLE_OVERFLOW
    assert trio.ref.status == ref.TABLE_OVERFLOW
    trio.clear_status()
    trio.allocate_prompt([0], [3])
    heads = ref.active_heads(geo, [0])
    trio.compact_prompt([0], np.full(heads.size, 50), np.zeros(heads.size))  # NEGATIVE_RELEASE
    assert trio.ref.status == ref.NEGATIVE_RELEASE
