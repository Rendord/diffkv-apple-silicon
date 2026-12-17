"""Shared helpers for memory-manager tests: geometry, input staging, three-way comparison."""

from __future__ import annotations

import numpy as np
import pytest

from diffkv_ref import memmgr as ref

mm = pytest.importorskip("diffkv_memmgr", reason="build native/memmgr first (see CLAUDE.md)")

SMALL = dict(slots=4, layers=2, kv_heads=2, tokens_high=3, tokens_low=5)
MAX_PROMPT = 40
MAX_STEPS = 10


def geometry(n_pages: int | None = None, max_prompt: int = MAX_PROMPT, max_steps: int = MAX_STEPS,
             **overrides) -> ref.Geometry:
    p = {**SMALL, **overrides}
    table_len = ref.table_len_for(max_prompt + max_steps, p["tokens_high"])
    heads = p["slots"] * p["layers"] * p["kv_heads"]
    return ref.Geometry(
        slots=p["slots"], layers=p["layers"], kv_heads=p["kv_heads"],
        n_pages=n_pages if n_pages is not None else heads * table_len,
        tokens_high=p["tokens_high"], tokens_low=p["tokens_low"], table_len=table_len,
    )


def native_geometry(geo: ref.Geometry, page_bytes: int = 0):
    return mm.Geometry(geo.slots, geo.layers, geo.kv_heads, geo.n_pages,
                       geo.tokens_high, geo.tokens_low, geo.table_len, page_bytes)


def _i32(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.int32).reshape(-1))


def stage(state, slots, a=(), b=()):
    return mm.Inputs(state, _i32(slots), _i32(a), _i32(b))


def native_snapshot(state) -> dict[str, np.ndarray]:
    return {
        "page_table": state.page_table().copy(),
        "tokens": state.tokens().copy(),
        "pages": state.pages().copy(),
        "free_ring": state.free_ring().copy(),
        "ring_ptr": state.ring_ptr().copy(),
        "status": np.array([state.status()], dtype=np.uint32),
    }


def assert_same(want: dict, got: dict, label: str) -> None:
    for key in want:
        np.testing.assert_array_equal(got[key], want[key], err_msg=f"{label}: {key}")

class Trio:
    """Runs every operation on the NumPy reference, the GPU manager and the CPU manager."""

    def __init__(self, geo: ref.Geometry, cpu_threads: int = 4, sync_pointers: bool = False):
        self.ref = ref.MemState.fresh(geo)
        native = native_geometry(geo)
        self.gpu_state = mm.State(native)
        self.gpu = mm.GpuManager(self.gpu_state)
        self.cpu_state = mm.State(native)
        self.cpu = mm.CpuManager(self.cpu_state, cpu_threads)
        self.sync = sync_pointers

    def seed_ring_ptr(self, start: int, end: int) -> None:
        self.ref.ring_ptr[:] = [start, end]
        self.gpu_state.ring_ptr()[:] = [start, end]
        self.cpu_state.ring_ptr()[:] = [start, end]

    def allocate_prompt(self, slots, lens) -> None:
        ref.allocate_prompt(self.ref, slots, lens)
        self.gpu.allocate_prompt(stage(self.gpu_state, slots, lens), self.sync)
        self.cpu.allocate_prompt(stage(self.cpu_state, slots, lens))
        self.check()

    def compact_prompt(self, slots, nh, nl) -> None:
        ref.compact_prompt(self.ref, slots, nh, nl)
        self.gpu.compact_prompt(stage(self.gpu_state, slots, nh, nl), self.sync)
        self.cpu.compact_prompt(stage(self.cpu_state, slots, nh, nl))
        self.check()

    def append_step(self, slots, nh, nl) -> None:
        ref.append_step(self.ref, slots, nh, nl)
        self.gpu.append_step(stage(self.gpu_state, slots, nh, nl), self.sync)
        self.cpu.append_step(stage(self.cpu_state, slots, nh, nl))
        self.check()

    def free_request(self, slots) -> None:
        ref.free_request(self.ref, slots)
        self.gpu.free_request(stage(self.gpu_state, slots), self.sync)
        self.cpu.free_request(stage(self.cpu_state, slots))
        self.check()

    def clear_status(self) -> None:
        self.ref.status = 0
        self.gpu.clear_status()
        self.cpu.clear_status()

    def check(self) -> None:
        self.gpu.wait()
        want = self.ref.snapshot()
        assert_same(want, native_snapshot(self.gpu_state), "gpu")
        assert_same(want, native_snapshot(self.cpu_state), "cpu")
        ref.check_invariants(self.ref)


ELIGIBLE = {
    "allocate": ("empty",),
    "compact": ("allocated",),
    "append": ("compacted",),
    "free": ("allocated", "compacted"),
}
AFTER = {"allocate": "allocated", "compact": "compacted", "append": "compacted", "free": "empty"}


def random_op(state: ref.MemState, phase: dict, rng: np.random.Generator, max_prompt: int = MAX_PROMPT):
    """Pick a random operation valid for the slots' phases; return (op, slots, args) or None."""
    geo = state.geo
    op = str(rng.choice(list(ELIGIBLE)))
    cand = [s for s, p in phase.items() if p in ELIGIBLE[op]]
    if not cand:
        return None
    k = int(rng.integers(1, len(cand) + 1))
    slots = sorted(int(s) for s in rng.choice(cand, size=k, replace=False))
    heads = ref.active_heads(geo, slots)
    if op == "allocate":
        return op, slots, (rng.integers(1, max_prompt + 1, size=len(slots)),)
    if op == "compact":
        lens = state.tokens[heads, 0].astype(np.int64)
        nh = rng.integers(0, lens + 1)
        nl = rng.integers(0, lens - nh + 1)
        return op, slots, (nh, nl)
    if op == "append":
        nh = state.tokens[heads, 0].astype(np.int64) + 1
        nl = state.tokens[heads, 1].astype(np.int64)
        demote = (rng.random(heads.size) < 0.5) & (nh > 0)
        nh, nl = nh - demote, nl + demote
        prune = (rng.random(heads.size) < 0.25) & (nl > 0)
        return op, slots, (nh, nl - prune)
    return op, slots, ()


REF_OPS = {
    "allocate": ref.allocate_prompt,
    "compact": ref.compact_prompt,
    "append": ref.append_step,
    "free": ref.free_request,
}
TRIO_OPS = {"allocate": "allocate_prompt", "compact": "compact_prompt", "append": "append_step",
            "free": "free_request"}
