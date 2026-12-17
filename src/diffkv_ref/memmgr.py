"""Array-form reference for the on-GPU memory manager.

Mirrors the GPU state layout and operation semantics, so GPU, CPU and NumPy states can be compared
bit for bit after every operation. Design: docs/specs/2026-10-09-gpu-memory-manager-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OUT_OF_PAGES = 1
TABLE_OVERFLOW = 2
NEGATIVE_RELEASE = 4

def cdiv(a, b):
    return -(-np.asarray(a, dtype=np.int64) // b)


def table_len_for(max_seq: int, tokens_high: int) -> int:
    return int(cdiv(max_seq, tokens_high)) + 2


@dataclass(frozen=True)
class Geometry:
    slots: int
    layers: int
    kv_heads: int
    n_pages: int
    tokens_high: int
    tokens_low: int
    table_len: int

    @property
    def heads_per_slot(self) -> int:
        return self.layers * self.kv_heads

    @property
    def n_heads(self) -> int:
        return self.slots * self.heads_per_slot


@dataclass
class MemState:
    geo: Geometry
    page_table: np.ndarray
    tokens: np.ndarray
    pages: np.ndarray
    free_ring: np.ndarray
    ring_ptr: np.ndarray
    status: int = 0

    @classmethod
    def fresh(cls, geo: Geometry) -> MemState:
        return cls(
            geo=geo,
            page_table=np.full((geo.n_heads, geo.table_len), -1, dtype=np.int32),
            tokens=np.zeros((geo.n_heads, 2), dtype=np.int32),
            pages=np.zeros((geo.n_heads, 2), dtype=np.int32),
            free_ring=np.arange(geo.n_pages, dtype=np.int32),
            ring_ptr=np.array([0, geo.n_pages], dtype=np.uint32),
        )

    def snapshot(self) -> dict[str, np.ndarray]:
        return {
            "page_table": self.page_table.copy(),
            "tokens": self.tokens.copy(),
            "pages": self.pages.copy(),
            "free_ring": self.free_ring.copy(),
            "ring_ptr": self.ring_ptr.copy(),
            "status": np.array([self.status], dtype=np.uint32),
        }


def active_heads(geo: Geometry, slots) -> np.ndarray:
    hps = geo.heads_per_slot
    s = np.asarray(slots, dtype=np.int64)
    return (s[:, None] * hps + np.arange(hps)[None, :]).reshape(-1)


def _scan(demand: np.ndarray) -> tuple[np.ndarray, int]:
    d = np.asarray(demand, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(d)[:-1]]).astype(np.int64)
    return offsets, int(d.sum())


def _slot(geo: Geometry, base: int, k: int) -> int:
    return (int(base) + int(k)) % geo.n_pages


def _pointers(state: MemState) -> tuple[int, int]:
    return int(state.ring_ptr[0]), int(state.ring_ptr[1])


def _advance(geo: Geometry, ptr: int, total: int) -> int:
    """Ring counters run modulo 2·n_pages, so a full ring and an empty one stay distinct."""
    return (ptr + total) % (2 * geo.n_pages)


def free_pages(state: MemState) -> int:
    start, end = _pointers(state)
    return (end - start) % (2 * state.geo.n_pages)


def allocate_prompt(state: MemState, slots, lens) -> None:
    """Give every head of each slot ``ceil(len / TH) + 1`` pages, all high precision."""
    if state.status:
        return
    geo = state.geo
    heads = active_heads(geo, slots)
    length = np.repeat(np.asarray(lens, dtype=np.int64), geo.heads_per_slot)
    demand = cdiv(length, geo.tokens_high) + 1
    if (demand > geo.table_len).any():
        state.status |= TABLE_OVERFLOW
        return
    offsets, total = _scan(demand)
    start, _ = _pointers(state)
    if total > free_pages(state):
        state.status |= OUT_OF_PAGES
        return
    for i, h in enumerate(heads):
        base = start + int(offsets[i])
        for j in range(int(demand[i])):
            state.page_table[h, j] = state.free_ring[_slot(geo, base, j)]
    state.tokens[heads, 0] = length
    state.tokens[heads, 1] = 0
    state.pages[heads, 0] = demand
    state.pages[heads, 1] = 0
    state.ring_ptr[0] = _advance(geo, start, total)


def compact_prompt(state: MemState, slots, n_high, n_low) -> None:
    """Keep the pages each head needs after tiering; recycle the surplus to the ring's end."""
    if state.status:
        return
    geo = state.geo
    E = geo.table_len
    heads = active_heads(geo, slots)
    nh = np.asarray(n_high, dtype=np.int64)
    nl = np.asarray(n_low, dtype=np.int64)
    need_h = cdiv(nh, geo.tokens_high)
    need_l = cdiv(nl, geo.tokens_low)
    allocated = state.pages[heads, 0].astype(np.int64)
    release = allocated - need_h - need_l
    if (release < 0).any():
        state.status |= NEGATIVE_RELEASE
        return
    offsets, total = _scan(release)
    _, end = _pointers(state)
    for i, h in enumerate(heads):
        row = state.page_table[h]
        p, kh, kl, r = int(allocated[i]), int(need_h[i]), int(need_l[i]), int(release[i])
        base = end + int(offsets[i])
        for j in range(r):
            state.free_ring[_slot(geo, base, j)] = row[kh + j]
        for j in range(kl):
            row[E - 1 - j] = row[p - 1 - j]
        row[kh:min(p, E - kl)] = -1
    state.tokens[heads, 0] = nh
    state.tokens[heads, 1] = nl
    state.pages[heads, 0] = need_h
    state.pages[heads, 1] = need_l
    state.ring_ptr[1] = _advance(geo, end, total)


def append_step(state: MemState, slots, n_high, n_low) -> None:
    """Record new token counts; take a page for any tier whose last page is full."""
    if state.status:
        return
    geo = state.geo
    E = geo.table_len
    heads = active_heads(geo, slots)
    nh = np.asarray(n_high, dtype=np.int64)
    nl = np.asarray(n_low, dtype=np.int64)
    ph = state.pages[heads, 0].astype(np.int64)
    pl = state.pages[heads, 1].astype(np.int64)
    add_h = np.maximum(cdiv(nh, geo.tokens_high) - ph, 0)
    add_l = np.maximum(cdiv(nl, geo.tokens_low) - pl, 0)
    if (ph + add_h + pl + add_l > E).any():
        state.status |= TABLE_OVERFLOW
        return
    offsets, total = _scan(add_h + add_l)
    start, _ = _pointers(state)
    if total > free_pages(state):
        state.status |= OUT_OF_PAGES
        return
    for i, h in enumerate(heads):
        row = state.page_table[h]
        base = start + int(offsets[i])
        for j in range(int(add_h[i])):
            row[int(ph[i]) + j] = state.free_ring[_slot(geo, base, j)]
        for j in range(int(add_l[i])):
            row[E - 1 - int(pl[i]) - j] = state.free_ring[_slot(geo, base, int(add_h[i]) + j)]
    state.tokens[heads, 0] = nh
    state.tokens[heads, 1] = nl
    state.pages[heads, 0] = ph + add_h
    state.pages[heads, 1] = pl + add_l
    state.ring_ptr[0] = _advance(geo, start, total)


def free_request(state: MemState, slots) -> None:
    """Return every page the slots' heads own to the ring's end."""
    if state.status:
        return
    geo = state.geo
    E = geo.table_len
    heads = active_heads(geo, slots)
    ph = state.pages[heads, 0].astype(np.int64)
    pl = state.pages[heads, 1].astype(np.int64)
    offsets, total = _scan(ph + pl)
    _, end = _pointers(state)
    for i, h in enumerate(heads):
        row = state.page_table[h]
        base = end + int(offsets[i])
        for j in range(int(ph[i])):
            state.free_ring[_slot(geo, base, j)] = row[j]
            row[j] = -1
        for j in range(int(pl[i])):
            state.free_ring[_slot(geo, base, int(ph[i]) + j)] = row[E - 1 - j]
            row[E - 1 - j] = -1
    state.tokens[heads] = 0
    state.pages[heads] = 0
    state.ring_ptr[1] = _advance(geo, end, total)


def check_invariants(state: MemState) -> None:
    """Every page is free or owned exactly once; rows hold IDs only inside their two regions."""
    geo = state.geo
    E = geo.table_len
    owned: list[int] = []
    for h in range(geo.n_heads):
        ph, pl = (int(x) for x in state.pages[h])
        th, tl = (int(x) for x in state.tokens[h])
        assert ph + pl <= E, f"head {h}: {ph}+{pl} pages exceed table length {E}"
        assert ph >= int(cdiv(th, geo.tokens_high)), f"head {h}: too few high pages"
        assert pl >= int(cdiv(tl, geo.tokens_low)), f"head {h}: too few low pages"
        row = state.page_table[h]
        high, low, middle = row[:ph], row[E - pl:], row[ph:E - pl]
        assert (high >= 0).all() and (low >= 0).all(), f"head {h}: unset entry in an owned region"
        assert (middle == -1).all(), f"head {h}: stale entry outside its regions"
        owned.extend(high.tolist())
        owned.extend(low.tolist())
    start, end = _pointers(state)
    assert start < 2 * geo.n_pages and end < 2 * geo.n_pages, f"ring_ptr {start, end} not below 2·n_pages"
    n_free = free_pages(state)
    free = [int(state.free_ring[_slot(geo, start, k)]) for k in range(n_free)]
    assert sorted(owned + free) == list(range(geo.n_pages)), "pages leaked or double-owned"
