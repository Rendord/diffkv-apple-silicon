"""Unified pages, the bidirectional page table, and KV memory accounting.

Memory is split into equal-size pages, each fixed to one precision at allocation. Because a
low-precision page packs more tokens into the same bytes, one bidirectional table per head suffices:
high-precision page IDs grow from the left, low-precision from the right.

This module is the source of the headline number. Every byte a real implementation would allocate is
counted here -- quantization metadata, scores, positions, and partial-page waste included -- because
a compression ratio computed from bit-widths alone is a spreadsheet estimate, not a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .importance import Tier

FP16_BYTES = 2
SCORE_BYTES = 4  # FP32. Conservative: overstating our own overhead is the honest direction.
POSITION_BYTES = 4  # int32


@dataclass(frozen=True)
class PrecisionSpec:
    """Per-token byte cost of one precision tier, for a single KV head."""

    key_bits: int
    value_bits: int
    head_dim: int
    key_groups: int = 1
    value_groups: int = 1

    @property
    def key_bytes(self) -> float:
        return self.head_dim * self.key_bits / 8

    @property
    def value_bytes(self) -> float:
        return self.head_dim * self.value_bits / 8

    @property
    def metadata_bytes(self) -> int:
        # An FP16 scale and zero point per quantization group, for each of keys and values.
        return 2 * (self.key_groups + self.value_groups) * FP16_BYTES

    @property
    def bytes_per_token(self) -> float:
        return (
            self.key_bytes
            + self.value_bytes
            + self.metadata_bytes
            + SCORE_BYTES
            + POSITION_BYTES
        )


def fp16_bytes_per_token(head_dim: int) -> int:
    """Uncompressed baseline: one key and one value vector, FP16, for a single head."""
    return 2 * head_dim * FP16_BYTES


@dataclass(frozen=True)
class PageConfig:
    """A page size, and the token capacity it implies at each precision."""

    page_bytes: int
    high: PrecisionSpec
    low: PrecisionSpec

    @property
    def tokens_per_high_page(self) -> int:
        return int(self.page_bytes // self.high.bytes_per_token)

    @property
    def tokens_per_low_page(self) -> int:
        return int(self.page_bytes // self.low.bytes_per_token)

    def __post_init__(self) -> None:
        if self.tokens_per_high_page < 1:
            raise ValueError(
                f"page_bytes={self.page_bytes} too small to hold one high-precision token "
                f"({self.high.bytes_per_token:.0f} B)"
            )
        # The bidirectional table's entry length assumes low pages never hold fewer tokens.
        if self.tokens_per_low_page < self.tokens_per_high_page:
            raise ValueError("low-precision pages must hold at least as many tokens as high")


def make_page_config(
    head_dim: int,
    page_bytes: int = 4096,
    high_bits: tuple[int, int] = (8, 4),
    low_bits: tuple[int, int] = (4, 2),
    high_groups: tuple[int, int] = (1, 2),
    low_groups: tuple[int, int] = (2, 4),
) -> PageConfig:
    """Page layout for the two tiers.

    Group counts default to the reference implementation's Qwen2 config, `[1, 2, 2, 4]`: finer
    grouping at lower precision, paid for in metadata.
    """
    return PageConfig(
        page_bytes=page_bytes,
        high=PrecisionSpec(high_bits[0], high_bits[1], head_dim, *high_groups),
        low=PrecisionSpec(low_bits[0], low_bits[1], head_dim, *low_groups),
    )


class BidirectionalPageTable:
    """One table per head. High-precision IDs fill from the left, low-precision from the right."""

    def __init__(self, entries: int):
        self.entries = entries
        self._ids: list[int | None] = [None] * entries
        self._n_high = 0
        self._n_low = 0

    def push_high(self, page_id: int) -> None:
        if self._n_high + self._n_low >= self.entries:
            raise MemoryError("page table full")
        self._ids[self._n_high] = page_id
        self._n_high += 1

    def push_low(self, page_id: int) -> None:
        if self._n_high + self._n_low >= self.entries:
            raise MemoryError("page table full")
        self._ids[self.entries - 1 - self._n_low] = page_id
        self._n_low += 1

    @property
    def high_pages(self) -> list[int]:
        return [pid for pid in self._ids[: self._n_high] if pid is not None]

    @property
    def low_pages(self) -> list[int]:
        tail = self._ids[self.entries - self._n_low :] if self._n_low else []
        return [pid for pid in reversed(tail) if pid is not None]

    @property
    def n_pages(self) -> int:
        return self._n_high + self._n_low


class CircularFreePageList:
    """All page IDs in one ring; ``start`` allocates, ``end`` recycles. Both wrap.

    Free and used pages each stay contiguous, which is what makes a parallel prefix sum usable for
    compaction. This reference keeps the invariant but not the parallelism -- our scope makes no
    throughput claim, only a memory one.
    """

    def __init__(self, n_pages: int):
        self._ring = list(range(n_pages))
        self._start = 0
        self._free = n_pages
        self.n_pages = n_pages
        self.peak_in_use = 0

    def allocate(self) -> int:
        if self._free == 0:
            raise MemoryError("no free pages")
        page_id = self._ring[self._start % self.n_pages]
        self._start += 1
        self._free -= 1
        self.peak_in_use = max(self.peak_in_use, self.n_pages - self._free)
        return page_id

    def recycle(self, page_id: int) -> None:
        if self._free == self.n_pages:
            raise ValueError("recycling into a fully free list")
        self._ring[(self._start + self._free) % self.n_pages] = page_id
        self._free += 1

    @property
    def in_use(self) -> int:
        return self.n_pages - self._free


@dataclass(frozen=True)
class MemoryReport:
    """Measured cache footprint against the FP16 baseline."""

    head_dim: int
    n_kv_heads: int
    n_layers: int
    n_tokens: int
    high_tokens: int
    low_tokens: int
    pruned_tokens: int
    high_pages: int
    low_pages: int
    page_bytes: int
    baseline_bytes: int

    @property
    def allocated_bytes(self) -> int:
        """What a paged allocator actually hands out -- whole pages, partial ones included."""
        return (self.high_pages + self.low_pages) * self.page_bytes

    @property
    def payload_bytes(self) -> float:
        """Bytes of live data inside those pages, ignoring partial-page waste."""
        cfg_high = self.high_pages * self.page_bytes
        cfg_low = self.low_pages * self.page_bytes
        return min(cfg_high + cfg_low, self.allocated_bytes)

    @property
    def ratio(self) -> float:
        """Allocated cache as a fraction of FP16. The headline number."""
        return self.allocated_bytes / self.baseline_bytes

    @property
    def compression(self) -> float:
        return self.baseline_bytes / self.allocated_bytes

    @property
    def fragmentation_bytes(self) -> int:
        return self.allocated_bytes - int(self.payload_bytes)

    def summary(self) -> str:
        return (
            f"tokens: {self.n_tokens}  "
            f"high={self.high_tokens} low={self.low_tokens} pruned={self.pruned_tokens}\n"
            f"pages:  high={self.high_pages} low={self.low_pages} "
            f"({self.page_bytes} B each)\n"
            f"memory: {self.allocated_bytes / 2**20:.2f} MiB vs "
            f"{self.baseline_bytes / 2**20:.2f} MiB FP16\n"
            f"ratio:  {self.ratio:.1%} of FP16  ({self.compression:.2f}x compression)"
        )


def account(
    tiers: np.ndarray,
    cfg: PageConfig,
    n_layers: int,
) -> MemoryReport:
    """Turn a per-head tier assignment into a measured memory report.

    ``tiers`` is ``[n_kv_heads, n_tokens]`` for a single layer; the result is scaled by ``n_layers``
    on the assumption that every layer behaves like the one measured. That assumption is a
    simplification and should be replaced by per-layer tiers once the model is in the loop.
    """
    n_kv_heads, n_tokens = tiers.shape
    head_dim = cfg.high.head_dim

    high_pages = 0
    low_pages = 0
    for head in range(n_kv_heads):
        n_high = int((tiers[head] == Tier.HIGH).sum())
        n_low = int((tiers[head] == Tier.LOW).sum())
        high_pages += -(-n_high // cfg.tokens_per_high_page)  # ceil
        low_pages += -(-n_low // cfg.tokens_per_low_page)

    baseline = fp16_bytes_per_token(head_dim) * n_tokens * n_kv_heads * n_layers

    return MemoryReport(
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        n_layers=n_layers,
        n_tokens=n_tokens,
        high_tokens=int((tiers == Tier.HIGH).sum()) * n_layers,
        low_tokens=int((tiers == Tier.LOW).sum()) * n_layers,
        pruned_tokens=int((tiers == Tier.PRUNED).sum()) * n_layers,
        high_pages=high_pages * n_layers,
        low_pages=low_pages * n_layers,
        page_bytes=cfg.page_bytes,
        baseline_bytes=baseline,
    )
