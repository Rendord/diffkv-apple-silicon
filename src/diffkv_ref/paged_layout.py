"""Unified-page layout, ported from the DiffKV reference implementation.

Tokens per page and page sizing follow ``vllm/config.py`` (``_block_bytes_from_tokens``,
``_block_tokens_from_bytes``, ``compute_cache_block_size``). Segment offsets follow the compile-time
bases in ``csrc/cache_kernels.cu``. Codes pack into 16-bit words.
"""

from __future__ import annotations

from dataclasses import dataclass

ALIGN = 32
ALIGN_KV = 128
KEY_VEC_SIZE = 4
VALUE_VEC_SIZE = 2
PACK_BITS = 16
META_BYTES = 8  # FP32 score + int32 position


def _round_up(a: int, b: int) -> int:
    return -(-a // b) * b


@dataclass(frozen=True)
class TierSpec:
    key_bits: int
    value_bits: int
    key_groups: int
    value_groups: int

    def segment_sizes(self, head_dim: int) -> tuple[int, int, int, int, int, int]:
        """Per-token bytes of the six segments, in page order."""
        return (
            self.key_bits * head_dim // 8,
            4 * self.key_groups,
            self.value_bits * head_dim // 8,
            4 * self.value_groups,
            4,
            4,
        )

    def bytes_per_token(self, head_dim: int) -> int:
        return sum(self.segment_sizes(head_dim))

    def check(self, head_dim: int) -> None:
        for bits in (self.key_bits, self.value_bits):
            if bits <= 0 or PACK_BITS % bits:
                raise ValueError(f"bit-width {bits} must divide {PACK_BITS}")
        if (head_dim // (PACK_BITS // self.key_bits)) % KEY_VEC_SIZE:
            raise ValueError("key packs must be a multiple of KEY_VEC_SIZE")


@dataclass(frozen=True)
class SegmentOffsets:
    key: int
    key_meta: int
    value: int
    value_meta: int
    score: int
    position: int
    end: int


def block_bytes(tier: TierSpec, n_tokens: int, head_dim: int) -> int:
    """Padded page bytes needed to hold ``n_tokens`` at this tier."""
    tier.check(head_dim)
    k, kq, _v, vq, _s, _p = tier.segment_sizes(head_dim)
    keys = _round_up(n_tokens * k, ALIGN) + _round_up(n_tokens * kq, ALIGN)
    keys = _round_up(keys, ALIGN_KV)
    value_packs = head_dim // (PACK_BITS // tier.value_bits)
    padded_values = -(-n_tokens // VALUE_VEC_SIZE) * value_packs * VALUE_VEC_SIZE * 2
    values = _round_up(padded_values, ALIGN) + _round_up(n_tokens * vq, ALIGN)
    meta = _round_up(n_tokens * META_BYTES, ALIGN)
    return _round_up(keys + values + meta, ALIGN_KV)


def tokens_per_page(tier: TierSpec, page_bytes: int, head_dim: int) -> int:
    if page_bytes % ALIGN:
        raise ValueError(f"page_bytes must be a multiple of {ALIGN}")
    n = page_bytes // tier.bytes_per_token(head_dim)
    while n > 0 and block_bytes(tier, n, head_dim) > page_bytes:
        n -= 1
    if n <= 0:
        raise ValueError(f"page_bytes={page_bytes} holds no token at {tier}")
    return n


def _residual(tier: TierSpec, page_bytes: int, head_dim: int) -> float:
    n = tokens_per_page(tier, page_bytes, head_dim)
    return 1 - n * tier.bytes_per_token(head_dim) / page_bytes


def choose_page_bytes(tiers: list[TierSpec], head_dim: int, lo: int = 800, hi: int = 8000) -> int:
    """Smallest page size minimising the worst tier's unused fraction."""
    best: float | None = None
    choice = 0
    for step in range(lo // ALIGN, hi // ALIGN + 1):
        page = step * ALIGN
        worst = max(_residual(t, page, head_dim) for t in tiers)
        if best is None or worst < best:
            best, choice = worst, page
    return choice


def segment_offsets(tier: TierSpec, n_tokens: int, head_dim: int) -> SegmentOffsets:
    """Offsets, in bytes, of the six segments in a page holding ``n_tokens``.

    The reference's constexpr bases count uint16 elements; these are the same offsets times two.
    """
    tier.check(head_dim)
    k, kq, v, vq, _s, _p = tier.segment_sizes(head_dim)
    key_meta = _round_up(n_tokens * k, ALIGN)
    value = _round_up(n_tokens * kq + key_meta, ALIGN_KV)
    padded = _round_up(n_tokens, VALUE_VEC_SIZE)
    value_meta = _round_up(padded * v, ALIGN) + value
    score = _round_up(n_tokens * vq, ALIGN) + value_meta
    position = score + 4 * n_tokens
    return SegmentOffsets(0, key_meta, value, value_meta, score, position, position + 4 * n_tokens)
