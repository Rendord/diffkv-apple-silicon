"""NumPy reference implementation of DiffKV.

Ground truth for the Metal kernels. Correctness lives here; performance does not.
"""

from .attention import (
    attention_over_compressed,
    attention_probs,
    compress_cache,
    reference_attention,
)
from .importance import RECENT_WINDOW, Tier, assign_tiers, demote, tier_counts, token_scores
from .pages import (
    BidirectionalPageTable,
    CircularFreePageList,
    MemoryReport,
    PageConfig,
    PrecisionSpec,
    account,
    fp16_bytes_per_token,
    make_page_config,
)
from .quant import (
    FP16_MAX,
    K4V2,
    K8V4,
    check_fp16_metadata,
    dequantize,
    dequantize_grouped,
    fp16_metadata_overflows,
    quantize,
    quantize_grouped,
    relative_error,
    roundtrip,
    roundtrip_grouped,
)

__all__ = [
    "FP16_MAX",
    "K4V2",
    "K8V4",
    "RECENT_WINDOW",
    "BidirectionalPageTable",
    "CircularFreePageList",
    "MemoryReport",
    "PageConfig",
    "PrecisionSpec",
    "Tier",
    "account",
    "assign_tiers",
    "attention_over_compressed",
    "attention_probs",
    "check_fp16_metadata",
    "compress_cache",
    "demote",
    "dequantize",
    "dequantize_grouped",
    "fp16_bytes_per_token",
    "fp16_metadata_overflows",
    "make_page_config",
    "quantize",
    "quantize_grouped",
    "reference_attention",
    "relative_error",
    "roundtrip",
    "roundtrip_grouped",
    "tier_counts",
    "token_scores",
]
