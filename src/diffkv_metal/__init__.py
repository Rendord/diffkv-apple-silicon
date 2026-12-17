"""Metal kernels for the DiffKV cache path.

MSL source lives here as strings compiled through ``mx.fast.metal_kernel``. Every kernel is checked
for numerical equivalence against ``diffkv_ref`` before it is used for anything.

``fast_attention`` is the live decode path. ``attention`` is a superseded single-kernel variant kept
for reference.
"""

from .attention import combine_partials, packed_attention
from .cache import DiffKVCache
from .fast_attention import packed_logits, two_tier_attention, weighted_values
from .quantize import pack_bits_per_word, quantize_pack, unpack_reference

__all__ = [
    "DiffKVCache",
    "combine_partials",
    "pack_bits_per_word",
    "packed_attention",
    "packed_logits",
    "quantize_pack",
    "two_tier_attention",
    "unpack_reference",
    "weighted_values",
]
