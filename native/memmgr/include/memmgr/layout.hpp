#pragma once

#include <vector>

namespace memmgr {

// Constants from the reference config defaults (vllm/config.py).
constexpr int kAlign = 32;
constexpr int kAlignKV = 128;
constexpr int kKeyVecSize = 4;
constexpr int kValueVecSize = 2;
constexpr int kPackBits = 16;
constexpr int kMetaBytes = 8;  // FP32 score + int32 position

struct TierSpec {
  int key_bits;
  int value_bits;
  int key_groups;
  int value_groups;
};

// Per-token bytes of the six segments, in page order.
struct SegmentSizes {
  int key, key_meta, value, value_meta, score, position;
  int total() const { return key + key_meta + value + value_meta + score + position; }
};

struct SegmentOffsets {
  int key, key_meta, value, value_meta, score, position, end;
};

SegmentSizes segment_sizes(const TierSpec& tier, int head_dim);
int block_bytes(const TierSpec& tier, int n_tokens, int head_dim);
int tokens_per_page(const TierSpec& tier, int page_bytes, int head_dim);
int choose_page_bytes(const std::vector<TierSpec>& tiers, int head_dim, int lo = 800, int hi = 8000);
SegmentOffsets segment_offsets(const TierSpec& tier, int n_tokens, int head_dim);

}  // namespace memmgr
