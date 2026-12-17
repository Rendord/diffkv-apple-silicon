#pragma once

#include "memmgr/layout.hpp"
#include "memmgr/state.hpp"

#include <cstdint>

namespace memmgr {

// Mirrors `PayloadParams` in kernels/memmgr.metal: all fields uint32, same order.
struct PayloadParams {
  uint32_t n_active, heads_per_slot, table_len, page_bytes;
  uint32_t tokens_high, tokens_low, max_tokens, pad;
  uint32_t seg_offset[12];   // [tier * 6 + segment]: segment base within a page
  uint32_t seg_size[12];     // per-token bytes of each segment
  uint32_t src_offset[12];   // segment offset within a source record
  uint32_t record_bytes[2];  // source bytes per token, per tier
  uint32_t src_base[2];      // tier 0 records at 0, tier 1 records at max_tokens * record_bytes[0]
};

// Synthetic token records copied into assigned page slots. Every head copies the same records.
class Payload {
 public:
  Payload(const State& state, const TierSpec& high, const TierSpec& low, int head_dim, int max_tokens);
  ~Payload();
  Payload(const Payload&) = delete;
  Payload& operator=(const Payload&) = delete;

  const PayloadParams& params() const { return params_; }
  size_t source_bytes() const { return source_bytes_; }
  MTL::Buffer* source = nullptr;

 private:
  PayloadParams params_{};
  size_t source_bytes_ = 0;
};

}  // namespace memmgr
