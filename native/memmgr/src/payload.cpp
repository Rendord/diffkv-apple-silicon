#include "memmgr/payload.hpp"

#include <stdexcept>

namespace memmgr {

Payload::Payload(const State& state, const TierSpec& high, const TierSpec& low, int head_dim,
                 int max_tokens) {
  const Geometry& g = state.geo();
  if (g.page_bytes <= 0) throw std::invalid_argument("payload needs a geometry with page_bytes");
  if (tokens_per_page(high, g.page_bytes, head_dim) != g.tokens_high ||
      tokens_per_page(low, g.page_bytes, head_dim) != g.tokens_low) {
    throw std::invalid_argument("geometry tokens per page disagree with the tier layout");
  }
  params_.heads_per_slot = uint32_t(g.heads_per_slot());
  params_.table_len = uint32_t(g.table_len);
  params_.page_bytes = uint32_t(g.page_bytes);
  params_.tokens_high = uint32_t(g.tokens_high);
  params_.tokens_low = uint32_t(g.tokens_low);
  params_.max_tokens = uint32_t(max_tokens);

  const TierSpec tiers[2] = {high, low};
  const int per_page[2] = {g.tokens_high, g.tokens_low};
  for (int t = 0; t < 2; ++t) {
    const SegmentOffsets o = segment_offsets(tiers[t], per_page[t], head_dim);
    if (o.end > g.page_bytes) throw std::invalid_argument("segments overflow the page");
    const SegmentSizes s = segment_sizes(tiers[t], head_dim);
    const int offs[6] = {o.key, o.key_meta, o.value, o.value_meta, o.score, o.position};
    const int sizes[6] = {s.key, s.key_meta, s.value, s.value_meta, s.score, s.position};
    uint32_t src = 0;
    for (int k = 0; k < 6; ++k) {
      params_.seg_offset[t * 6 + k] = uint32_t(offs[k]);
      params_.seg_size[t * 6 + k] = uint32_t(sizes[k]);
      params_.src_offset[t * 6 + k] = src;
      src += uint32_t(sizes[k]);
    }
    params_.record_bytes[t] = src;
  }
  params_.src_base[0] = 0;
  params_.src_base[1] = uint32_t(max_tokens) * params_.record_bytes[0];

  source_bytes_ = size_t(max_tokens) * (params_.record_bytes[0] + params_.record_bytes[1]);
  source = state.device()->newBuffer(source_bytes_, MTL::ResourceStorageModeShared);
  if (!source) throw std::runtime_error("payload source allocation failed");
  auto* bytes = static_cast<uint8_t*>(source->contents());
  for (size_t k = 0; k < source_bytes_; ++k) bytes[k] = uint8_t((k * 2654435761u) >> 24);
}

Payload::~Payload() {
  if (source) source->release();
}

}  // namespace memmgr
