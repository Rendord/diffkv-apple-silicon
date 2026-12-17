#include "memmgr/inputs.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace memmgr {
namespace {

MTL::Buffer* upload(MTL::Device* device, const std::vector<int32_t>& v) {
  const size_t bytes = std::max<size_t>(v.size() * sizeof(int32_t), sizeof(int32_t));
  MTL::Buffer* buf = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
  if (!buf) throw std::runtime_error("input buffer allocation failed");
  if (!v.empty()) std::memcpy(buf->contents(), v.data(), v.size() * sizeof(int32_t));
  return buf;
}

}  // namespace

Inputs::Inputs(const State& state, const std::vector<int32_t>& slot_ids,
               const std::vector<int32_t>& a_in, const std::vector<int32_t>& b_in)
    : slot_count_(int(slot_ids.size())), a_len_(int(a_in.size())), b_len_(int(b_in.size())) {
  const Geometry& g = state.geo();
  if (slot_ids.empty()) throw std::invalid_argument("an operation needs at least one slot");
  std::unordered_set<int32_t> seen;
  for (int32_t s : slot_ids) {
    if (s < 0 || s >= g.slots) throw std::invalid_argument("slot out of range: " + std::to_string(s));
    if (!seen.insert(s).second) throw std::invalid_argument("duplicate slot: " + std::to_string(s));
  }
  for (const auto* v : {&a_in, &b_in}) {
    for (int32_t x : *v) {
      if (x < 0) throw std::invalid_argument("token counts and lengths must be non-negative");
    }
  }
  n_active_ = uint32_t(slot_ids.size()) * uint32_t(g.heads_per_slot());
  slots = upload(state.device(), slot_ids);
  a = upload(state.device(), a_in);
  b = upload(state.device(), b_in);
}

Inputs::~Inputs() {
  for (MTL::Buffer* buf : {slots, a, b}) {
    if (buf) buf->release();
  }
}

void Inputs::expect(int a_len, int b_len) const {
  if (a_len_ != a_len || b_len_ != b_len) {
    throw std::invalid_argument("expected input lengths a=" + std::to_string(a_len) +
                                " b=" + std::to_string(b_len) + ", got a=" +
                                std::to_string(a_len_) + " b=" + std::to_string(b_len_));
  }
}

}  // namespace memmgr
