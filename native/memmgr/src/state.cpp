#include "memmgr/state.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace memmgr {

State::State(const Geometry& geo, bool allocate_pool) : geo_(geo) {
  if (geo.slots <= 0 || geo.layers <= 0 || geo.kv_heads <= 0 || geo.n_pages <= 0 ||
      geo.tokens_high <= 0 || geo.tokens_low < geo.tokens_high || geo.table_len <= 0) {
    throw std::invalid_argument("invalid geometry");
  }
  device_ = MTL::CreateSystemDefaultDevice();
  if (!device_) throw std::runtime_error("no Metal device");

  const size_t n = size_t(geo.n_heads());
  page_table = make(n * size_t(geo.table_len) * sizeof(int32_t));
  tokens = make(n * 2 * sizeof(int32_t));
  pages = make(n * 2 * sizeof(int32_t));
  free_ring = make(size_t(geo.n_pages) * sizeof(int32_t));
  ring_ptr = make(2 * sizeof(uint32_t));
  status = make(sizeof(uint32_t));
  demand = make(n * sizeof(uint32_t));
  offsets = make(n * sizeof(uint32_t));
  op_info = make(2 * sizeof(uint32_t));
  if (allocate_pool) {
    if (geo.page_bytes <= 0) throw std::invalid_argument("a pool needs page_bytes");
    const size_t bytes = size_t(geo.n_pages) * size_t(geo.page_bytes);
    if (bytes > device_->maxBufferLength()) throw std::runtime_error("pool exceeds maxBufferLength");
    pool = make(bytes);
  }
  reset();
}

MTL::Buffer* State::make(size_t bytes) {
  MTL::Buffer* b = device_->newBuffer(std::max<size_t>(bytes, 4), MTL::ResourceStorageModeShared);
  if (!b) throw std::runtime_error("buffer allocation failed");
  return b;
}

State::~State() {
  for (MTL::Buffer* b : {page_table, tokens, pages, free_ring, ring_ptr, status, demand, offsets,
                         op_info, pool}) {
    if (b) b->release();
  }
  if (device_) device_->release();
}

void State::reset() {
  const size_t n = size_t(geo_.n_heads());
  std::fill_n(data<int32_t>(page_table), n * size_t(geo_.table_len), -1);
  std::memset(tokens->contents(), 0, n * 2 * sizeof(int32_t));
  std::memset(pages->contents(), 0, n * 2 * sizeof(int32_t));
  int32_t* ring = data<int32_t>(free_ring);
  std::iota(ring, ring + geo_.n_pages, 0);
  data<uint32_t>(ring_ptr)[0] = 0;
  data<uint32_t>(ring_ptr)[1] = uint32_t(geo_.n_pages);
  *data<uint32_t>(status) = 0;
}

}  // namespace memmgr
