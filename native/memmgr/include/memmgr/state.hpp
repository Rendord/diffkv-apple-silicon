#pragma once

#include <Metal/Metal.hpp>

#include <cstdint>

namespace memmgr {

enum StatusFlag : uint32_t { kOutOfPages = 1, kTableOverflow = 2, kNegativeRelease = 4 };

struct Geometry {
  int slots;
  int layers;
  int kv_heads;
  int n_pages;
  int tokens_high;
  int tokens_low;
  int table_len;
  int page_bytes;  // 0 when no pool is allocated
  int heads_per_slot() const { return layers * kv_heads; }
  int n_heads() const { return slots * heads_per_slot(); }
};

// Manager state in shared storage: the CPU and GPU managers operate on the same bytes.
// Call reset() only while no GPU work is in flight.
class State {
 public:
  State(const Geometry& geo, bool allocate_pool);
  ~State();
  State(const State&) = delete;
  State& operator=(const State&) = delete;

  void reset();
  const Geometry& geo() const { return geo_; }
  MTL::Device* device() const { return device_; }

  template <class T>
  T* data(MTL::Buffer* b) const {
    return static_cast<T*>(b->contents());
  }

  MTL::Buffer* page_table = nullptr;  // int32 [N × E]
  MTL::Buffer* tokens = nullptr;      // int32 [N × 2]: high, low
  MTL::Buffer* pages = nullptr;       // int32 [N × 2]: high, low
  MTL::Buffer* free_ring = nullptr;   // int32 [n_pages]
  MTL::Buffer* ring_ptr = nullptr;    // uint32 [2]: start, end
  MTL::Buffer* status = nullptr;      // uint32 [1]
  MTL::Buffer* demand = nullptr;      // uint32 [N] scratch
  MTL::Buffer* offsets = nullptr;     // uint32 [N] scratch
  MTL::Buffer* op_info = nullptr;     // uint32 [2] scratch: ring base, total
  MTL::Buffer* pool = nullptr;        // uint8 [n_pages × page_bytes], optional

 private:
  MTL::Buffer* make(size_t bytes);

  Geometry geo_;
  MTL::Device* device_ = nullptr;
};

}  // namespace memmgr
