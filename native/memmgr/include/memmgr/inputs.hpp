#pragma once

#include "memmgr/state.hpp"

#include <cstdint>
#include <vector>

namespace memmgr {

// Per-operation inputs, staged in their own shared buffers so chained operations never alias.
// `a`: prompt length per slot (allocate) or high-tier token count per active head (compact, append).
// `b`: low-tier token count per active head (compact, append); empty otherwise.
class Inputs {
 public:
  Inputs(const State& state, const std::vector<int32_t>& slots, const std::vector<int32_t>& a,
         const std::vector<int32_t>& b);
  ~Inputs();
  Inputs(const Inputs&) = delete;
  Inputs& operator=(const Inputs&) = delete;

  uint32_t n_active() const { return n_active_; }
  int slot_count() const { return slot_count_; }
  void expect(int a_len, int b_len) const;

  const int32_t* slot_data() const { return static_cast<const int32_t*>(slots->contents()); }
  const int32_t* a_data() const { return static_cast<const int32_t*>(a->contents()); }
  const int32_t* b_data() const { return static_cast<const int32_t*>(b->contents()); }

  MTL::Buffer* slots = nullptr;
  MTL::Buffer* a = nullptr;
  MTL::Buffer* b = nullptr;

 private:
  uint32_t n_active_ = 0;
  int slot_count_ = 0;
  int a_len_ = 0;
  int b_len_ = 0;
};

}  // namespace memmgr
