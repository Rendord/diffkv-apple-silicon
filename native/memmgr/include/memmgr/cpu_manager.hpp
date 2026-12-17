#pragma once

#include "memmgr/inputs.hpp"
#include "memmgr/state.hpp"
#include "memmgr/thread_pool.hpp"

#include <cstdint>

namespace memmgr {

// The four operations on the CPU, over the same shared buffers as the GPU manager. Plan and apply
// run across heads on the pool; the prefix sum is serial. Produces state bit-identical to the GPU.
class CpuManager {
 public:
  CpuManager(State& state, int threads);

  void allocate_prompt(const Inputs& in);
  void compact_prompt(const Inputs& in);
  void append_step(const Inputs& in);
  void free_request(const Inputs& in);

  uint32_t status() const;
  void clear_status();
  int threads() const { return pool_.threads(); }

 private:
  template <class Plan, class Apply>
  void run(const Inputs& in, bool recycle, Plan plan, Apply apply);

  State& s_;
  ThreadPool pool_;
};

}  // namespace memmgr
