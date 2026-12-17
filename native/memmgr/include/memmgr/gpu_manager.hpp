#pragma once

#include "memmgr/inputs.hpp"
#include "memmgr/payload.hpp"
#include "memmgr/state.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace memmgr {

// Encodes each operation as plan -> scan -> apply in one command buffer. With sync_pointers false
// the ring pointers stay on the GPU and the host never waits; with it true the host waits and reads
// the pointers back around every operation, as the reference does.
class GpuManager {
 public:
  explicit GpuManager(State& state, const std::string& metallib_path = MEMMGR_METALLIB);
  ~GpuManager();
  GpuManager(const GpuManager&) = delete;
  GpuManager& operator=(const GpuManager&) = delete;

  void allocate_prompt(const Inputs& in, bool sync_pointers = false);
  void compact_prompt(const Inputs& in, bool sync_pointers = false);
  void append_step(const Inputs& in, bool sync_pointers = false);
  void free_request(const Inputs& in, bool sync_pointers = false);
  void write_payload(const Inputs& in, const Payload& payload);

  void wait();          // block until every committed command buffer finishes
  uint32_t status();    // wait, then read the sticky flags
  void clear_status();  // wait, then zero the flags
  void round_trip();    // commit an empty dispatch and wait: one CPU-GPU sync
  void begin_timing();  // start a GPU-timestamp window
  double gpu_seconds(); // wait; sum of each command buffer's GPU execution time in the window

  std::vector<uint32_t> debug_scan(const std::vector<uint32_t>& values, uint32_t* total);

 private:
  MTL::ComputePipelineState* pipeline(const char* name);
  void bind(MTL::ComputeCommandEncoder* enc, const Inputs& in);
  void run(const char* plan, const char* apply, bool apply_2d, uint32_t mode, const Inputs& in,
           bool sync_pointers);
  void commit(MTL::CommandBuffer* cb);
  void release_timed();

  State& s_;
  MTL::Library* library_ = nullptr;
  MTL::CommandQueue* queue_ = nullptr;
  MTL::ComputePipelineState* scan_ = nullptr;
  MTL::ComputePipelineState* noop_ = nullptr;
  std::vector<std::pair<std::string, MTL::ComputePipelineState*>> cache_;
  MTL::CommandBuffer* last_ = nullptr;
  std::vector<MTL::CommandBuffer*> timed_;  // retained while a timing window is open
  bool timing_ = false;
};

}  // namespace memmgr
