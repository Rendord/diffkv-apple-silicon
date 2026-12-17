#include "memmgr/gpu_manager.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace memmgr {
namespace {

enum Mode : uint32_t { kAllocate = 0, kRecycle = 1, kScanOnly = 2 };

// Mirrors `Params` in kernels/memmgr.metal.
struct Params {
  uint32_t n_active, heads_per_slot, table_len, n_pages, tokens_high, tokens_low;
  uint32_t use_host_ptr, host_start, host_end, mode;
};

enum Binding : int {
  kSlots = 0, kA = 1, kB = 2, kPageTable = 3, kTokens = 4, kPages = 5, kFreeRing = 6,
  kRingPtr = 7, kStatus = 8, kDemand = 9, kOffsets = 10, kOpInfo = 11, kParams = 12,
  kPool = 13, kSource = 14, kPayloadParams = 15,
};

constexpr uint32_t kScanThreads = 1024;

struct Autorelease {
  NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
  ~Autorelease() { pool->release(); }
};

MTL::Size threads_1d(uint32_t n) { return MTL::Size(n, 1, 1); }
MTL::Size group_1d(uint32_t n) { return MTL::Size(std::min<uint32_t>(std::max(n, 1u), 256), 1, 1); }

std::string describe(NS::Error* err) {
  if (!err || !err->localizedDescription()) return "";
  return std::string(": ") + err->localizedDescription()->utf8String();
}

void check(MTL::CommandBuffer* cb) {
  if (cb->status() == MTL::CommandBufferStatusError)
    throw std::runtime_error("command buffer failed" + describe(cb->error()));
}

}  // namespace

GpuManager::GpuManager(State& state, const std::string& path) : s_(state) {
  Autorelease ar;
  NS::Error* err = nullptr;
  NS::URL* url = NS::URL::fileURLWithPath(NS::String::string(path.c_str(), NS::UTF8StringEncoding));
  library_ = s_.device()->newLibrary(url, &err);
  if (!library_) throw std::runtime_error("cannot load metallib: " + path + describe(err));
  queue_ = s_.device()->newCommandQueue();
  scan_ = pipeline("scan_demand");
  noop_ = pipeline("noop");
  if (scan_->maxTotalThreadsPerThreadgroup() < kScanThreads || scan_->threadExecutionWidth() != 32) {
    throw std::runtime_error("scan needs 1024 threads per threadgroup and SIMD width 32");
  }
}

GpuManager::~GpuManager() {
  wait();
  for (auto& [name, ps] : cache_) ps->release();
  release_timed();
  if (last_) last_->release();
  if (queue_) queue_->release();
  if (library_) library_->release();
}

MTL::ComputePipelineState* GpuManager::pipeline(const char* name) {
  for (auto& [n, ps] : cache_) {
    if (n == name) return ps;
  }
  Autorelease ar;
  MTL::Function* f = library_->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
  if (!f) throw std::runtime_error(std::string("kernel not found: ") + name);
  NS::Error* err = nullptr;
  MTL::ComputePipelineState* ps = s_.device()->newComputePipelineState(f, &err);
  f->release();
  if (!ps) throw std::runtime_error(std::string("pipeline failed: ") + name + describe(err));
  cache_.emplace_back(name, ps);
  return ps;
}

void GpuManager::bind(MTL::ComputeCommandEncoder* enc, const Inputs& in) {
  enc->setBuffer(in.slots, 0, kSlots);
  enc->setBuffer(in.a, 0, kA);
  enc->setBuffer(in.b, 0, kB);
  enc->setBuffer(s_.page_table, 0, kPageTable);
  enc->setBuffer(s_.tokens, 0, kTokens);
  enc->setBuffer(s_.pages, 0, kPages);
  enc->setBuffer(s_.free_ring, 0, kFreeRing);
  enc->setBuffer(s_.ring_ptr, 0, kRingPtr);
  enc->setBuffer(s_.status, 0, kStatus);
  enc->setBuffer(s_.demand, 0, kDemand);
  enc->setBuffer(s_.offsets, 0, kOffsets);
  enc->setBuffer(s_.op_info, 0, kOpInfo);
}

void GpuManager::commit(MTL::CommandBuffer* cb) {
  cb->retain();
  if (timing_) timed_.push_back(cb->retain());
  if (last_) last_->release();
  last_ = cb;
  cb->commit();
}

// A serial compute encoder runs dispatches in order with device-memory writes visible to the next.
void GpuManager::run(const char* plan_name, const char* apply_name, bool apply_2d, uint32_t mode,
                     const Inputs& in, bool sync) {
  MTL::ComputePipelineState* plan = pipeline(plan_name);
  MTL::ComputePipelineState* apply = pipeline(apply_name);
  Autorelease ar;
  const Geometry& g = s_.geo();
  const uint32_t n = in.n_active();
  Params p{n, uint32_t(g.heads_per_slot()), uint32_t(g.table_len), uint32_t(g.n_pages),
           uint32_t(g.tokens_high), uint32_t(g.tokens_low), 0, 0, 0, mode};
  if (sync) {
    wait();
    const uint32_t* rp = s_.data<uint32_t>(s_.ring_ptr);
    p.use_host_ptr = 1;
    p.host_start = rp[0];
    p.host_end = rp[1];
  }
  MTL::CommandBuffer* cb = queue_->commandBuffer();
  MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
  bind(enc, in);
  enc->setBytes(&p, sizeof p, kParams);

  enc->setComputePipelineState(plan);
  enc->dispatchThreads(threads_1d(n), group_1d(n));
  enc->setComputePipelineState(scan_);
  enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(kScanThreads, 1, 1));
  enc->setComputePipelineState(apply);
  if (apply_2d) {
    const uint32_t tw = std::min<uint32_t>(uint32_t(g.table_len), 32);
    const uint32_t th = std::max<uint32_t>(1, std::min<uint32_t>(n, 256 / tw));
    enc->dispatchThreads(MTL::Size(g.table_len, n, 1), MTL::Size(tw, th, 1));
  } else {
    enc->dispatchThreads(threads_1d(n), group_1d(n));
  }
  enc->endEncoding();
  commit(cb);
  if (sync) wait();
}

void GpuManager::allocate_prompt(const Inputs& in, bool sync) {
  in.expect(in.slot_count(), 0);
  run("plan_allocate", "apply_allocate", true, kAllocate, in, sync);
}

void GpuManager::compact_prompt(const Inputs& in, bool sync) {
  in.expect(int(in.n_active()), int(in.n_active()));
  run("plan_compact", "apply_compact", false, kRecycle, in, sync);
}

void GpuManager::append_step(const Inputs& in, bool sync) {
  in.expect(int(in.n_active()), int(in.n_active()));
  run("plan_append", "apply_append", false, kAllocate, in, sync);
}

void GpuManager::free_request(const Inputs& in, bool sync) {
  in.expect(0, 0);
  run("plan_free", "apply_free", false, kRecycle, in, sync);
}

void GpuManager::write_payload(const Inputs& in, const Payload& payload) {
  if (!s_.pool) throw std::logic_error("state has no pool");
  MTL::ComputePipelineState* ps = pipeline("write_payload");
  Autorelease ar;
  PayloadParams p = payload.params();
  p.n_active = in.n_active();
  MTL::CommandBuffer* cb = queue_->commandBuffer();
  MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
  enc->setComputePipelineState(ps);
  enc->setBuffer(in.slots, 0, kSlots);
  enc->setBuffer(s_.page_table, 0, kPageTable);
  enc->setBuffer(s_.tokens, 0, kTokens);
  enc->setBuffer(s_.pool, 0, kPool);
  enc->setBuffer(payload.source, 0, kSource);
  enc->setBytes(&p, sizeof p, kPayloadParams);
  enc->dispatchThreads(MTL::Size(p.max_tokens, p.n_active, 1), MTL::Size(32, 8, 1));
  enc->endEncoding();
  commit(cb);
}

void GpuManager::wait() {
  if (!last_) return;
  last_->waitUntilCompleted();
  check(last_);
}

uint32_t GpuManager::status() {
  wait();
  return *s_.data<uint32_t>(s_.status);
}

void GpuManager::clear_status() {
  wait();
  *s_.data<uint32_t>(s_.status) = 0;
}

void GpuManager::round_trip() {
  Autorelease ar;
  MTL::CommandBuffer* cb = queue_->commandBuffer();
  MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
  enc->setComputePipelineState(noop_);
  enc->dispatchThreads(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
  enc->endEncoding();
  commit(cb);
  cb->waitUntilCompleted();
  check(cb);
}

void GpuManager::release_timed() {
  for (MTL::CommandBuffer* cb : timed_) cb->release();
  timed_.clear();
}

void GpuManager::begin_timing() {
  wait();
  release_timed();
  timing_ = true;
}

// Sums each command buffer's own execution span, so idle gaps between buffers are not counted.
double GpuManager::gpu_seconds() {
  wait();
  timing_ = false;
  double total = 0.0;
  for (MTL::CommandBuffer* cb : timed_) total += cb->GPUEndTime() - cb->GPUStartTime();
  release_timed();
  return total;
}

std::vector<uint32_t> GpuManager::debug_scan(const std::vector<uint32_t>& values, uint32_t* total) {
  Autorelease ar;
  MTL::Device* d = s_.device();
  const size_t bytes = std::max<size_t>(values.size() * sizeof(uint32_t), 4);
  MTL::Buffer* demand = d->newBuffer(values.data(), bytes, MTL::ResourceStorageModeShared);
  MTL::Buffer* offsets = d->newBuffer(bytes, MTL::ResourceStorageModeShared);
  MTL::Buffer* info = d->newBuffer(8, MTL::ResourceStorageModeShared);
  Params p{uint32_t(values.size()), 1, 1, 1, 1, 1, 0, 0, 0, kScanOnly};
  MTL::CommandBuffer* cb = queue_->commandBuffer();
  MTL::ComputeCommandEncoder* enc = cb->computeCommandEncoder();
  enc->setComputePipelineState(scan_);
  enc->setBuffer(s_.ring_ptr, 0, kRingPtr);
  enc->setBuffer(s_.status, 0, kStatus);
  enc->setBuffer(demand, 0, kDemand);
  enc->setBuffer(offsets, 0, kOffsets);
  enc->setBuffer(info, 0, kOpInfo);
  enc->setBytes(&p, sizeof p, kParams);
  enc->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(kScanThreads, 1, 1));
  enc->endEncoding();
  commit(cb);
  cb->waitUntilCompleted();
  if (cb->status() == MTL::CommandBufferStatusError) {
    demand->release();
    offsets->release();
    info->release();
  }
  check(cb);
  const auto* out = static_cast<const uint32_t*>(offsets->contents());
  std::vector<uint32_t> result(out, out + values.size());
  *total = static_cast<const uint32_t*>(info->contents())[1];
  demand->release();
  offsets->release();
  info->release();
  return result;
}

}  // namespace memmgr
