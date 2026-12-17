#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace memmgr {

// Persistent pool whose workers spin between jobs, so dispatch latency is not an OS wake-up.
// The calling thread runs chunk 0. One thread runs everything inline.
class ThreadPool {
 public:
  using Body = std::function<void(int begin, int end)>;

  explicit ThreadPool(int threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int threads() const { return n_threads_; }
  void parallel_for(int n, const Body& body);

 private:
  void worker_loop(int w);
  void run_chunk(int w);

  int n_threads_;
  std::vector<std::thread> workers_;
  std::atomic<uint64_t> generation_{0};
  std::atomic<int> pending_{0};
  std::atomic<bool> stop_{false};
  const Body* body_ = nullptr;
  int n_ = 0;
};

}  // namespace memmgr
