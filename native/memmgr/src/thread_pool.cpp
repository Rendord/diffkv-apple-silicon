#include "memmgr/thread_pool.hpp"

#include <algorithm>

namespace memmgr {
namespace {

inline void cpu_relax() { asm volatile("yield"); }

}  // namespace

ThreadPool::ThreadPool(int threads) : n_threads_(std::max(1, threads)) {
  for (int w = 1; w < n_threads_; ++w) workers_.emplace_back([this, w] { worker_loop(w); });
}

ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_release);
  for (std::thread& t : workers_) t.join();
}

void ThreadPool::run_chunk(int w) {
  const int per = (n_ + n_threads_ - 1) / n_threads_;
  const int begin = std::min(n_, w * per);
  const int end = std::min(n_, begin + per);
  if (begin < end) (*body_)(begin, end);
}

void ThreadPool::worker_loop(int w) {
  uint64_t seen = 0;
  for (;;) {
    uint64_t g;
    while ((g = generation_.load(std::memory_order_acquire)) == seen) {
      if (stop_.load(std::memory_order_acquire)) return;
      cpu_relax();
    }
    seen = g;
    run_chunk(w);
    pending_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

void ThreadPool::parallel_for(int n, const Body& body) {
  if (n <= 0) return;
  if (n_threads_ == 1) {
    body(0, n);
    return;
  }
  body_ = &body;
  n_ = n;
  pending_.store(n_threads_ - 1, std::memory_order_relaxed);
  generation_.fetch_add(1, std::memory_order_release);
  run_chunk(0);
  while (pending_.load(std::memory_order_acquire) != 0) cpu_relax();
}

}  // namespace memmgr
