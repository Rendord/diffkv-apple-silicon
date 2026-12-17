// Fig. 13 benchmark: on-GPU vs CPU memory management on unified memory.
// Usage: memmgr_bench [--quick] [out.jsonl]
//
// Variants:
//   gpu       on-GPU management, ring pointers on the GPU, one wait at the end of the phase
//   gpu-sync  the same kernels, with a wait and pointer readback around every operation
//   cpu-N     N CPU threads; each operation whose inputs come from attention is preceded by one
//             CPU-GPU round trip, the cost of handing GPU-produced counts to the CPU
#include "memmgr/cpu_manager.hpp"
#include "memmgr/gpu_manager.hpp"
#include "memmgr/inputs.hpp"
#include "memmgr/layout.hpp"
#include "memmgr/payload.hpp"
#include "memmgr/state.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace memmgr;

namespace {

using Clock = std::chrono::steady_clock;

struct Shape {
  const char* name;
  int layers;
  int kv_heads;
};
constexpr Shape kShapes[] = {{"qwen2.5-1.5b", 28, 2}, {"llama3-8b", 32, 8}};
constexpr int kHeadDim = 128;
constexpr int kPrompt = 1024;
constexpr int kGenSteps = 64;
constexpr size_t kPayloadPoolLimit = size_t(8) << 30;
const TierSpec kHigh{8, 4, 1, 2};
const TierSpec kLow{4, 2, 2, 4};
const std::vector<TierSpec> kPageTiers{{8, 4, 1, 2}, {4, 2, 2, 4}, {8, 2, 2, 4}};

struct Config {
  int warmup = 10;
  int reps = 100;
  std::vector<int> batches{1, 2, 4, 8, 16, 32, 64, 128, 256};
  std::string out = "results/memmgr-bench.jsonl";
};

struct Stats {
  double median_us;
  double p90_us;
};

Stats summarize(std::vector<double> us) {
  std::sort(us.begin(), us.end());
  return {us[us.size() / 2], us[size_t(0.9 * double(us.size() - 1))]};
}

double elapsed_us(Clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

Geometry make_geometry(const Shape& shape, int batch) {
  const int page_bytes = choose_page_bytes(kPageTiers, kHeadDim);
  Geometry g{};
  g.slots = batch;
  g.layers = shape.layers;
  g.kv_heads = shape.kv_heads;
  g.tokens_high = tokens_per_page(kHigh, page_bytes, kHeadDim);
  g.tokens_low = tokens_per_page(kLow, page_bytes, kHeadDim);
  g.table_len = (kPrompt + kGenSteps + g.tokens_high - 1) / g.tokens_high + 2;
  g.n_pages = g.n_heads() * g.table_len;
  g.page_bytes = page_bytes;
  return g;
}

struct Workload {
  std::unique_ptr<Inputs> allocate;
  std::unique_ptr<Inputs> compact;
  std::vector<std::unique_ptr<Inputs>> steps;
  std::unique_ptr<Inputs> release;
  uint64_t high_tokens = 0;  // after compaction, summed over heads
  uint64_t low_tokens = 0;
};

Workload make_workload(const State& state, uint32_t seed) {
  const Geometry& g = state.geo();
  std::vector<int32_t> slots(g.slots);
  std::iota(slots.begin(), slots.end(), 0);
  const std::vector<int32_t> lens(g.slots, kPrompt);
  const std::vector<int32_t> none;
  const int n = g.n_heads();
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> kept(0.2, 0.8), share(0.3, 0.9), coin(0.0, 1.0);
  std::vector<int32_t> nh(n), nl(n);
  Workload w;
  for (int i = 0; i < n; ++i) {
    const int keep = int(kept(rng) * kPrompt);
    nh[i] = int(share(rng) * keep);
    nl[i] = keep - nh[i];
    w.high_tokens += uint64_t(nh[i]);
    w.low_tokens += uint64_t(nl[i]);
  }
  w.allocate = std::make_unique<Inputs>(state, slots, lens, none);
  w.compact = std::make_unique<Inputs>(state, slots, nh, nl);
  for (int s = 0; s < kGenSteps; ++s) {
    for (int i = 0; i < n; ++i) {
      nh[i] += 1;
      if (coin(rng) < 0.5 && nh[i] > 0) {
        --nh[i];
        ++nl[i];
      }
      if (coin(rng) < 0.25 && nl[i] > 0) --nl[i];
    }
    w.steps.push_back(std::make_unique<Inputs>(state, slots, nh, nl));
  }
  w.release = std::make_unique<Inputs>(state, slots, none, none);
  return w;
}

enum class Kind { Gpu, GpuSync, Cpu };
struct Variant {
  std::string name;
  Kind kind;
  int threads;
};

// Untimed: bring the state to the start of `phase`.
void setup(GpuManager& gpu, State& state, const Workload& w, const std::string& phase) {
  gpu.wait();
  state.reset();
  if (phase == "prompt") return;
  gpu.allocate_prompt(*w.allocate);
  gpu.compact_prompt(*w.compact);
  if (phase == "free") {
    for (const auto& s : w.steps) gpu.append_step(*s);
  }
  gpu.wait();
}

// Microseconds for one rep: per phase, or per step for generation.
double run_phase(const std::string& phase, const Variant& v, GpuManager& gpu, CpuManager* cpu,
                 const Workload& w) {
  const bool sync = v.kind == Kind::GpuSync;
  const auto t0 = Clock::now();
  if (v.kind == Kind::Cpu) {
    if (phase == "prompt") {
      cpu->allocate_prompt(*w.allocate);
      gpu.round_trip();
      cpu->compact_prompt(*w.compact);
    } else if (phase == "generation") {
      for (const auto& s : w.steps) {
        gpu.round_trip();
        cpu->append_step(*s);
      }
    } else {
      cpu->free_request(*w.release);
    }
  } else {
    if (phase == "prompt") {
      gpu.allocate_prompt(*w.allocate, sync);
      gpu.compact_prompt(*w.compact, sync);
    } else if (phase == "generation") {
      for (const auto& s : w.steps) gpu.append_step(*s, sync);
    } else {
      gpu.free_request(*w.release, sync);
    }
    gpu.wait();
  }
  const double us = elapsed_us(t0);
  return phase == "generation" ? us / kGenSteps : us;
}

void write_row(std::ofstream& out, const char* shape, int batch, int heads, const std::string& phase,
               const std::string& variant, Stats s, std::optional<double> gpu_us = std::nullopt,
               std::optional<double> gbps = std::nullopt) {
  out << "{\"shape\": \"" << shape << "\", \"batch\": " << batch << ", \"n_heads\": " << heads
      << ", \"phase\": \"" << phase << "\", \"variant\": \"" << variant
      << "\", \"median_us\": " << s.median_us << ", \"p90_us\": " << s.p90_us;
  if (gpu_us) out << ", \"gpu_us\": " << *gpu_us;
  if (gbps) out << ", \"gbps\": " << *gbps;
  out << "}\n";
  out.flush();
  std::printf("%-13s b=%-4d %-10s %-8s median %10.1f us  p90 %10.1f us\n", shape, batch,
              phase.c_str(), variant.c_str(), s.median_us, s.p90_us);
}

void measure(std::ofstream& out, const Config& cfg, const Shape& shape, int batch) {
  const Geometry g = make_geometry(shape, batch);
  State state(g, false);
  GpuManager gpu(state);
  const Workload w = make_workload(state, 1234);
  const std::vector<Variant> variants{{"gpu", Kind::Gpu, 0},
                                      {"gpu-sync", Kind::GpuSync, 0},
                                      {"cpu-1", Kind::Cpu, 1},
                                      {"cpu-8", Kind::Cpu, 8},
                                      {"cpu-10", Kind::Cpu, 10}};
  for (const Variant& v : variants) {
    // Spinning CPU workers exist only while their own variant is measured.
    std::unique_ptr<CpuManager> cpu;
    if (v.kind == Kind::Cpu) cpu = std::make_unique<CpuManager>(state, v.threads);
    for (const std::string phase : {"prompt", "generation", "free"}) {
      std::vector<double> us, kernel_us;
      for (int rep = 0; rep < cfg.warmup + cfg.reps; ++rep) {
        setup(gpu, state, w, phase);
        if (v.kind == Kind::Gpu) gpu.begin_timing();
        const double t = run_phase(phase, v, gpu, cpu.get(), w);
        double k = 0.0;
        if (v.kind == Kind::Gpu) k = gpu.gpu_seconds() * 1e6 / (phase == "generation" ? kGenSteps : 1);
        if (const uint32_t st = gpu.status()) {
          std::fprintf(stderr, "status %u in %s/%s at batch %d\n", st, v.name.c_str(), phase.c_str(), batch);
          std::exit(1);
        }
        if (rep >= cfg.warmup) {
          us.push_back(t);
          if (v.kind == Kind::Gpu) kernel_us.push_back(k);
        }
      }
      std::optional<double> gpu_us;
      if (!kernel_us.empty()) gpu_us = summarize(kernel_us).median_us;
      write_row(out, shape.name, batch, g.n_heads(), phase, v.name, summarize(us), gpu_us);
    }
  }
}

void measure_round_trip(std::ofstream& out, const Config& cfg) {
  const Geometry g = make_geometry(kShapes[0], 1);
  State state(g, false);
  GpuManager gpu(state);
  std::vector<double> us;
  for (int rep = 0; rep < cfg.warmup + cfg.reps; ++rep) {
    const auto t0 = Clock::now();
    gpu.round_trip();
    if (rep >= cfg.warmup) us.push_back(elapsed_us(t0));
  }
  write_row(out, "any", 0, 0, "round_trip", "sync", summarize(us));
}

void measure_payload(std::ofstream& out, const Config& cfg, const Shape& shape, int batch) {
  const Geometry g = make_geometry(shape, batch);
  if (size_t(g.n_pages) * size_t(g.page_bytes) > kPayloadPoolLimit) return;
  State state(g, true);
  GpuManager gpu(state);
  Payload payload(state, kHigh, kLow, kHeadDim, kPrompt);
  const Workload w = make_workload(state, 1234);
  const PayloadParams& p = payload.params();
  const double bytes = double(w.high_tokens) * p.record_bytes[0] + double(w.low_tokens) * p.record_bytes[1];
  std::vector<double> us;
  for (int rep = 0; rep < cfg.warmup + cfg.reps; ++rep) {
    setup(gpu, state, w, "generation");
    const auto t0 = Clock::now();
    gpu.write_payload(*w.compact, payload);
    gpu.wait();
    if (rep >= cfg.warmup) us.push_back(elapsed_us(t0));
  }
  const Stats s = summarize(us);
  write_row(out, shape.name, batch, g.n_heads(), "payload", "gpu", s, std::nullopt,
            bytes / (s.median_us * 1e-6) / 1e9);
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--quick") {
      cfg.warmup = 2;
      cfg.reps = 5;
      cfg.batches = {1, 2};
    } else {
      cfg.out = arg;
    }
  }
  std::ofstream out(cfg.out);
  if (!out) {
    std::fprintf(stderr, "cannot open %s\n", cfg.out.c_str());
    return 1;
  }
  measure_round_trip(out, cfg);
  for (const Shape& s : kShapes) {
    for (int b : cfg.batches) measure(out, cfg, s, b);
  }
  for (const Shape& s : kShapes) {
    for (int b : cfg.batches) measure_payload(out, cfg, s, b);
  }
  return 0;
}
