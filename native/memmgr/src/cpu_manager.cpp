#include "memmgr/cpu_manager.hpp"

#include <algorithm>
#include <atomic>

namespace memmgr {
namespace {

uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace

CpuManager::CpuManager(State& state, int threads) : s_(state), pool_(threads) {}

uint32_t CpuManager::status() const { return *s_.data<uint32_t>(s_.status); }

void CpuManager::clear_status() { *s_.data<uint32_t>(s_.status) = 0; }

// plan(i, demand) returns flag bits; apply(i, ring_base, demand) consumes the head's ring slice.
template <class Plan, class Apply>
void CpuManager::run(const Inputs& in, bool recycle, Plan plan, Apply apply) {
  uint32_t* status = s_.data<uint32_t>(s_.status);
  if (*status) return;
  const int n = int(in.n_active());
  uint32_t* demand = s_.data<uint32_t>(s_.demand);
  uint32_t* offsets = s_.data<uint32_t>(s_.offsets);

  std::atomic<uint32_t> flags{0};
  pool_.parallel_for(n, [&](int b, int e) {
    uint32_t f = 0;
    for (int i = b; i < e; ++i) {
      uint32_t d = 0;
      f |= plan(uint32_t(i), d);
      demand[i] = d;
    }
    if (f) flags.fetch_or(f, std::memory_order_relaxed);
  });
  if (const uint32_t f = flags.load(std::memory_order_relaxed)) {
    *status |= f;
    return;
  }

  uint32_t total = 0;
  for (int i = 0; i < n; ++i) {
    offsets[i] = total;
    total += demand[i];
  }
  // Counters run modulo 2·n_pages; with n_pages <= 2^30 every sum stays inside uint32, including
  // the ring indices base + offsets[i] + j < 3·n_pages.
  uint32_t* rp = s_.data<uint32_t>(s_.ring_ptr);
  const uint32_t wrap = 2 * uint32_t(s_.geo().n_pages);
  uint32_t base;
  if (recycle) {
    base = rp[1];
    rp[1] = (base + total) % wrap;
  } else {
    if (total > (rp[1] + wrap - rp[0]) % wrap) {
      *status |= kOutOfPages;
      return;
    }
    base = rp[0];
    rp[0] = (base + total) % wrap;
  }
  pool_.parallel_for(n, [&](int b, int e) {
    for (int i = b; i < e; ++i) apply(uint32_t(i), base + offsets[i], demand[i]);
  });
}

void CpuManager::allocate_prompt(const Inputs& in) {
  in.expect(in.slot_count(), 0);
  const Geometry& g = s_.geo();
  const uint32_t hps = g.heads_per_slot(), E = g.table_len, n_pages = g.n_pages, th = g.tokens_high;
  const int32_t* slots = in.slot_data();
  const int32_t* lens = in.a_data();
  int32_t* table = s_.data<int32_t>(s_.page_table);
  int32_t* tokens = s_.data<int32_t>(s_.tokens);
  int32_t* pages = s_.data<int32_t>(s_.pages);
  const int32_t* ring = s_.data<int32_t>(s_.free_ring);
  run(in, false,
      [=](uint32_t i, uint32_t& d) -> uint32_t {
        d = cdiv(uint32_t(lens[i / hps]), th) + 1;
        return d > E ? kTableOverflow : 0;
      },
      [=](uint32_t i, uint32_t base, uint32_t d) {
        const uint32_t h = uint32_t(slots[i / hps]) * hps + i % hps;
        int32_t* row = table + size_t(h) * E;
        for (uint32_t j = 0; j < d; ++j) row[j] = ring[(base + j) % n_pages];
        tokens[2 * h] = lens[i / hps];
        tokens[2 * h + 1] = 0;
        pages[2 * h] = int32_t(d);
        pages[2 * h + 1] = 0;
      });
}

void CpuManager::compact_prompt(const Inputs& in) {
  in.expect(int(in.n_active()), int(in.n_active()));
  const Geometry& g = s_.geo();
  const uint32_t hps = g.heads_per_slot(), E = g.table_len, n_pages = g.n_pages;
  const uint32_t th = g.tokens_high, tl = g.tokens_low;
  const int32_t* slots = in.slot_data();
  const int32_t* nh = in.a_data();
  const int32_t* nl = in.b_data();
  int32_t* table = s_.data<int32_t>(s_.page_table);
  int32_t* tokens = s_.data<int32_t>(s_.tokens);
  int32_t* pages = s_.data<int32_t>(s_.pages);
  int32_t* ring = s_.data<int32_t>(s_.free_ring);
  run(in, true,
      [=](uint32_t i, uint32_t& d) -> uint32_t {
        const uint32_t h = uint32_t(slots[i / hps]) * hps + i % hps;
        const int32_t need = int32_t(cdiv(uint32_t(nh[i]), th) + cdiv(uint32_t(nl[i]), tl));
        const int32_t release = pages[2 * h] - need;
        if (release < 0) {
          d = 0;
          return kNegativeRelease;
        }
        d = uint32_t(release);
        return 0;
      },
      [=](uint32_t i, uint32_t base, uint32_t release) {
        const uint32_t h = uint32_t(slots[i / hps]) * hps + i % hps;
        int32_t* row = table + size_t(h) * E;
        const uint32_t allocated = uint32_t(pages[2 * h]);
        const uint32_t need_h = cdiv(uint32_t(nh[i]), th);
        const uint32_t need_l = cdiv(uint32_t(nl[i]), tl);
        for (uint32_t j = 0; j < release; ++j) ring[(base + j) % n_pages] = row[need_h + j];
        for (uint32_t j = 0; j < need_l; ++j) row[E - 1 - j] = row[allocated - 1 - j];
        const uint32_t clear_end = std::min(allocated, E - need_l);
        for (uint32_t k = need_h; k < clear_end; ++k) row[k] = -1;
        tokens[2 * h] = nh[i];
        tokens[2 * h + 1] = nl[i];
        pages[2 * h] = int32_t(need_h);
        pages[2 * h + 1] = int32_t(need_l);
      });
}

void CpuManager::append_step(const Inputs& in) {
  in.expect(int(in.n_active()), int(in.n_active()));
  const Geometry& g = s_.geo();
  const uint32_t hps = g.heads_per_slot(), E = g.table_len, n_pages = g.n_pages;
  const uint32_t th = g.tokens_high, tl = g.tokens_low;
  const int32_t* slots = in.slot_data();
  const int32_t* nh = in.a_data();
  const int32_t* nl = in.b_data();
  int32_t* table = s_.data<int32_t>(s_.page_table);
  int32_t* tokens = s_.data<int32_t>(s_.tokens);
  int32_t* pages = s_.data<int32_t>(s_.pages);
  const int32_t* ring = s_.data<int32_t>(s_.free_ring);
  auto additions = [=](uint32_t h, uint32_t i, uint32_t& add_h, uint32_t& add_l) {
    const uint32_t ph = uint32_t(pages[2 * h]), pl = uint32_t(pages[2 * h + 1]);
    const uint32_t need_h = cdiv(uint32_t(nh[i]), th), need_l = cdiv(uint32_t(nl[i]), tl);
    add_h = need_h > ph ? need_h - ph : 0;
    add_l = need_l > pl ? need_l - pl : 0;
  };
  run(in, false,
      [=](uint32_t i, uint32_t& d) -> uint32_t {
        const uint32_t h = uint32_t(slots[i / hps]) * hps + i % hps;
        uint32_t add_h, add_l;
        additions(h, i, add_h, add_l);
        d = add_h + add_l;
        return uint32_t(pages[2 * h]) + add_h + uint32_t(pages[2 * h + 1]) + add_l > E ? kTableOverflow : 0;
      },
      [=](uint32_t i, uint32_t base, uint32_t) {
        const uint32_t h = uint32_t(slots[i / hps]) * hps + i % hps;
        int32_t* row = table + size_t(h) * E;
        const uint32_t ph = uint32_t(pages[2 * h]), pl = uint32_t(pages[2 * h + 1]);
        uint32_t add_h, add_l;
        additions(h, i, add_h, add_l);
        for (uint32_t j = 0; j < add_h; ++j) row[ph + j] = ring[(base + j) % n_pages];
        for (uint32_t j = 0; j < add_l; ++j) row[E - 1 - pl - j] = ring[(base + add_h + j) % n_pages];
        tokens[2 * h] = nh[i];
        tokens[2 * h + 1] = nl[i];
        pages[2 * h] = int32_t(ph + add_h);
        pages[2 * h + 1] = int32_t(pl + add_l);
      });
}

void CpuManager::free_request(const Inputs& in) {
  in.expect(0, 0);
  const Geometry& g = s_.geo();
  const uint32_t hps = g.heads_per_slot(), E = g.table_len, n_pages = g.n_pages;
  const int32_t* slots = in.slot_data();
  int32_t* table = s_.data<int32_t>(s_.page_table);
  int32_t* tokens = s_.data<int32_t>(s_.tokens);
  int32_t* pages = s_.data<int32_t>(s_.pages);
  int32_t* ring = s_.data<int32_t>(s_.free_ring);
  run(in, true,
      [=](uint32_t i, uint32_t& d) -> uint32_t {
        const uint32_t h = uint32_t(slots[i / hps]) * hps + i % hps;
        d = uint32_t(pages[2 * h] + pages[2 * h + 1]);
        return 0;
      },
      [=](uint32_t i, uint32_t base, uint32_t) {
        const uint32_t h = uint32_t(slots[i / hps]) * hps + i % hps;
        int32_t* row = table + size_t(h) * E;
        const uint32_t ph = uint32_t(pages[2 * h]), pl = uint32_t(pages[2 * h + 1]);
        for (uint32_t j = 0; j < ph; ++j) {
          ring[(base + j) % n_pages] = row[j];
          row[j] = -1;
        }
        for (uint32_t j = 0; j < pl; ++j) {
          ring[(base + ph + j) % n_pages] = row[E - 1 - j];
          row[E - 1 - j] = -1;
        }
        tokens[2 * h] = tokens[2 * h + 1] = 0;
        pages[2 * h] = pages[2 * h + 1] = 0;
      });
}

}  // namespace memmgr
