#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "memmgr/cpu_manager.hpp"
#include "memmgr/gpu_manager.hpp"
#include "memmgr/inputs.hpp"
#include "memmgr/layout.hpp"
#include "memmgr/payload.hpp"
#include "memmgr/state.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace memmgr;

namespace {

using UintArray = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using IntArray = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
nb::ndarray<nb::numpy, T> view(MTL::Buffer* b, std::initializer_list<size_t> shape, nb::handle owner) {
  return nb::ndarray<nb::numpy, T>(b->contents(), shape, owner);
}

std::vector<int32_t> to_vec(const IntArray& a) {
  return std::vector<int32_t>(a.data(), a.data() + a.shape(0));
}

}  // namespace

NB_MODULE(diffkv_memmgr, m) {
  m.attr("OUT_OF_PAGES") = uint32_t(kOutOfPages);
  m.attr("TABLE_OVERFLOW") = uint32_t(kTableOverflow);
  m.attr("NEGATIVE_RELEASE") = uint32_t(kNegativeRelease);
  m.def("default_metallib", [] { return std::string(MEMMGR_METALLIB); });

  nb::class_<TierSpec>(m, "TierSpec")
      .def("__init__",
           [](TierSpec* t, int kb, int vb, int kg, int vg) { new (t) TierSpec{kb, vb, kg, vg}; },
           "key_bits"_a, "value_bits"_a, "key_groups"_a, "value_groups"_a);

  m.def("block_bytes", &block_bytes, "tier"_a, "n_tokens"_a, "head_dim"_a);
  m.def("tokens_per_page", &tokens_per_page, "tier"_a, "page_bytes"_a, "head_dim"_a);
  m.def("choose_page_bytes", &choose_page_bytes, "tiers"_a, "head_dim"_a, "lo"_a = 800,
        "hi"_a = 8000);
  m.def("segment_offsets", [](const TierSpec& t, int n, int head_dim) {
    const SegmentOffsets o = segment_offsets(t, n, head_dim);
    return std::make_tuple(o.key, o.key_meta, o.value, o.value_meta, o.score, o.position, o.end);
  });

  nb::class_<Geometry>(m, "Geometry")
      .def("__init__",
           [](Geometry* g, int slots, int layers, int kv_heads, int n_pages, int tokens_high,
              int tokens_low, int table_len, int page_bytes) {
             new (g) Geometry{slots, layers, kv_heads, n_pages, tokens_high, tokens_low,
                              table_len, page_bytes};
           },
           "slots"_a, "layers"_a, "kv_heads"_a, "n_pages"_a, "tokens_high"_a, "tokens_low"_a,
           "table_len"_a, "page_bytes"_a = 0)
      .def_prop_ro("n_heads", &Geometry::n_heads);

  nb::class_<State>(m, "State")
      .def(nb::init<const Geometry&, bool>(), "geometry"_a, "allocate_pool"_a = false)
      .def("reset", &State::reset)
      .def("status", [](const State& s) { return *s.data<uint32_t>(s.status); })
      .def("page_table", [](nb::handle self) {
        State& s = nb::cast<State&>(self);
        return view<int32_t>(s.page_table, {size_t(s.geo().n_heads()), size_t(s.geo().table_len)}, self);
      })
      .def("tokens", [](nb::handle self) {
        State& s = nb::cast<State&>(self);
        return view<int32_t>(s.tokens, {size_t(s.geo().n_heads()), 2}, self);
      })
      .def("pages", [](nb::handle self) {
        State& s = nb::cast<State&>(self);
        return view<int32_t>(s.pages, {size_t(s.geo().n_heads()), 2}, self);
      })
      .def("free_ring", [](nb::handle self) {
        State& s = nb::cast<State&>(self);
        return view<int32_t>(s.free_ring, {size_t(s.geo().n_pages)}, self);
      })
      .def("ring_ptr", [](nb::handle self) {
        State& s = nb::cast<State&>(self);
        return view<uint32_t>(s.ring_ptr, {2}, self);
      })
      .def("pool", [](nb::handle self) -> nb::object {
        State& s = nb::cast<State&>(self);
        if (!s.pool) return nb::none();
        return nb::cast(view<uint8_t>(s.pool, {size_t(s.geo().n_pages), size_t(s.geo().page_bytes)}, self));
      });

  nb::class_<Inputs>(m, "Inputs")
      .def("__init__",
           [](Inputs* p, const State& s, IntArray slots, IntArray a, IntArray b) {
             new (p) Inputs(s, to_vec(slots), to_vec(a), to_vec(b));
           },
           "state"_a, "slots"_a, "a"_a, "b"_a)
      .def_prop_ro("n_active", &Inputs::n_active);

  nb::class_<Payload>(m, "Payload")
      .def("__init__",
           [](Payload* p, const State& s, const TierSpec& high, const TierSpec& low, int head_dim,
              int max_tokens) { new (p) Payload(s, high, low, head_dim, max_tokens); },
           "state"_a, "high"_a, "low"_a, "head_dim"_a, "max_tokens"_a, nb::keep_alive<1, 2>())
      .def("source", [](nb::handle self) {
        Payload& p = nb::cast<Payload&>(self);
        return view<uint8_t>(p.source, {p.source_bytes()}, self);
      });

  nb::class_<GpuManager>(m, "GpuManager")
      .def(nb::init<State&, const std::string&>(), "state"_a,
           "metallib"_a = std::string(MEMMGR_METALLIB), nb::keep_alive<1, 2>())
      .def("allocate_prompt", &GpuManager::allocate_prompt, "inputs"_a, "sync_pointers"_a = false)
      .def("compact_prompt", &GpuManager::compact_prompt, "inputs"_a, "sync_pointers"_a = false)
      .def("append_step", &GpuManager::append_step, "inputs"_a, "sync_pointers"_a = false)
      .def("free_request", &GpuManager::free_request, "inputs"_a, "sync_pointers"_a = false)
      .def("write_payload", &GpuManager::write_payload, "inputs"_a, "payload"_a)
      .def("wait", &GpuManager::wait)
      .def("status", &GpuManager::status)
      .def("clear_status", &GpuManager::clear_status)
      .def("round_trip", &GpuManager::round_trip)
      .def("check", [](GpuManager& g) {
        if (const uint32_t s = g.status()) {
          throw std::runtime_error("memory manager status flags: " + std::to_string(s));
        }
      })
      .def("debug_scan", [](GpuManager& g, UintArray v) {
        std::vector<uint32_t> in(v.data(), v.data() + v.shape(0));
        uint32_t total = 0;
        std::vector<uint32_t> out = g.debug_scan(in, &total);
        return std::make_tuple(out, total);
      });

  nb::class_<CpuManager>(m, "CpuManager")
      .def(nb::init<State&, int>(), "state"_a, "threads"_a, nb::keep_alive<1, 2>())
      .def("allocate_prompt", &CpuManager::allocate_prompt, "inputs"_a)
      .def("compact_prompt", &CpuManager::compact_prompt, "inputs"_a)
      .def("append_step", &CpuManager::append_step, "inputs"_a)
      .def("free_request", &CpuManager::free_request, "inputs"_a)
      .def("status", &CpuManager::status)
      .def("clear_status", &CpuManager::clear_status)
      .def_prop_ro("threads", &CpuManager::threads);
}
