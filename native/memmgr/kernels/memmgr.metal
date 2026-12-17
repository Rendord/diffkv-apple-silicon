// Memory-manager kernels. Every operation is plan -> scan -> apply over one set of buffer bindings:
// 0 slots, 1 a, 2 b, 3 page_table, 4 tokens, 5 pages, 6 free_ring, 7 ring_ptr, 8 status,
// 9 demand, 10 offsets, 11 op_info, 12 params, 13 pool, 14 payload source, 15 payload params.
#include <metal_stdlib>
using namespace metal;

constant uint OUT_OF_PAGES = 1u;
constant uint TABLE_OVERFLOW = 2u;
constant uint NEGATIVE_RELEASE = 4u;

constant uint MODE_ALLOCATE = 0u;
constant uint MODE_RECYCLE = 1u;
constant uint MODE_SCAN_ONLY = 2u;

struct Params {
    uint n_active;
    uint heads_per_slot;
    uint table_len;
    uint n_pages;
    uint tokens_high;
    uint tokens_low;
    uint use_host_ptr;
    uint host_start;
    uint host_end;
    uint mode;
};

static inline uint cdiv(uint a, uint b) { return (a + b - 1u) / b; }

static inline uint head_of(device const int* slots, uint i, uint hps) {
    return uint(slots[i / hps]) * hps + i % hps;
}

static inline bool flagged(device atomic_uint* status) {
    return atomic_load_explicit(status, memory_order_relaxed) != 0u;
}

static inline void raise_flag(device atomic_uint* status, uint flag) {
    atomic_fetch_or_explicit(status, flag, memory_order_relaxed);
}

kernel void noop() {}

// Exclusive prefix sum of demand over one threadgroup of 1024 threads (32 SIMD groups of 32).
// The last thread advances the ring pointer and records the ring base for the apply kernel.
kernel void scan_demand(device uint* ring_ptr [[buffer(7)]],
                        device uint* status [[buffer(8)]],
                        device const uint* demand [[buffer(9)]],
                        device uint* offsets [[buffer(10)]],
                        device uint* op_info [[buffer(11)]],
                        constant Params& p [[buffer(12)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sg_total[32];
    const uint n = p.n_active;
    const uint chunk = (n + 1023u) / 1024u;
    const uint begin = min(tid * chunk, n);
    const uint stop = min(begin + chunk, n);

    uint local = 0u;
    for (uint k = begin; k < stop; ++k) local += demand[k];
    const uint before = simd_prefix_exclusive_sum(local);
    if (lane == 31u) sg_total[sg] = before + local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) sg_total[lane] = simd_prefix_exclusive_sum(sg_total[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint run = sg_total[sg] + before;
    for (uint k = begin; k < stop; ++k) {
        offsets[k] = run;
        run += demand[k];
    }
    if (tid != 1023u) return;

    op_info[1] = run;
    if (p.mode == MODE_SCAN_ONLY || status[0] != 0u) return;
    // Counters run modulo 2·n_pages; with n_pages <= 2^30 every sum below stays inside uint32.
    const uint wrap = 2u * p.n_pages;
    const uint start = p.use_host_ptr != 0u ? p.host_start : ring_ptr[0];
    const uint end = p.use_host_ptr != 0u ? p.host_end : ring_ptr[1];
    if (p.mode == MODE_RECYCLE) {
        op_info[0] = end;
        ring_ptr[1] = (end + run) % wrap;
    } else if (run > (end + wrap - start) % wrap) {
        status[0] = status[0] | OUT_OF_PAGES;
    } else {
        op_info[0] = start;
        ring_ptr[0] = (start + run) % wrap;
    }
}

// ---- plan: one thread per active head; writes demand[i], raises flags ----

kernel void plan_allocate(device const int* lens [[buffer(1)]],
                          device atomic_uint* status [[buffer(8)]],
                          device uint* demand [[buffer(9)]],
                          constant Params& p [[buffer(12)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n_active || flagged(status)) return;
    const uint d = cdiv(uint(lens[i / p.heads_per_slot]), p.tokens_high) + 1u;
    demand[i] = d;
    if (d > p.table_len) raise_flag(status, TABLE_OVERFLOW);
}

kernel void plan_compact(device const int* slots [[buffer(0)]],
                         device const int* n_high [[buffer(1)]],
                         device const int* n_low [[buffer(2)]],
                         device const int* pages [[buffer(5)]],
                         device atomic_uint* status [[buffer(8)]],
                         device uint* demand [[buffer(9)]],
                         constant Params& p [[buffer(12)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.n_active || flagged(status)) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    const int need = int(cdiv(uint(n_high[i]), p.tokens_high) + cdiv(uint(n_low[i]), p.tokens_low));
    const int release = pages[2u * h] - need;
    if (release < 0) {
        demand[i] = 0u;
        raise_flag(status, NEGATIVE_RELEASE);
    } else {
        demand[i] = uint(release);
    }
}

kernel void plan_append(device const int* slots [[buffer(0)]],
                        device const int* n_high [[buffer(1)]],
                        device const int* n_low [[buffer(2)]],
                        device const int* pages [[buffer(5)]],
                        device atomic_uint* status [[buffer(8)]],
                        device uint* demand [[buffer(9)]],
                        constant Params& p [[buffer(12)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n_active || flagged(status)) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    const uint ph = uint(pages[2u * h]);
    const uint pl = uint(pages[2u * h + 1u]);
    const uint need_h = cdiv(uint(n_high[i]), p.tokens_high);
    const uint need_l = cdiv(uint(n_low[i]), p.tokens_low);
    const uint add_h = need_h > ph ? need_h - ph : 0u;
    const uint add_l = need_l > pl ? need_l - pl : 0u;
    demand[i] = add_h + add_l;
    if (ph + add_h + pl + add_l > p.table_len) raise_flag(status, TABLE_OVERFLOW);
}

kernel void plan_free(device const int* slots [[buffer(0)]],
                      device const int* pages [[buffer(5)]],
                      device atomic_uint* status [[buffer(8)]],
                      device uint* demand [[buffer(9)]],
                      constant Params& p [[buffer(12)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.n_active || flagged(status)) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    demand[i] = uint(pages[2u * h] + pages[2u * h + 1u]);
}

// ---- apply: read or write each head's disjoint ring slice at op_info[0] + offsets[i] ----
// op_info[0] < 2·n_pages and offsets[i] + j < n_pages, so ring indices stay below 3·n_pages.

// Grid (table_len, n_active): one thread per page-table entry.
kernel void apply_allocate(device const int* slots [[buffer(0)]],
                           device const int* lens [[buffer(1)]],
                           device int* page_table [[buffer(3)]],
                           device int* tokens [[buffer(4)]],
                           device int* pages [[buffer(5)]],
                           device const int* free_ring [[buffer(6)]],
                           device const uint* status [[buffer(8)]],
                           device const uint* demand [[buffer(9)]],
                           device const uint* offsets [[buffer(10)]],
                           device const uint* op_info [[buffer(11)]],
                           constant Params& p [[buffer(12)]],
                           uint2 pos [[thread_position_in_grid]]) {
    const uint j = pos.x;
    const uint i = pos.y;
    if (i >= p.n_active || status[0] != 0u) return;
    const uint d = demand[i];
    if (j >= d) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    page_table[h * p.table_len + j] = free_ring[(op_info[0] + offsets[i] + j) % p.n_pages];
    if (j == 0u) {
        tokens[2u * h] = lens[i / p.heads_per_slot];
        tokens[2u * h + 1u] = 0;
        pages[2u * h] = int(d);
        pages[2u * h + 1u] = 0;
    }
}

// One thread per head: recycle the surplus, then shift low pages to the row's right end. The shift
// moves every low ID right by table_len - allocated >= 0, highest first, so no unread ID is overwritten.
kernel void apply_compact(device const int* slots [[buffer(0)]],
                          device const int* n_high [[buffer(1)]],
                          device const int* n_low [[buffer(2)]],
                          device int* page_table [[buffer(3)]],
                          device int* tokens [[buffer(4)]],
                          device int* pages [[buffer(5)]],
                          device int* free_ring [[buffer(6)]],
                          device const uint* status [[buffer(8)]],
                          device const uint* demand [[buffer(9)]],
                          device const uint* offsets [[buffer(10)]],
                          device const uint* op_info [[buffer(11)]],
                          constant Params& p [[buffer(12)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n_active || status[0] != 0u) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    const uint E = p.table_len;
    device int* row = page_table + h * E;
    const uint allocated = uint(pages[2u * h]);
    const uint need_h = cdiv(uint(n_high[i]), p.tokens_high);
    const uint need_l = cdiv(uint(n_low[i]), p.tokens_low);
    const uint release = demand[i];
    const uint base = op_info[0] + offsets[i];
    for (uint j = 0u; j < release; ++j) free_ring[(base + j) % p.n_pages] = row[need_h + j];
    for (uint j = 0u; j < need_l; ++j) row[E - 1u - j] = row[allocated - 1u - j];
    const uint clear_end = min(allocated, E - need_l);
    for (uint k = need_h; k < clear_end; ++k) row[k] = -1;
    tokens[2u * h] = n_high[i];
    tokens[2u * h + 1u] = n_low[i];
    pages[2u * h] = int(need_h);
    pages[2u * h + 1u] = int(need_l);
}

kernel void apply_append(device const int* slots [[buffer(0)]],
                         device const int* n_high [[buffer(1)]],
                         device const int* n_low [[buffer(2)]],
                         device int* page_table [[buffer(3)]],
                         device int* tokens [[buffer(4)]],
                         device int* pages [[buffer(5)]],
                         device const int* free_ring [[buffer(6)]],
                         device const uint* status [[buffer(8)]],
                         device const uint* offsets [[buffer(10)]],
                         device const uint* op_info [[buffer(11)]],
                         constant Params& p [[buffer(12)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.n_active || status[0] != 0u) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    const uint E = p.table_len;
    device int* row = page_table + h * E;
    const uint ph = uint(pages[2u * h]);
    const uint pl = uint(pages[2u * h + 1u]);
    const uint need_h = cdiv(uint(n_high[i]), p.tokens_high);
    const uint need_l = cdiv(uint(n_low[i]), p.tokens_low);
    const uint add_h = need_h > ph ? need_h - ph : 0u;
    const uint add_l = need_l > pl ? need_l - pl : 0u;
    const uint base = op_info[0] + offsets[i];
    for (uint j = 0u; j < add_h; ++j) row[ph + j] = free_ring[(base + j) % p.n_pages];
    for (uint j = 0u; j < add_l; ++j) row[E - 1u - pl - j] = free_ring[(base + add_h + j) % p.n_pages];
    tokens[2u * h] = n_high[i];
    tokens[2u * h + 1u] = n_low[i];
    pages[2u * h] = int(ph + add_h);
    pages[2u * h + 1u] = int(pl + add_l);
}

kernel void apply_free(device const int* slots [[buffer(0)]],
                       device int* page_table [[buffer(3)]],
                       device int* tokens [[buffer(4)]],
                       device int* pages [[buffer(5)]],
                       device int* free_ring [[buffer(6)]],
                       device const uint* status [[buffer(8)]],
                       device const uint* offsets [[buffer(10)]],
                       device const uint* op_info [[buffer(11)]],
                       constant Params& p [[buffer(12)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.n_active || status[0] != 0u) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    const uint E = p.table_len;
    device int* row = page_table + h * E;
    const uint ph = uint(pages[2u * h]);
    const uint pl = uint(pages[2u * h + 1u]);
    const uint base = op_info[0] + offsets[i];
    for (uint j = 0u; j < ph; ++j) {
        free_ring[(base + j) % p.n_pages] = row[j];
        row[j] = -1;
    }
    for (uint j = 0u; j < pl; ++j) {
        free_ring[(base + ph + j) % p.n_pages] = row[E - 1u - j];
        row[E - 1u - j] = -1;
    }
    tokens[2u * h] = 0;
    tokens[2u * h + 1u] = 0;
    pages[2u * h] = 0;
    pages[2u * h + 1u] = 0;
}

// ---- payload: copy synthetic token records into their assigned page slots ----

// Mirrors `PayloadParams` in include/memmgr/payload.hpp.
struct PayloadParams {
    uint n_active;
    uint heads_per_slot;
    uint table_len;
    uint page_bytes;
    uint tokens_high;
    uint tokens_low;
    uint max_tokens;
    uint pad;
    uint seg_offset[12];
    uint seg_size[12];
    uint src_offset[12];
    uint record_bytes[2];
    uint src_base[2];
};

// Grid (max_tokens, n_active). Segment sizes and offsets are multiples of 4, so copies are by word.
kernel void write_payload(device const int* slots [[buffer(0)]],
                          device const int* page_table [[buffer(3)]],
                          device const int* tokens [[buffer(4)]],
                          device uint* pool [[buffer(13)]],
                          device const uint* source [[buffer(14)]],
                          constant PayloadParams& p [[buffer(15)]],
                          uint2 pos [[thread_position_in_grid]]) {
    const uint t = pos.x;
    const uint i = pos.y;
    if (i >= p.n_active || t >= p.max_tokens) return;
    const uint h = head_of(slots, i, p.heads_per_slot);
    const uint nh = uint(tokens[2u * h]);
    const uint nl = uint(tokens[2u * h + 1u]);
    device const int* row = page_table + h * p.table_len;

    uint tier, record, page_id, slot;
    if (t < nh) {
        tier = 0u;
        record = t;
        page_id = uint(row[t / p.tokens_high]);
        slot = t % p.tokens_high;
    } else if (t < nh + nl) {
        tier = 1u;
        record = t - nh;
        page_id = uint(row[p.table_len - 1u - record / p.tokens_low]);
        slot = record % p.tokens_low;
    } else {
        return;
    }

    const ulong page_base = ulong(page_id) * ulong(p.page_bytes);
    for (uint s = 0u; s < 6u; ++s) {
        const uint k = tier * 6u + s;
        const uint size = p.seg_size[k];
        const ulong dst = (page_base + p.seg_offset[k] + ulong(slot) * size) / 4ul;
        const uint src = (p.src_base[tier] + record * p.record_bytes[tier] + p.src_offset[k]) / 4u;
        for (uint w = 0u; w < size / 4u; ++w) pool[dst + w] = source[src + w];
    }
}
