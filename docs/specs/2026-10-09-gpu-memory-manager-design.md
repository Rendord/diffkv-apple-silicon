# On-GPU memory manager for DiffKV on Metal: design

**Date:** 2026-10-09
**Parent spec:** `docs/specs/2026-09-17-diffkv-metal-reproduction.md` (build step 5)
**Paper sections:** §5.2 Parallel KV Compaction, §5.3 KV Compaction Workflow, §7.3 / Fig. 13
**Reference code:** `reference/DiffKV/csrc/mem_mgt_kernels.cu`, `vllm/core/block_manager.py`,
`vllm/config.py` (page sizing), `csrc/cache_kernels.cu` (page segment offsets)

## 1. Goal

Implement DiffKV's on-GPU memory manager in Metal and answer one question the paper does not:
**what does on-GPU memory management buy on unified memory, where CPU↔GPU copies are free?**

This spec covers two pieces of a three-piece sub-project:

1. **Memory manager:** a GPU-resident unified-page pool, per-head bidirectional page tables, a
   circular free page list, and the four memory operations, coordinated by a parallel prefix sum.
2. **Benchmark:** the manager against a native multi-threaded CPU manager. This reproduces Fig. 13
   and finds where the two cross over on an M1 Max.

Out of scope here, with its own spec later: **3. Integration.** Attention reads K/V through the page
table, `cache.py` stores each token once, demotion moves tokens between pages, and the headline
memory ratio becomes measured instead of modelled.

### 1.1 Success criteria

- GPU manager, CPU manager and NumPy reference produce bit-identical state after every operation of
  seeded random operation sequences.
- All invariants in §7.2 hold after every operation.
- Benchmark results in `results/memmgr-bench.jsonl` covering both model shapes, all batch sizes and
  all variants, plus a summary that states the crossover batch size per model shape, or states that
  there is none in range.

## 2. Approach

Each operation is a three-kernel pipeline (**plan → scan → apply**) encoded in its own command
buffer. The free-ring pointers stay on the GPU, so a chain of operations needs no CPU readback.

Rejected alternatives:

- **Mirror the reference exactly:** ring pointers on the CPU, read back after every operation
  (`free_block_pos[-1].item()`). This builds a CPU↔GPU round trip into every operation, which is
  exactly the cost unified memory does not remove. It is kept as a mode (`sync_pointers`) so the
  benchmark can measure that round trip.
- **Single-pass decoupled look-back scan across threadgroups.** Metal gives no forward-progress
  guarantee across threadgroups, so the look-back spin-wait can deadlock, and MSL device atomics
  only support `memory_order_relaxed`. At ≤65,536 elements, one threadgroup scans in time comparable
  to a kernel launch, so there is nothing to gain. Kept as an optional experiment (§9).

## 3. Architecture

```
native/memmgr/
  CMakeLists.txt          MLX's bundled metal-cpp (site-packages/mlx/include/metal_cpp) + nanobind
  kernels/memmgr.metal    plan / scan / apply / payload kernels
  include/layout.hpp      unified-page layout: pure arithmetic
  include/state.hpp       GPU-resident structures (shared MTLBuffers)
  src/gpu_manager.cpp     encodes each operation as plan → scan → apply in its own command buffer
  src/cpu_manager.cpp     the same operations on the same buffers, persistent thread pool
  src/bindings.cpp        nanobind → Python module `diffkv_memmgr`
  bench/bench.cpp         benchmark executable; no Python in the timed path
```

The NumPy reference lives in `src/diffkv_ref/memmgr.py` (array-form versions of the four
operations, acting on the same state layout) and `src/diffkv_ref/paged_layout.py` (the page-layout
port). Tests: `tests/test_memmgr_ref.py`, `tests/test_paged_layout.py`, `tests/test_memmgr_native.py`
and `tests/test_memmgr_equivalence.py`.

Setup dependency: `nanobind` is not installed. Install it from PyPI (allowlisted) with
`uv pip install --python .venv/bin/python nanobind`.

| Unit | Does | Depends on |
| --- | --- | --- |
| layout | tokens per page, segment offsets, page-size search | nothing |
| state | allocates and owns the buffers | layout, Metal device |
| GPU manager | the four operations as kernel pipelines | state, kernels |
| CPU manager | the four operations on the CPU | state |
| payload writer | copies synthetic tokens into the assigned slots | state, layout |
| benchmark | sweeps, timing, results output | both managers, payload writer |

The CPU and GPU managers operate on the **same shared-storage buffers**. Both start from identical
state, and the comparison isolates who does the work, not where the data lives.

## 4. Data structures

### 4.1 Indexing

Every (request slot, layer, KV head) is one **head instance**:

```
h = (slot · L + layer) · H + kv_head        N = S · L · H
```

All per-head structures are flat arrays indexed by `h`. At batch 256: Qwen2.5-1.5B (L=28, H=2) gives
N = 14,336; Llama-3-8B (L=32, H=8) gives N = 65,536.

### 4.2 Buffers

All buffers use `MTLStorageModeShared`.

| Buffer | Type, shape | Contents |
| --- | --- | --- |
| `pool` | `uint8 [n_pages × page_bytes]` | unified pages |
| `page_table` | `int32 [N × E]` | bidirectional. High-precision page IDs fill from index 0 up, low-precision from `E−1` down. `E = ceil(max_seq / TH) + 2` |
| `tokens` | `int32 [N × 2]` | (high, low) token counts |
| `pages` | `int32 [N × 2]` | (high, low) page counts |
| `free_ring` | `int32 [n_pages]` | page IDs, initialised `0 … n_pages−1` |
| `ring_ptr` | `uint32 [2]` | `start = 0`, `end = n_pages` initially. Counters modulo `2·n_pages`, indexed `% n_pages`. The free region is `[start, end)`, so free pages = `(end − start) mod 2·n_pages`, and full (`n_pages`) and empty (`0`) are never ambiguous. With `n_pages ≤ 2³⁰` every intermediate sum fits in `uint32` |
| `demand` | `uint32 [N]` | scratch: per-head pages allocated or released by the current operation |
| `offsets` | `uint32 [N]` | scratch: exclusive prefix sum of `demand` |
| `op_info` | `uint32 [2]` | scratch: ring base and total for the current operation |
| `status` | `uint32 [1]` | sticky error flags (§6) |

`TH` and `TL` are tokens per high- and low-precision page.

`pool` is allocated only when the payload is exercised. At Llama-3-8B shape, batch 256, the conservative prompt allocation needs ~15 GB, so the payload sweep is capped at an 8 GiB pool and the bookkeeping sweep allocates no pool.

Per-page reference counts are omitted. The reference uses them only for sharing pages between
forked requests, which this design does not support. The ownership invariant in §7.2 covers the
safety they would provide.

### 4.3 Unified-page layout

The segment order and alignment follow the reference's compile-time offsets in `csrc/cache_kernels.cu`:

```
[ K codes ][ K meta ] →128B→ [ V codes ][ V meta ][ scores ][ positions ]
 each segment rounded up to 32 bytes; the value base aligned to 128 bytes
```

- K/V metadata: one FP16 scale and zero point per quantization group, 4 bytes per group.
- Score (FP32) and position (int32): 8 bytes per token.
- The value codes are padded to the value vector size along the token axis, as in the reference.
- Constants from the reference config defaults (`vllm/config.py`): `memory_align_bytes = 32`,
  `memory_align_bytes_kv = 128`, `key_vec_size = 4`, `value_vec_size = 2`, 16-bit packs
  (`vec_bytes = 2`).
- Codes are packed into 16-bit words, as in the reference, so bit-widths must divide 16.

Tokens per page for a tier is the largest token count whose padded layout fits in `page_bytes`.
This is a port of the reference's `_block_tokens_from_bytes`.

### 4.4 Page size

Port of the reference's `compute_cache_block_size`: for every page size from 800 to 8000 bytes in
32-byte steps, compute each configured tier's wasted fraction. Choose the size that minimises the
worst tier's waste, and among ties take the smallest. The configured tiers default to K8V4 (groups
1, 2) and K4V2 (groups 2, 4), plus K8V2, the low tier that works at 1.5B (parent spec §7.3).

## 5. Operations

Every operation is three dispatches in one command buffer, in one serial compute encoder, so each
dispatch sees the previous one's device-memory writes:

- **plan**, one thread per head: compute demand `d[h]`, the pages this head allocates or releases.
- **scan**, one threadgroup of 1024 threads:
  1. Each thread serially sums a chunk of `ceil(N/1024)` demands.
  2. `simd_prefix_exclusive_sum` within each SIMD group.
  3. A second scan over the 32 SIMD-group totals in threadgroup memory.
  4. Write the exclusive offsets `off[h]` and the total `T`.
  5. The last thread advances `start` (allocation) or `end` (recycling) by `T`, modulo `2·n_pages`.
     An allocation first checks `T ≤ free pages`, and if that fails sets `OUT_OF_PAGES` and leaves
     the pointer unchanged.
- **apply**, wide: each head reads its pages from, or writes them into, its own slice of the ring
  starting at `start + off[h]` (allocation) or `end + off[h]` (recycling).

| Operation | plan: `d[h]` = | apply |
| --- | --- | --- |
| `allocate_prompt(slots, len)` | `ceil(len / TH) + 1` | grid (head × E): `page_table[h, j] = free_ring[(start + off[h] + j) % n_pages]` for `j < d[h]`; `tokens[h] = (len, 0)`; `pages[h] = (d[h], 0)` |
| `compact_prompt(slots, nh[h], nl[h])` | `pages_high[h] − ceil(nh/TH) − ceil(nl/TL)` | one thread per head. Keep the first `ceil(nh/TH)` entries as high. Write the `d[h]` entries immediately after them to the ring. Move the last `ceil(nl/TL)` allocated entries to the right end of the row as low. Clear the rest. Set the counts |
| `append_step(slots, nh′[h], nl′[h])` | `max(ceil(nh′/TH) − pages_high, 0) + max(ceil(nl′/TL) − pages_low, 0)`; usually 0 or 1 per tier, more after a large demotion | new IDs go to the next left (high) or right (low) slots of the row. Set the counts. Nothing is recycled, as in paper §5.3 |
| `free_request(slots)` | `pages_high[h] + pages_low[h]` | write every owned ID to the ring; zero the counts and row |

**The +1 reserve is sufficient.** `TL ≥ TH` and `ceil(a) + ceil(b) ≤ ceil(a + b) + 1`, so
`ceil(nh/TH) + ceil(nl/TL) ≤ ceil((nh + nl)/TH) + 1 ≤ allocated`. Compaction therefore never needs
more pages than `allocate_prompt` handed out.

**`compact_prompt` is serial within a head.** The low pages' destination `[E − ceil(nl/TL), E)` can
overlap their source. Each entry moves right by `E − allocated ≥ 0`, and the copy runs from the
highest index down, so no entry is overwritten before it is read. A row has at most ~60 entries at
prompt length 1024.

**Ring order.** Within a head's slice of the ring, `append_step` takes high pages first, then low.
`free_request` returns high pages in row order, then low pages from `E − 1` downward.
`compact_prompt` returns released pages in row order.

**Host preconditions.** These are the caller's responsibility and are not flagged on the GPU:
`allocate_prompt` only on empty slots; `compact_prompt` once per prompt, before any `append_step`.
Duplicate slots within one operation are rejected by `Inputs`.

**Payload writer.** A separate kernel with grid (head × token). It copies synthetic token data to
page `page_table[h, t / T_tier]`, slot `t % T_tier`, filling all six segments. It is dispatched and
timed separately from bookkeeping. Within a segment, tokens are stored token-major. The reference's vectorised layout within a segment is deferred to integration.

**`sync_pointers`** (per operation call):

- `false` (default): the scan reads and advances `ring_ptr` in its GPU buffer. Each operation
  commits its own command buffer and the host never waits, so operations queue back to back on the
  command queue.
- `true`: the host commits, calls `waitUntilCompleted`, reads `ring_ptr` back, and passes the
  pointers to the next operation as kernel constants. This replicates the reference's per-operation
  readback.

## 6. Error handling

Errors are sticky flags in `status`, and every operation is all or nothing.

| Flag | Set by | Condition |
| --- | --- | --- |
| `OUT_OF_PAGES` | scan | allocation total exceeds free pages; pointer not advanced |
| `TABLE_OVERFLOW` | plan | a head's high + low pages would exceed `E` |
| `NEGATIVE_RELEASE` | plan | compaction demand < 0, i.e. the +1 reserve was violated |

- plan kernels set flags with a relaxed atomic OR. The scan raises `OUT_OF_PAGES` only if no plan
  flag was raised.
- Every apply kernel returns immediately if `status ≠ 0`, so a failed operation leaves all state
  byte-identical to before the call.
- If `status` is non-zero when an operation starts, plan, scan and apply all do nothing: no new
  flags and no pointer movement.
- Errors surface through `status()` and, in Python, `check()`, which raises on non-zero. Synced
  operations do not raise automatically. Flags persist until `clear_status()`.
- The host checks shapes and buffer sizes before encoding. Value-level checks happen on the GPU
  through the flags.

## 7. Testing

### 7.1 Equivalence

pytest through `diffkv_memmgr`, in four files:

- `tests/test_memmgr_ref.py` — NumPy reference only: operation semantics, error flags, ring wrap,
  invariant checker.
- `tests/test_paged_layout.py` — layout port only: page size, tokens per page, segment offsets.
- `tests/test_memmgr_native.py` — native module against the reference: layout, fresh state, scan,
  per-operation GPU and CPU equivalence, payload.
- `tests/test_memmgr_equivalence.py` — random and adversarial operation sequences through the GPU
  (sync and async), CPU and NumPy implementations.

Where the native tests compare implementations, they require bit-identical `page_table`, `tokens`,
`pages`, `free_ring`, `ring_ptr` and `status`.

| Test | Checks |
| --- | --- |
| layout | tokens per page and segment offsets match a Python port of the reference's `_block_bytes_from_tokens`, for every configured tier; golden offsets; segments aligned and in page order |
| page size | the search matches the reference algorithm |
| scan alone | equals `np.cumsum` for N ∈ {1, 31, 32, 33, 1023, 1024, 1025, 65,536} |
| per-operation | GPU (sync and async) and CPU (1, 8, 10 threads) allocate, compact, append and free match the reference |
| random sequences | seeded sequences of the four operations over small shapes, compared after every operation; a large sequence spans threadgroups |
| async chain | a chain with no host waits matches the reference |
| +1 reserve | random (len, nh, nl) never sets `NEGATIVE_RELEASE` |
| errors | `OUT_OF_PAGES`, `TABLE_OVERFLOW` and negative-release flags leave state byte-identical; a flagged state ignores later operations |
| wraparound | a small pool, so the ring pointers wrap many times, including at twice the pool |
| payload | tokens read back through the page table in NumPy equal the synthetic input |

### 7.2 Invariants (asserted after every operation)

- Every page ID is either in the ring's free region or owned by exactly one head, never both and
  never neither.
- In each row, the high region `[0, pages_high)` and the low region `[E − pages_low, E)` do not
  overlap.
- `pages_high = ceil(tokens_high / TH)` and `pages_low = ceil(tokens_low / TL)` after compaction.
  During generation, pages ≥ that minimum.

## 8. Benchmark

- **Model shapes:** Qwen2.5-1.5B (L=28, H=2), and Llama-3-8B (L=32, H=8) for comparison with Fig. 13.
- **Sweep:** prompt length 1024; batch ∈ {1, 2, 4, …, 256}.
- **Synthetic tiers:** seeded. Per head, kept fraction ~ U(0.2, 0.8) and high share of kept
  ~ U(0.3, 0.9), both configurable. Bookkeeping cost is dominated by N, not by the distribution.
- **Timed phases:**
  - prompt: `allocate_prompt` + `compact_prompt`
  - generation: `append_step`, mean over 64 steps with synthetic per-step tier changes
  - `free_request`
  - payload writes, reported in GB/s and kept separate from bookkeeping
- **Variants:** GPU; GPU + `sync_pointers`; CPU with 1, 8 and 10 threads (M1 Max: 8 performance +
  2 efficiency cores).
- **CPU baseline:**
  - the same operations on the same buffers through `contents()`
  - plan and apply run in parallel across heads on a persistent pool created outside the timed
    region; the scan is serial
  - built with `-O3`
  - timing includes `waitUntilCompleted` on the GPU work that produced its inputs
- **Timing units:** one sample is one phase on a freshly reset state. Prompt is `allocate_prompt` +
  `compact_prompt`; free is a single `free_request`; generation is the 64-step phase total divided
  by 64. The `gpu` variant commits the phase's operations back to back and waits once at the end;
  `gpu-sync` waits and reads back the pointers around every operation. Kernel time is the sum of
  `GPUEndTime − GPUStartTime` over the phase's command buffers (divided by 64 for generation), so
  idle gaps between them are not counted.
- **Input origin:** `allocate_prompt` and `free_request` inputs come from the scheduler, while
  `compact_prompt` and `append_step` inputs come from attention, so only the latter are preceded by
  a round trip in the CPU variant.
- **Crossover:** the `gpu` variant's kernel time against the best CPU variant's wall time. In a
  decode pipeline the management kernels queue behind model kernels with no host wait, so their
  cost is GPU execution time; the `gpu` wall-clock figure includes one host wait per timed phase.
- **Pool:** the bookkeeping sweep allocates no pool. The payload sweep runs only where the pool
  fits in 8 GiB, since the conservative prompt allocation at Llama-3-8B batch 256 needs ~15 GB.
- **Statistics:** 10 warmup iterations discarded, 100 timed; report median and p90.
- **Share of a full step (Fig. 13b):** batch 1 only, against the measured MLX decode-step time for
  Qwen2.5-1.5B. There is no batched model step in this project, so larger batches are not
  extrapolated.
- **Output:** `results/memmgr-bench.jsonl`, one row per (shape, batch, phase, variant), plus
  `results/memmgr-bench.md` stating the crossover batch size per shape.

## 9. Follow-ups

- **Integration (piece 3):** its own spec. Attention reads through `page_table`, `cache.py` stores
  each token once, demotion moves tokens, and the headline becomes measured. The page layout packs
  codes into 16-bit words while `src/diffkv_metal/quantize.py` packs into 32-bit words; integration
  must reconcile the two.
- **Decoupled look-back scan (optional):** a single-pass multi-threadgroup scan, benchmarked against
  §5's single-threadgroup scan, documenting the forward-progress and memory-ordering hazards on
  Metal. A learning experiment; the manager must not depend on it.
