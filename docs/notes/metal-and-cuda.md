# Metal and CUDA, learned by building this

Notes from writing the DiffKV KV-cache kernels on an M1 Max. Everything here is grounded in code in
this repo and numbers measured on this machine — `applegpu_g13s`, 32 GPU cores, 64 GB unified.

---

## 1. The execution model, and the CUDA words for it

Both APIs express the same hardware idea in different vocabulary. Learn the mapping once and CUDA
material becomes readable as Metal material.

| concept | CUDA | Metal | what it is |
| --- | --- | --- | --- |
| whole launch | grid | grid | all threads in one dispatch |
| scheduling unit | thread block | threadgroup | threads that can share memory and synchronize |
| lockstep bundle | **warp** (32) | **SIMD group** (32 on Apple) | threads executing one instruction together |
| fast shared scratch | `__shared__` | `threadgroup` | per-threadgroup memory |
| per-thread | register | register | private |
| kernel qualifier | `__global__` | `kernel` | entry point |
| thread id | `threadIdx`/`blockIdx` | `thread_position_in_grid` | position |

Measured on this machine (`scripts/`-style probe via `mx.fast.metal_kernel`):

```
threadgroup=32    simd_width=32  simdgroups_per_threadgroup=1
threadgroup=256   simd_width=32  simdgroups_per_threadgroup=8
threadgroup=1024  simd_width=32  simdgroups_per_threadgroup=32
```

SIMD width is 32, same as an NVIDIA warp. Max threadgroup is 1024 threads. This is why CUDA
intuitions about warp-level behaviour port over almost unchanged.

**Divergence.** Because a SIMD group runs one instruction at a time, an `if` where some lanes go one
way and some the other causes *both* branches to execute with the inactive lanes masked off. A
`continue` inside a loop doesn't save time unless all 32 lanes agree. Our value kernel has:

```metal
float p = probs[qh * n_tokens + t];
if (p == 0.0f) { continue; }
```

That only helps when a whole SIMD group hits zeros together. Since threads here vary over the
*feature* dimension and `t` is the loop variable, all lanes see the same `p` — so the branch is
uniform and the skip is real. That was luck as much as design, and it's the kind of thing worth
checking rather than assuming.

---

## 2. The mistake that taught me the most: 12 threads on a 32-core GPU

First working attention kernel, `src/diffkv_metal/attention.py`:

```python
grid=(n_q_heads, 1, 1),          # 12
threadgroup=(min(n_q_heads, 256), 1, 1),
```

One thread per query head. Twelve threads total. Each one looped over all 1024 tokens and all 128
features — so the *work* was there, but it was serialized into twelve lanes of a machine that wants
tens of thousands.

An M1 Max has 32 GPU cores. Occupancy needs enough concurrent threads to hide memory latency: while
one SIMD group waits on a load, the scheduler runs another. With 12 threads there is nothing to
switch to, so every memory access stalls the pipeline with no other work available.

The fix in `fast_attention.py` was to decompose rather than optimize in place:

| stage | grid | threads |
| --- | --- | --- |
| `logits` | `(n_tokens, n_q_heads)` | 1024 × 12 = **12,288** |
| softmax | MLX ops | — |
| `weighted_values` | `(head_dim, n_q_heads)` | 128 × 12 = **1,536** |

**3.8 → 7.4 tok/s.** Only 2×, which is itself informative: the remaining bottleneck is *how* each
thread reads memory, not how many there are. See §4.

**Rule of thumb:** parallelize over whatever dimension is largest. Heads are tens. Tokens are
thousands. Grid over `(head, token)` or `(head, feature)`, never over heads alone.

---

## 3. Bit packing: what the kernel is actually doing

DiffKV stores keys at 8 or 4 bits and values at 4 or 2. GPUs have no 4-bit type, so codes are packed
into `uint32` and extracted with shifts and masks.

```metal
const uint per_word = 32u / bits;      // 4-bit -> 8 codes per word
const uint mask = (1u << bits) - 1u;   // 4-bit -> 0xF

uint word = k_codes[base + j / per_word];
uint code = (word >> (bits * (j % per_word))) & mask;
```

Packing is the inverse:

```metal
acc |= uint(q) << (bits * k);
```

Two constraints fall out, both enforced in `quantize_pack`:

- **`bits` must divide 32.** Otherwise codes straddle word boundaries and extraction needs two loads
  plus a shift-merge. This is why 3-bit is rejected — and why `K8V3` failed when I tried it in the
  ablation sweep.
- **Group size must be a multiple of `per_word`.** Otherwise one packed word spans two quantization
  groups with different scales, and a single shift-and-mask can't reconstruct it.

The reference CUDA packs into `uint16_t` instead of `uint32_t` (`16 / BITS` per pack). Same idea,
smaller granule, which gives finer control over segment alignment.

### Dequantization is a fused multiply-add

```metal
float val = float(code) * scale + zero;
```

Asymmetric affine quantization: `scale = (max - min) / (2^bits - 1)`, `zero = min`. One FMA per
element. The arithmetic is free; the cost is entirely in fetching `code`, `scale` and `zero`.

That's the central insight of KV-cache quantization as a *systems* technique: decode is
memory-bandwidth bound, so trading a few ALU ops for 4× less memory traffic is pure win. The
compression isn't just saving RAM, it's saving bandwidth.

---

## 4. Memory coalescing — where our kernel is still slow

This is the concept that separates a working kernel from a fast one, and where our implementation
still loses to the reference.

When a SIMD group issues a load, the hardware services it in transactions of a fixed width. If the
32 lanes read 32 *adjacent* addresses, that's one transaction — **coalesced**. If they read 32
addresses scattered far apart, that's up to 32 transactions, and you get a fraction of peak
bandwidth.

**What our logits kernel does.** Thread `(t, qh)` handles token `t`:

```metal
uint base = (kv * n_tokens + t) * words;   // words = 32 for 8-bit, head_dim 128
for (uint j = 0; j < dim; ++j) {
    uint word = k_codes[base + j / per_word];
```

Adjacent threads differ in `t`, so their `base` values are `words` apart — 32 `uint32` = **128 bytes
apart**. At any instant the 32 lanes are reading addresses strided by 128 bytes. That is a gather,
not a coalesced load. Each thread reads sequentially *on its own*, which prefetchers like, but the
SIMD group as a whole is wasting most of every transaction.

**What the reference does.** From `cache_kernels.cu`, the key layout inside a page:

```
[NUM_PACKS / K_VEC_SIZE / THREAD_GROUP_SIZE_K,   // which chunk of the feature dim
 NUM_TOKENS_PER_PAGE,                            // token
 THREAD_GROUP_SIZE_K,                            // which thread in the group
 K_VEC_SIZE]                                     // contiguous packs per thread
```

and the index:

```cuda
idx = idx_0 * NUM_TOKENS_PER_PAGE * THREAD_GROUP_SIZE_K * K_VEC_SIZE
    + idx_1 * THREAD_GROUP_SIZE_K * K_VEC_SIZE     // token
    + idx_2 * K_VEC_SIZE                           // thread-group offset
    + idx_3;                                       // within-vector
```

The trick is that `idx_2` — *which thread* — is the second-fastest-varying index. So for one token,
the threads cooperating on it read a **contiguous** span of `K_VEC_SIZE * THREAD_GROUP_SIZE_K`
elements. A group of threads handles one token together instead of one thread per token, and the
loads coalesce.

The paper states the consequence without the reasoning: a naive `[F, N_tokens]` or `[N_tokens, F]`
layout "produces strided access." Our layout is exactly the naive one.

**Values get a different treatment**, and the paper explains why: value processing reduces over the
feature dimension, so vectorizing there would force each thread to hold a long accumulator and blow
up register pressure. They vectorize on the *token* dimension instead:
`[F/V_group, N_tokens/V_vec, V_group, V_vec]`.

This is the single biggest remaining gap between our kernels and theirs, and the reason we sit at
~7 tok/s against a 77 tok/s FP16 baseline.

---

## 5. Unified memory changes what "saving memory" means

On a discrete NVIDIA card, host and device memory are separate. `cudaMemcpy` is an explicit transfer
over PCIe, and freeing VRAM is observable.

On Apple Silicon, CPU and GPU share one physical pool. `mx.array` is visible to both without a copy.
Consequences that bit us:

- **There is no VRAM number to watch.** "Memory saved" has to mean *measured allocated cache bytes*,
  which is why `diffkv_ref/pages.py` exists at all rather than reading a device counter.
- **Zero-copy is not zero-cost.** Reading an MLX array from NumPy still forces evaluation and
  synchronization. Which leads to the next trap.

---

## 6. The host-sync trap, and why lazy evaluation hides it

MLX is lazy: operations build a graph, and nothing runs until `mx.eval()` or a host read forces it.

Our first cache accumulated importance scores like this, per layer, per generated token:

```python
probs = (np.array(s_h) + np.array(s_l)) / denom   # np.array() forces a sync
```

28 layers × one sync each × every token. Each `np.array()` drains the GPU pipeline and waits. The
GPU sat idle between layers.

The fix was to keep the accumulator as an MLX array and only materialize when the tiering logic
actually needs a number:

```python
per_kv = mx.max(probs.reshape(self.n_kv_heads, group, -1), axis=1)
self._score_sum_gpu = self._score_sum_gpu + per_kv   # stays on device
```

Same arithmetic; roughly half the wall clock. **Rule: a `np.array(...)` or `float(...)` on a device
array inside a per-token loop is a bug until proven otherwise.**

The same trap exists in CUDA (`cudaDeviceSynchronize`, or any `cudaMemcpy` D2H), but CUDA is eager
so the sync point is where you wrote it. With a lazy framework the sync happens wherever the *read*
is, which can be far from where you think the work is.

Corollary for benchmarking: an unsynchronized timer measures graph construction, not execution.
Always `mx.eval()` before stopping the clock.

---

## 7. Online softmax — and why we stopped using it

The mixed-precision cache splits tokens across two tiers with different bit-widths, so they can't be
read by one kernel. The first design borrowed flash-attention's trick: compute each tier
independently as an **unnormalized partial**, then merge.

Each tier returns `(out, m, l)` where `m` is the max logit and `l = Σ exp(logit - m)`. Merging:

```python
m = maximum(m_a, m_b)
out = (out_a * exp(m_a - m) + out_b * exp(m_b - m)) / (l_a * exp(m_a - m) + l_b * exp(m_b - m))
```

Rescaling both sides onto a shared maximum is what keeps the exponentials from overflowing. This is
the same mechanism flash attention uses to stream over key blocks without materializing the full
score matrix — worth understanding on its own, and `attention.py` keeps a working implementation.

We abandoned it because splitting the softmax *out* of the kernel was simpler and strictly better:

```python
joint = mx.concatenate([logits_high, logits_low], axis=1)   # one softmax over both tiers
```

Both tiers normalize together, so the result is exact by construction rather than by rescaling. It
also hands us the attention probabilities for free — which the importance scorer needs, and which a
fused kernel would have made us recompute.

The tradeoff: the joint logits array is materialized in memory. At 1024 tokens that's trivial. At
128k it would not be, and the partial-merge design would be the right one again. Flash attention
exists because that regime is the one that matters at scale.

---

## 8. What `mx.fast.metal_kernel` actually does

You write the *body*; MLX generates the signature from `input_names` and `output_names`:

```python
kernel = mx.fast.metal_kernel(
    name="diffkv_logits",
    input_names=["q", "k_codes", "k_scale", "k_zero", "valid", "qscale"],
    output_names=["logits"],
    source=_LOGITS_SOURCE,     # body only, no `kernel void ...`
)
```

Things learned the hard way:

- Each input `x` also exposes **`x_shape`** in the kernel. That's how the kernels read `n_tokens`
  without it being passed explicitly.
- **`template` values must be `int`, `bool`, or `mx.Dtype`** — not `float`. Passing the attention
  scale as a template parameter fails with `Invalid template argument`; it has to go in as a
  one-element array (`qscale[0]`).
- Template parameters are compile-time constants, so `const uint bits = BITS;` lets the compiler
  unroll loops and fold `32u / bits`. Each distinct combination triggers a separate compile, cached
  after the first call — which is why the first invocation of each config is slow.
- Outputs are *uninitialized*. Write every element or use `init_value`.

For learning Metal proper, the toolchain works standalone and needs none of this:

```bash
xcrun -sdk macosx metal -c kernel.metal -o kernel.air
xcrun -sdk macosx metallib kernel.air -o kernel.metallib
```

---

## 9. Transferable rules

1. **Grid over the biggest dimension.** Tens of threads is a bug regardless of how much work each
   one does.
2. **Layout is a performance decision, not a storage one.** Which index varies fastest determines
   whether loads coalesce. Decide it before writing the kernel; changing it later means rewriting.
3. **A `bits` that doesn't divide the word size costs a second load.** Sub-byte formats want power
   of two.
4. **Quantization is bandwidth optimization.** The dequantize FMA is free; the win is fetching 4×
   fewer bytes. On a memory-bound workload like decode, that is the whole game.
5. **Never sync in a per-token loop.** Keep state on device; materialize only when control flow
   genuinely needs a value.
6. **Write the reference implementation first.** Every kernel here is checked against NumPy to
   `<1e-5`. That test is what let us prove a catastrophic quality result was the *algorithm* and not
   our code — the single most valuable thing the tests did.
7. **Read the reference implementation, not just the paper.** The paper said "each key and value
   vector independently." The code said `quant_groups = [1, 2, 2, 4]`. We were wrong for two days
   because prose describes the common case and code carries the configuration.
