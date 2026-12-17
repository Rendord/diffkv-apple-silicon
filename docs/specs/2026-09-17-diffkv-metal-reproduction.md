# DiffKV on Metal — design spec

**Date:** 2026-09-17
**Paper:** DiffKV: Differentiated Memory Management for Large Language Models with Parallel KV
Compaction — Zhang, Hu, Zhao, Lui, Chen. SOSP 2025. arXiv:2412.03131v3.
**Reference impl:** github.com/zyqCSL/DiffKV (4.5K lines CUDA/C++, 9K lines Python, vLLM fork)
**Local copy of paper:** `docs/reference/diffkv-paper-v3.txt`

Status: written from the paper only. The reference CUDA has deliberately not been read yet — it gets
read after our kernels run, as a correctness check.

## 1. What the paper actually does

Three axes of differentiation, plus a memory manager that keeps the resulting irregularity from
eating the savings.

### 1.1 Keys vs values (§3.1)

Keys get more bits than values. Two precision configurations:

| Level | Keys | Values |
| --- | --- | --- |
| High | 8-bit | 4-bit |
| Low | 4-bit | 2-bit |

Written `K8V4` and `K4V2`. Rationale: a key enters the shared softmax denominator and so perturbs
every token's score, while a value vector only scales its own contribution to the output. Measured
on Llama3-8B over 1,000 Wikitext articles, attention scores span **seven orders of magnitude** and
value norms span **at most two** — so key error is the more dangerous error.

Ablations that pin this down, and that we should reproduce as our sanity check:

- `K8V4` matches FP16 on GSM8K and HumanEval+.
- `K4V8` (the mirror) collapses — Qwen2.5-7B drops to near zero.
- `K4V2` holds >65% of FP16 on Llama3-8B/70B; `K2V4` (mirror) near zero.
- `K4V1` collapses. **2 bits is the floor for values.**

Quantization is standard asymmetric affine (scale + zero point from min/max), applied per vector —
i.e. per token per head. Metadata is kept at FP16.

### 1.2 Token importance (§3.2)

Token *i*'s significance is the **mean of the attention scores it receives from all later tokens**.
Under GQA, scores from query heads sharing a KV head are combined by **maximum**, not mean.

Compare against the theoretical uniform-attention average `1/i`, scaled by two calibrated constants:

```
score >= α_h / i            -> high precision (K8V4)
α_l / i <= score < α_h / i  -> low precision  (K4V2)
score <  α_l / i            -> pruned
```

Dividing by sequence position makes the policy length-adaptive on its own: short sequences retain
proportionally more. The most recent **W = 64** tokens are always high precision, so nothing is
compressed before its scores have accumulated.

**Generation phase (Algorithm 1).** Each step, one token ages out of the recent window and becomes
candidate `t_c`, placed into the high or low section. Then the lowest-scoring token `t_v` already in
that section is re-examined and may be demoted `K8V4 → K4V2`, or pruned. Eviction is a gradual
demotion path, not a single cliff.

**Calibration.** α thresholds are fit offline on the **MATH training split**. α_h swept over integers
[1,5]; α_l over five evenly spaced values in [0, 0.1]. Published values:

| Model | α_h | α_l |
| --- | --- | --- |
| Llama3-8B | 1 | 0.02 |
| Qwen2.5-7B | low precision disabled | 0.04 |
| Qwen2.5-32B / QwQ-32B | 3 | 0 |

We must calibrate our own — these are model-specific and none of them is a 1B model.

### 1.3 Per-head dynamic sparsity (§3.3)

The count of tokens needed to retain 95% of attention mass varies across layers, across KV heads
within a layer, and across requests for the same head. So each head sizes its own memory rather than
receiving a fixed budget. Note α_h/α_l are still **shared across heads** — per-head tuning is named
as future work, so we inherit that simplification for free.

### 1.4 Memory management (§4)

**Unified pages.** Memory is split into equal-size pages; each page is fixed to one precision at
allocation. Six segments per page: quantized keys, key metadata, quantized values, value metadata,
token scores, positions. Tokens per page varies with precision — worked example has 2 tokens on a
high-precision page, 4 on a low-precision one. Co-locating everything kills scattered lookups during
attention.

**Circular free page list.** One GPU-resident list of page IDs, start pointer allocates, end pointer
recycles, both wrap. Free and used pages each stay contiguous — that contiguity is precisely what
makes a parallel prefix sum usable for compaction. Each head owns a disjoint offset region.

**Bidirectional page table.** One table per head, not two: high-precision page IDs grow from the
left, low-precision from the right. Entry length is `max_seq_len / tokens_per_high_precision_page`,
which is safe because low-precision pages always hold more. Cheap — 32 MB of page tables for
Llama3-8B at batch 128, against 1 GB of KV cache for a *single* request.

**Compaction.** Prompt phase over-allocates assuming all-high-precision, each head then computes its
real need, and a prefix-sum coordination step reclaims the surplus in parallel. Generation phase adds
at most one page per head per step and recycles nothing until the request finishes.

**Attention kernel layouts** — non-obvious and worth copying:
- Keys: `[F/(K_vec·K_group), N_tokens, K_group, K_vec]`
- Values: `[F/V_group, N_tokens/V_vec, V_group, V_vec]` — vectorization sits on the *token*
  dimension, because value processing reduces over the feature dimension and doing it the other way
  blows up register pressure.
- One thread block per head per sequence; warps walk high-precision pages before low-precision ones,
  for load balance.

### 1.5 Headline results

Compression 2.7×–5.7×, throughput 1.9×–5.4×. Non-thinking models land at 19.3%–36.7% of FP16 KV
memory for an average accuracy loss of 0.3%. Evaluated on L40 48GB.

## 2. What we are building

MLX hosts Qwen2.5-1.5B (head_dim 128); we replace the KV cache path with Metal kernels written as
`mx.fast.metal_kernel`. Headline claim is **KV bytes per token vs FP16 at matched quality**, with
perplexity and a task score as the required supporting evidence.

### 2.1 In scope

1. **Quantize + pack kernel.** Asymmetric affine quantize to K8V4 / K4V2, packed into the unified
   page layout with FP16 scales and zero points.
2. **Packed-cache attention kernel.** Dequantize-on-the-fly attention reading the six-segment page
   layout, walking high- then low-precision pages, using the paper's key/value tensor layouts.
3. **Importance scoring + demotion.** Mean-of-later-scores with GQA max-combining, the `α/i`
   thresholds, the W=64 recent window, and the Algorithm 1 demotion path.
4. **Bidirectional page table + circular free list.** Required — without real paged allocation the
   memory number is a spreadsheet estimate, not a measurement.
5. **Compaction, correct but not necessarily parallel.** See below.
6. **Threshold calibration** on a MATH-train-equivalent split.

### 2.2 Out of scope, and why

- **Parallel prefix-sum compaction.** This is the paper's *throughput* contribution. Our headline is
  memory, and the memory result depends only on compaction *happening*, not on it being fast. We
  implement compaction correctly — possibly serially on the GPU or with a simple scan — and report
  the memory number honestly. We do **not** claim any throughput result derived from it. Revisit if
  the memory result lands and there's appetite for a second post.
- **Continuous batching / scheduler.** Single-request decode is enough for a memory-per-token claim.
- **70B, multi-GPU, tensor parallelism.** Irrelevant on one M1 Max.
- **Three or four precision levels.** Paper tested and rejected K8V2 as an intermediate; two levels
  is the shipped design.

### 2.3 Success criteria

The reproduction succeeds if, on Qwen2.5-1.5B:

1. KV cache memory falls to roughly **20–40% of FP16** — the paper's non-thinking-model band.
2. Perplexity delta vs an FP16-KV baseline is small and reported, not hidden.
3. A task score (GSM8K or equivalent) is within a few points of the FP16-KV baseline.
4. Measured allocated bytes are reported next to the theoretical ratio, with the gap explained.

Failing to hit the paper's band is a publishable result too, provided we can say why — but only if
the kernels are verified correct first. A wrong kernel that compresses well is the trap.

### 2.4 Known risks

- **1B models may not tolerate K4V2.** Every ablation in the paper is 7B+. Smaller models have less
  redundancy; the low-precision tier may need to be disabled, exactly as the paper does for
  Qwen2.5-7B. If so, that is a finding, and the headline becomes the K8V4-only ratio.
- **Attention scores are not free.** MLX's fused attention does not hand back the score matrix, and
  materializing it to compute importance costs memory and time — the very thing we're saving. Needs
  a design decision early: custom attention kernel that emits scores as a side output, or a separate
  scoring pass.
- **Unified memory changes the accounting.** There is no discrete VRAM budget on an M1 Max, so
  "memory saved" must be measured as actual allocated cache bytes, not as freed device memory.

## 4. Findings from the NumPy reference

Built 2026-09-17, before any Metal or model access. `src/diffkv_ref/`, 54 tests passing.

### 4.1 The key/value asymmetry is conditional on attention sharpness

Reproduced, but only in the right regime. Measured relative error of the attention output at a
matched twelve-bit budget, over synthetic data with the softmax sharpness swept:

| score spread | K8V4 | K4V8 | winner |
| --- | --- | --- | --- |
| 0.7 decades | 0.088 | 0.019 | K4V8 |
| 2.7 decades | 0.089 | 0.069 | K4V8 |
| 4.2 decades | 0.089 | 0.097 | **K8V4** |
| 6.1 decades | 0.089 | 0.120 | **K8V4** |
| 10.8 decades | 0.090 | 0.159 | **K8V4** |

The crossover is at roughly 4 decades. The paper measured **7** on Llama3-8B, comfortably inside the
regime where its design wins.

Note the shape of it: K8V4 error is essentially flat across regimes (0.088 → 0.090) because it is
dominated by 4-bit value error, which does not care how peaked attention is. K4V8 error climbs
steadily, because key error only matters insofar as it perturbs a peak. That is the paper's causal
story, confirmed independently.

**Consequence for us:** synthetic iid Gaussian data sits at ~2.7 decades and shows the asymmetry
*backwards*. Any validation on synthetic tensors must first assert its score spread is in the right
range, or it will silently test nothing. Tests use a calibrated `PEAKED_SCALE = 1.5` (~6 decades) and
additionally assert the inversion at `FLAT_SCALE = 0.5`, so that a harness which stops exercising the
effect fails loudly.

### 4.2 Length adaptivity needs a real model

The `α/i` threshold is mechanically length-adaptive, and that is asserted directly. But the
*empirical* claim — longer sequences retain proportionally less — does not appear on synthetic
attention at any `α_l` from 0.02 to 1.0; retention stays flat across 64–1024 tokens. Synthetic iid
keys have no positional decay for the `1/i` threshold to track. This claim can only be checked once
a real model is in the loop.

### 4.3 Small head_dim costs real compression

Fixed per-token overhead — FP16 scale and zero for each of K and V, plus score and position — is
constant in `head_dim` while the payload scales with it:

| head_dim | K8V4 | K4V2 | fixed overhead share |
| --- | --- | --- | --- |
| 32 | 50.0% | 31.2% | 25.0% |
| 64 | 43.8% | 25.0% | 14.3% |
| 128 | 40.6% | 21.9% | 7.7% |
| 256 | 39.1% | 20.3% | 4.0% |

Projected whole-cache ratio at the paper's ~25% high / ~75% low mix, with no pruning:
**Llama-3.2-1B (head_dim 64) → 30.5%**, Qwen2.5-1.5B (head_dim 128) → 27.3%. Both inside the paper's
19.3%–36.7% band. The ratio depends only on `head_dim` and the tier mix — layer and KV-head counts
cancel.

So the 1B target is reachable, with about 3 points less headroom than a head_dim-128 model.
**Decided: Qwen2.5-1.5B**, on head_dim alone.

Run `scripts/project_memory.py` to regenerate.

### 4.4 Two bugs caught

`demote()` originally scanned HIGH then LOW within a single call, so a token demoted `HIGH → LOW`
became eligible for `LOW → PRUNED` in the same step and fell two levels at once. Membership is now
snapshotted before any mutation. This is precisely the class of error that the Metal port would
inherit silently, which is the argument for the reference existing at all.

FP16 metadata overflows past 65504. A KV vector outside that range gives an inf scale or zero point
and dequantizes to NaN — in both the reference and the kernel. Real activations sit far inside the
range, so this is unlikely to bite in practice, but it is silent at the point of introduction. The
overflow is deliberately left to propagate as NaN rather than saturated, since a NaN surfaces
immediately while a saturated value would be quietly wrong. `check_fp16_metadata()` is the opt-in
guard; it is not called on the hot path, where it would force a device sync per call.

## 5. Metal, first kernel

`src/diffkv_metal/quantize.py` — asymmetric affine quantize and sub-byte pack via
`mx.fast.metal_kernel`. One thread per vector: reduce min/max over the feature dimension, derive
FP16 scale and zero, pack codes into uint32 words.

**Bit-exact against the NumPy reference** at 2, 4, and 8 bits, across shapes from `(1, 32)` to
`(1024, 256)` — `np.array_equal`, not a tolerance. Both paths quantize against the same FP16
metadata with the same rounding, so exactness is the right bar and any drift is a bug.

Packed density measures as expected: codes plus metadata land within 2 points of `bits/16` of the
FP16 baseline.

This is the correctness shape, not the fast shape — a whole per-vector reduction inside one thread
leaves the SIMD groups idle. Optimizing waits until the end-to-end path works and there is something
to measure against.

### 5.1 Score extraction: resolved

The open question was whether to emit attention scores from the attention kernel or run a separate
scoring pass. Checked against the installed MLX (0.32.2):

- `mx.fast.scaled_dot_product_attention` returns only the output. No score side channel, no option.
- `mx.fast` has **no** quantized attention primitive — `quantized_scaled_dot_product_attention` does
  not exist. The full list is `cross_entropy, cuda_kernel, layer_norm, metal_kernel,
  precompiled_cuda_kernel, rms_norm, rope, scaled_dot_product_attention`.

So the packed-attention kernel has to be written from scratch regardless, and **it emits scores as a
side output**. They are already in registers during the logit pass; a separate pass would re-read
the entire cache to recompute them, which is exactly the memory traffic the compression exists to
avoid.

### 5.2 Packed attention kernel

`src/diffkv_metal/attention.py`. One thread per query head; dequantizes keys and values on the fly
from the packed words, skipping tokens whose `valid` byte is zero.

Returns results **unnormalized**, flash-attention style: partial output, running max logit, and sum
of exponentials. This is what lets a single kernel serve a cache with mixed bit-widths — call it once
per tier and merge with `combine_partials`, which rescales both sides onto a shared maximum before
summing. Two passes over disjoint token sets, one exact softmax.

Verified against the reference at `relative_error < 1e-5` (approximate, not exact: the kernel
accumulates in a different order, so float32 reassociation makes exact equality the wrong bar):

- Single tier, both `K8V4` and `K4V2`.
- Pruning via the `valid` mask, with pruned columns carrying exactly zero weight.
- **Two-tier composition against a mixed-tier reference** — the real shape of the thing.
- Order independence of the merge, and a merge where one tier is empty (`m = -inf` must not produce
  NaN).
- Widely separated logit ranges between tiers, which is what the shared-max rescaling is for.
- GQA: query heads in a group attend over an identical key set, different groups do not.

Scores round-trip as valid probability distributions — non-negative, summing to one over unpruned
tokens.

## 6. Measurements on Qwen2.5-1.5B

Model: `mlx-community/Qwen2.5-1.5B-Instruct-bf16`. Geometry confirmed from the loaded model:
28 layers, 12 query heads, **2 KV heads**, head_dim 128, GQA group 6, bf16 weights.

### 6.1 The paper's motivating measurement, reproduced

`scripts/measure_attention_stats.py`, 1024 tokens of Wikitext, intercepting
`mx.fast.scaled_dot_product_attention` to capture the real post-RoPE q/k/v.

| | Qwen2.5-1.5B (ours) | Llama3-8B (paper) |
| --- | --- | --- |
| attention score spread | **7.3 decades** (median; 5.9–9.8 across layers) | ~7 decades |
| value norm spread | **2.2 decades** | ≤2 decades |

An independent reproduction of the paper's central motivating statistic, on a different model, a
different framework, and different hardware. 7.3 decades is far above the ~4-decade crossover from
§4.1, so **the key-over-value asymmetry applies to this model** and `K8V4` is the right orientation.

Methodological note: an earlier pass used each layer's last key vector as a stand-in query and
reported 19 decades. Real queries give 7.3. The probe choice changes the answer by more than a
factor of two — worth remembering for any future variant of this measurement.

### 6.2 FP16 metadata overflow is not a practical risk here

Measured `max |k| = 322`, `max |v| = 29`, against an FP16 limit of 65504. Two orders of magnitude of
headroom. The §4.4 guard stays as a tripwire, but it will not fire on this model.

Layer 0 is the outlier at `max |k| = 322`; every other layer sits under 60. Worth re-checking if the
model or context length changes.

### 6.3 FP16-KV baseline

`scripts/eval_perplexity.py`, teacher-forced one token at a time through the cache after a 64-token
prefill — a single full-sequence pass would measure the prompt phase and barely exercise the cache.

| | |
| --- | --- |
| perplexity (Wikitext, 1024 tokens) | **6.5323** (mean NLL 1.8768 over 960 tokens) |
| KV cache at 1024 tokens | **28.00 MiB** |
| bytes/token, all layers | **28,672** |
| decode rate | ~77 tok/s |
| peak GPU memory | 3.01 GiB |

28,672 B/token matches the analytic figure exactly: 2 × 2 KV heads × 128 × 2 B × 28 layers. With only
2 KV heads the absolute cache is small, so **report ratios, not megabytes** — the headline is the
fraction of FP16, and absolute numbers here will look unimpressive next to the paper's 7B+ models
for reasons that have nothing to do with the technique.

### 6.4 Qwen2.5-7B calibration

The paper's own model, same harness, no code changes (GQA group 7 vs 6). Full log:
`results/calibration-Qwen2.5-7B-Instruct-bf16.log`.

| | Qwen2.5-1.5B | Qwen2.5-7B | Llama3-8B (paper) |
| --- | --- | --- | --- |
| KV heads | 2 | 4 | 8 |
| score spread (median decades) | 7.3 | 7.2 | ~7 |
| value-norm spread (decades) | 2.2 | 2.9 | ≤2 |
| max \|k\| / max \|v\| | 322 / 29 | 418 / 75 | — |
| FP16 ppl (1024 tok, prefill 512) | 5.3390 | 4.4580 | — |
| K8V4 no-low-tier ppl | 5.3666 (+0.5%) | 4.4910 (+0.7%) | — |
| K8V4 ratio | 42.2% | 42.2% | — |

Score spread is flat across scale. Value-norm spread is wider at 7B, driven by the last layer
(`max |v|` 74.5 at layer 27). Still a 4-decade gap to score spread, so the key-over-value argument
holds. The ratio is identical because it depends only on head_dim and tier mix.

Throughput: FP16 21.4 tok/s, compressed 3.6 tok/s; GSM8K 6.1 vs 1.1 problems/min.

## 7. End-to-end results

Qwen2.5-1.5B, Wikitext, 512 scored tokens teacher-forced through the packed cache after a 512-token
prefill. Quantization groups `1,2,2,4` throughout, matching the reference implementation (see §7.1).

| config | perplexity | vs FP16 | KV ratio |
| --- | --- | --- | --- |
| FP16 baseline | 5.3390 | — | 100% |
| K8V4 everywhere, no pruning | 5.3391 | +0.0% | 42.2% |
| **K8V4 + light pruning, α_l = 0.02** | **5.3666** | **+0.5%** | **42.2%** (2.37×) |
| K8V4 high / K8V2 low, α_h = 0.2 | 5.3668 | +0.5% | 41.7% |
| K8V4 high / K8V2 low, α_h = 3.0 | 5.5067 | +3.1% | 40.3% |
| K8V4 high / K4V2 low, α_h = 1.0 — *the paper's config* | 1083.04 | +20186% | 36.4% |

**Headline: 2.37× compression at +0.5% perplexity.** Outside the paper's 19.3%–36.7% band, and §7.2
explains why. Pure K8V4 is lossless to four decimal places.

### 7.1 A real bug, found by reading the reference CUDA

Our first pass used **one quantization group per vector** — a single scale and zero point across all
128 features — on the strength of the paper's prose: "apply this process to each key and value vector
independently."

The reference implementation does not do that. `examples/debug_qwen2.py`:

```python
# [kbits_high, vbits_high, kbits_low, vbits_low]
quant_configs = [[8, 4, 4, 2]]
# [k_ngroups_high, v_ngroups_high, k_ngroups_low, v_ngroups_low]
quant_groups  = [[1, 2, 2, 4]]
```

Quantization is **grouped along the head dimension**, with finer grouping as precision falls: 1 group
for 8-bit keys, 2 for 4-bit values, 2 for 4-bit keys, 4 for 2-bit values. `cache_kernels.cu` confirms
it — metadata is indexed `token_idx * 2 * CHUNKS_K + chunk_idx * 2`, so each token carries
`CHUNKS` scale/zero pairs, not one. The paper's prose describes the 8-bit-key case; we generalized it
to all four and were wrong.

Everything else matches: `scale = (max - min) / (2^bits - 1)`, `zero = min`, asymmetric affine, FP16
metadata. The only divergence is that they quantize with an FP32 scale and store FP16, while we
quantize against the FP16 value — ours is marginally the more consistent round trip.

Grouping is now implemented in both the reference and the kernels, verified exact at every
bits × groups combination. Effect on real Qwen tensors:

| | 1 group | paper groups |
| --- | --- | --- |
| K8V4 (K:1, V:2) | 0.1013 | **0.0803** |
| K4V2 (K:2, V:4) | 0.5781 | **0.3833** |
| K4 keys only | 0.2546 | **0.2029** |
| V2 values only | 0.4821 | **0.2920** |

### 7.2 K4V2 still fails — and the paper hit the same wall

With correct grouping, the paper's configuration improves from ppl 1762 to **1083**. Still
catastrophic. The correction was necessary and did not change the conclusion.

This is not an anomaly. The paper reports the same sensitivity one scale up:

> except for Qwen2.5-7B, which exhibits heightened sensitivity to 4-bit key quantization.
> Accordingly … disable low-precision quantization for Qwen2.5-7B.

So the paper itself disables the low tier for the 7B model in this family. We find the same at 1.5B,
more severely. The K4V2 tier is not a general-purpose setting; it is model-dependent, and Qwen2.5
is among the models it does not suit.

### 7.3 Axis 2 does work — if the low tier keeps 8-bit keys

Importance-weighted precision is the paper's distinctive claim, and judging it on K4V2 alone conflates
it with the bit-width choice. Swapping the low tier to **K8V2** — cutting only values — degrades
gracefully and monotonically:

| α_h | high | low | perplexity | vs base | ratio |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 100% | 0% | 5.3391 | +0.0% | 42.2% |
| 0.05 | 97.9% | 1.5% | 5.3392 | +0.0% | 42.6% |
| 0.2 | 88.1% | 11.2% | 5.3668 | +0.5% | 41.7% |
| 0.5 | 71.4% | 28.0% | 5.4429 | +1.9% | 40.6% |
| 3.0 | 43.3% | 56.1% | 5.5067 | +3.1% | 40.3% |

The mechanism works exactly as the paper argues — spend precision where attention concentrates. But
the **memory payoff is small**: 42.2% → 40.3% for +3.1% perplexity, because with keys pinned at 8
bits the key vector dominates the per-token budget and cutting values buys little.

That is the real finding on axis 2. Not "differentiation doesn't work" — it works — but at this scale
key precision is the binding constraint, and it caps what token-level differentiation can deliver.

### 7.4 Key error compounds through depth; value error does not

| config | single-layer error | end-to-end ppl | vs base |
| --- | --- | --- | --- |
| K8V8 | 0.019 | 11.80 | +0.6% |
| K8V4 | 0.101 | 12.47 | +6.2% |
| K8V2 | 0.482 | 27.88 | +138% |
| **K4V4** | **0.280** | **6269.52** | **+53322%** |
| K4V2 | 0.578 | 4698.83 | +39938% |

(1-group, short-window numbers; the ordering is the point.) `K4V4` has *lower* single-layer error
than `K8V2` and is ~200× worse end-to-end. Single-layer error does not predict end-to-end quality.

Mechanism: softmax is max-like, so key error is **adversarially selected** rather than averaged away.
A key quantized badly enough to land high steals attention mass, changing *which* tokens are attended,
and that propagates through 28 layers. Value error is noise inside a weighted average and averages
down. This is independent support for the paper's design via a route its own single-layer argument
(score spread vs value-norm spread) does not cover — and it explains the Qwen2.5 sensitivity the paper
observed but did not diagnose.

**GSM8K under uniform K4V4 and K8V2** (1 group, every token at that precision, 10 problems;
`results/per_problem/ablation-K*-g1.jsonl`, completions included):

| config | ppl (64-tok window) | GSM8K | answer extractable | coherent opening |
| --- | --- | --- | --- | --- |
| K4V4 | ~6,270 | 0/10 | 0/10 | 0/10 |
| K8V2 | ~27.9 | 0/10 | 10/10 | 8/10 |

Both fail the task, but differently. K4V4 cannot form a sentence ("cloud cloud cloud", "many many
many"). K8V2 writes on-topic, grammatical reasoning, pulls the right facts from the prompt ("Janet's
ducks lay 16 eggs per day"), then gets numbers wrong ("eats 33 eggs") and falls into a repetition
loop ("muff muff muff"). Consistent with key error corrupting *where* attention looks and value
error corrupting *what* it reads, though that reading is an interpretation, not a measurement.

So K8V2 everywhere is not usable; it is only far less broken than K4V4. As a low tier on ~11% of
tokens it costs nothing measurable (§7.3, §7.7).

**Scale check: the same uniform configs on Qwen2.5-7B** (1 group; perplexity 1024 tokens /
prefill 512 / 512 scored; GSM8K 10 problems; log `results/scale-k4v4-k8v2.log`, per-layer error
from `scripts/measure_layer_error.py`):

| | 1.5B per-layer err | 1.5B ppl | 1.5B GSM8K | 7B per-layer err | 7B ppl | 7B GSM8K |
| --- | --- | --- | --- | --- | --- | --- |
| unquantized | — | 5.34 | — | — | 4.46 | 5/10 |
| K4V4 | 0.280 | **13,900** | 0/10 | 0.357 | **6,509** | 0/10 |
| K8V2 | 0.482 | 10.37 (+94%) | 0/10 | 0.457 | 4.78 (+7%) | 6/10 |

The per-layer ranking is backwards at both sizes, and 4-bit keys collapse at both. Model size
changes the value side: 2-bit values everywhere break 1.5B and cost 7B about 7% perplexity with no
GSM8K loss on this sample (paired: K8V2 solved every problem FP16 solved, plus one). Key
sensitivity does not ease with scale here; value tolerance does. Consistent with the paper
disabling 4-bit keys for Qwen2.5-7B.

**Grouping does not rescue 4-bit keys at 7B.** Same run with the paper's grouping (2 groups for
4-bit keys and values; `results/scale-k4v4-grouped.log`):

| 7B | per-layer err | ppl | GSM8K |
| --- | --- | --- | --- |
| K4V4, 1 group | 0.357 | 6,509 | 0/10 |
| K4V4, groups 2,2 | 0.246 | 1,562 | 0/10 |
| K8V2, groups 1,4 | 0.300 | — | — |

Grouping cuts K4V4's per-layer error by about a third and perplexity by 4×, and it is still
collapsed (baseline 4.46). Per layer, grouped K4V4 (0.246) also beats grouped K8V2 (0.300), so the
backwards ranking survives the paper's quantization scheme too.

**The paper's full policy on both sizes** (K8V4 high / K4V2 low, groups 1,2,2,4, α_l = 0.02;
perplexity 1024 tokens / prefill 512 / 512 scored; `results/full-policy-scale.log`). The paper never
reports this for Qwen2.5-7B because it disables the low tier there.

| α_h | low-tier share | 1.5B ppl (base 5.34) | 7B ppl (base 4.46) | KV ratio |
| --- | --- | --- | --- | --- |
| 0.05 | ~1.2% | 1,385 | 118 | 42.6% |
| 0.2 | ~9.5% | 835 | 2,437 | 41.0% |
| 1.0 | ~38% | 1,311 | 8,381 | 36.1% |
| 3.0 | 56–61% | 2,071 | 10,700 | 32–33% |

7B GSM8K at α_h = 1.0: 0/10, multilingual word salad (`results/per_problem/ablation-7B-full-ah1.jsonl`).

The full policy breaks both models at every threshold tested, even with ~1% of tokens in the low
tier. Do not read anything into the ordering of the collapsed values: once a model has collapsed,
the difference between 800 and 8,000 is noise. That covers the non-monotonic 1.5B column and 7B
looking "worse" than 1.5B at larger low-tier shares. The one comparison with signal is the
smallest share: 7B degrades less (118 vs 1,385), but is still far from usable.

Interpretation, not measured: importance-based precision assumes a token that received little
attention keeps receiving little after quantization. With 4-bit keys in Qwen2.5 it does not — key
error can lift an ignored token's score, and softmax hands it attention mass, so the cheapest tokens
to quantize become the most damaging.

### 7.4a Why the full policy breaks: outlier key-bias layers

`scripts/diagnose_low_tier.py` tiers the first 512 tokens with the paper's policy (α_h = 1,
α_l = 0.02) and measures, for later queries, how much attention lands on low-tier tokens with exact
keys, 4-bit low-tier keys, and 8-bit low-tier keys as a control. Logs: `results/diagnose-*.log`.

| | 1.5B | 7B | 14B |
| --- | --- | --- | --- |
| layer-0 attention on low-tier tokens, exact → 4-bit keys | 1.9% → **64.7%** | 4.8% → **64.9%** | 6.6% → 7.5% |
| other layers | unchanged | unchanged except layer 27 (39.6% → 61.2%) | unchanged |
| largest `k_proj` bias | 316 (layer 0) | 414 (layer 27), 171 (layer 0) | 33 (layer 30) |
| median layer `k_proj` bias | 5.2 | 8.8 | 7.8 |

Qwen2.5's key projection has a bias term. In a few layers it is huge, so one channel of every key
carries a large constant. Per-token quantization sets each group's scale from that outlier, so at
4 bits every other channel in the group is crushed. The keys of "unimportant" tokens then score
high and take most of the layer's attention — importance measured before quantization stops
predicting attention after it. 8-bit keys keep enough resolution, so the control is unaffected.

**Protecting only those layers (high tier for every token) fixes the full policy**
(`--protect-layers`; logs `results/protect-*.log`, `results/protect-14B-chain.log`):

| model | as published, α_h = 1 | protected, α_h = 1 | protected, α_h = 3 | GSM8K (10) |
| --- | --- | --- | --- | --- |
| 1.5B (base 5.34), protect 0 | 1,311 | 5.62 (+5.2%), 36.4% | 5.66 (+6.1%), 32.3% | — |
| 7B (base 4.46), protect 0, 27 | 8,381 | 4.54 (+1.9%), 36.7% | 4.54 (+1.9%), 32.8% | 4/10 vs 5/10 |
| 14B (base 3.99), nothing protected | **4.07 (+1.9%), 34.3%** | — | **4.07 (+1.9%), 30.0%** | — |

14B has no outlier layer and works as published, in the paper's 19.3%–36.7% band. That matches
the paper getting the full policy to work on R1-Distill-Qwen-14B while disabling it for Qwen2.5-7B.
On 7B, protecting all six layers with bias > 30 gives the same 4.54 as protecting two, so only the
layers with measured attention theft matter.

Limits: perplexity is one Wikitext passage, and the protected layers were chosen with a diagnosis on
that same passage. GSM8K under the fix is 10 problems on 7B only. The 14B model is
Qwen2.5-14B-Instruct, not the paper's R1-Distill-Qwen-14B.

**Held-out check.** Same configurations on two Wikitext passages the layer choice never saw
(offsets 100,000 and 200,000; `results/heldout-and-gsm8k.log`). Perplexity, with change vs baseline
and KV ratio:

| | baseline | full policy, unprotected | fixed / as published, α_h = 3 |
| --- | --- | --- | --- |
| 1.5B, 100k | 9.90 | 2,938 | 10.29 (+3.9%), 32.6% (protect 0) |
| 1.5B, 200k | 11.57 | 2,574 | 11.76 (+1.7%), 32.8% (protect 0) |
| 7B, 100k | 7.88 | 5,097 | 8.04 (+2.0%), 33.0% (protect 0, 27) |
| 7B, 200k | 8.59 | 7,301 | 8.76 (+2.0%), 33.1% (protect 0, 27) |
| 14B, 100k | 7.14 | 7.12 (−0.3%) at α_h = 1 | 7.15 (+0.2%), 30.2% (nothing protected) |
| 14B, 200k | 7.82 | 7.84 (+0.3%) at α_h = 1 | 7.84 (+0.3%), 30.4% (nothing protected) |

Both the breakage and the fix generalize. Under the fix the cost falls with size: 1.5B +1.7–3.9%,
7B +2.0%, 14B +0.3%, all inside the paper's 19.3%–36.7% memory band.

**7B GSM8K, 100 problems, paired** (fixed full policy α_h = 3, protect 0, 27; 34.7% of FP16):
65% unquantized vs 58% fixed; discordant 9 vs 2, exact McNemar p = 0.065.

The 256-token generation cap confounds this. 41 unquantized and 47 fixed completions hit it; the
compressed model writes slightly longer solutions (median 244 vs 236 tokens) and 8 of the 9 lost
problems were cut off mid-calculation with no final answer. On the 53 problems where both finished,
both score 51. That subset is selected on finishing, so it is not evidence of parity. Re-run: the
49 problems capped in either arm, at 512 tokens (`results/gsm8k-7B-cap512.log`). Greedy decoding is
deterministic — an uncapped problem reproduced its output exactly at 512 — so the merged result
equals a full 512-token run.

**7B GSM8K at a 512-token cap** (merged; `results/gsm8k-7B-cap512.log`,
`results/per_problem/7B-*-cap512.jsonl`): unquantized **93/100**, fixed full policy **90/100** at
34.4% of FP16. Discordant 3 vs 0, exact McNemar p = 0.25. One completion per arm still reaches the
512 cap. All three lost problems have a complete, wrong final answer (e.g. profit $195,000 vs
$70,000), so they are reasoning errors, not truncation. No statistically significant loss, but every
discordant problem went against the compressed model, so a cost of a few points cannot be ruled out.

The 256-token cap also depresses the earlier GSM8K figures (1.5B 53%/56%, 7B 65%); those comparisons
are like-for-like but their absolute values understate the models.

### 7.5 The equal-budget asymmetry, on real tensors

| comparison | winner |
| --- | --- |
| K8V4 **0.1013** vs K4V8 0.2546 | K8V4 |
| K4V2 **0.5781** vs K2V4 0.9976 | K4V2 |

Both favour spending bits on keys, on real Qwen activations. The paper's orientation is correct here.

### 7.6 Scorecard

- **Axis 1, keys over values: confirmed**, and more strongly than the paper argues (§7.4).
- **Axis 2, token-level differentiation: works, but capped.** Graceful with a K8V2 low tier; the
  paper's K4V2 is unusable at this scale. Memory payoff limited by the 8-bit key floor.
- **Axis 3, per-head sparsity: untested.** 2 KV heads leaves no room. Qwen3-1.7B has 8.

### 7.6a The page model understates the footprint

`account()` charges whole pages and counts metadata, scores and positions, but it does **not** model
segment alignment. The reference CUDA aligns each of the six page segments to 32 bytes, with the
value base on 128:

| tier | tokens/page | modelled | aligned | padding |
| --- | --- | --- | --- | --- |
| high `K8V4` | 19 | 4096 B | 4408 B | **7.6%** |
| low `K4V2` | 32 | 4096 B | 4096 B | 0% |

The low tier happens to land exactly on a page; the high tier — the one the headline configuration
actually uses — carries all the waste. Propagated through, the headline ratio moves from **42.2% to
roughly 45.4%**.

Treat that as an estimate rather than a result: `V_VEC_SIZE` is a template parameter in the
reference kernel and 8 is assumed here. Which is the argument for finishing step 5 — a real
allocator measures this instead of modelling it, and the project's own convention is that memory
numbers are measured.

**The current headline is therefore mildly optimistic.** It does not change any conclusion: 45.4% is
still outside the paper's 19.3%–36.7% band for the same reason 42.2% was, and the quality results
are unaffected.

### 7.7 GSM8K — the task score

100 problems, greedy, max 256 new tokens, zero-shot chain-of-thought prompt.

| config | accuracy | 95% CI | KV ratio |
| --- | --- | --- | --- |
| FP16 baseline | 53.0% | [43.2, 62.8] | 100% |
| K8V4 only, α_l = 0.02 | 56.0% | [46.3, 65.7] | 42.8% |
| K8V4 high / K8V2 low, α_h = 0.2 | 59.0% | [49.4, 68.6] | 43.8% |
| K8V4 high / K4V2 low, α_h = 1.0 — *the paper's config* | **0.0%** | — | 38.6% |

**No detectable quality loss at 2.34× compression.** Both compressed configs score nominally above
baseline, which compression cannot cause: at n=100 the standard error is ~5 points and the
comparisons are not significant (p = 0.67 and p = 0.39). The correct reading is "indistinguishable
from FP16", not "better than FP16".

This corroborates the +0.5% perplexity result on a much harsher test — generation feeds the model's
own compressed reasoning back into itself, where teacher forcing does not.

**K4V2 collapses to zero**, and it is a real collapse rather than a scoring artifact. Answer
extraction works (it pulls a number); the generation is degenerate:

> Let's break down the school math problem step by step by:\n\n:\n\n step school school..
> ..... step. step.. one........1  step1111111111111

At 33% of tokens in the low tier the model cannot hold a chain of thought at all.

Two weaknesses in this measurement:

- **Unpaired.** Every config runs the same 100 problems, so McNemar on per-problem agreement would
  be far more sensitive than comparing marginal rates. The harness logs only aggregate accuracy, so
  this cannot be done retroactively. Fix before quoting final numbers.
- **The zero-shot prompt** gives 53% baseline, below published 8-shot Qwen2.5 figures. Fine for
  relative comparison, not comparable to the literature.

The KV ratio for the K8V2 tier reads 43.8% here against 41.7% in the perplexity run. GSM8K sequences
are ~350 tokens versus 1024, so partial-page rounding dominates and the extra V2 group metadata is
not amortized — an artifact of short sequences, not a property of the configuration.

### 7.7 Kernel rewrite for the task evaluation

GSM8K needs generation, not teacher forcing, and at the original 3.8 tok/s a hundred problems per
config was hours of wall clock. Two problems, both structural:

- The attention kernel launched **one thread per query head** — twelve threads on a 32-core GPU.
- Importance accumulation went through NumPy, forcing a device sync and host copy 28 times per
  generated token.

`fast_attention.py` decomposes the work so each stage has real parallelism and nothing leaves the
GPU:

1. `logits` — one thread per (query head, token), dequantizing keys. ~12k threads instead of 12.
2. softmax in MLX over the **concatenated** high and low logits.
3. `weighted_values` — one thread per (query head, feature), summing across tokens.

Folding both tiers into one softmax also removes `combine_partials` entirely: the two tiers are
normalized together, so the result is exact by construction rather than by rescaling two partials.
Scores stay as MLX arrays and sync to the host only when tiering actually reads them.

An empty tier is skipped outright, which halves the work when the low tier is disabled.

**3.8 → 7.4 tok/s**, with the measured ratio unchanged at 42.2%. Still well short of the FP16
baseline's 77 tok/s — these are correctness-shaped kernels with a scalar inner loop and no
vectorized loads — but enough to make the task evaluation tractable. The original single-kernel
version is kept in `attention.py`, marked superseded, as a reference for the flash-style
partial-merge approach.

### 7.7 Caveats

- 512 scored tokens on one Wikitext passage. A 64-token run earlier produced non-monotonic noise that
  briefly looked like a real effect; treat anything under a few hundred tokens as unreliable.
- Perplexity only. **No task score yet** — still the most important gap.
- Prefill runs at full precision and is compressed afterwards; peak prompt-phase memory is unimproved.
- Page counts model partial-page waste, not live allocator fragmentation.
- Decode runs ~4 tok/s against the baseline's ~77. Kernels are the correctness shape. No throughput
  claim is made or implied.

## 8. Build order



1. Environment: MLX installed, 1B model running, FP16-KV baseline perplexity + task score recorded.
2. NumPy reference implementation of the full algorithm. No Metal. Establishes correctness and the
   expected compression ratio before any GPU code exists.
3. Quantize/pack Metal kernel, tested for numerical equivalence against the NumPy reference.
4. Packed attention Metal kernel, same treatment.
5. Page table + free list + compaction.
6. Importance scoring wired in; calibrate α_h / α_l.
7. End-to-end decode, measure memory and quality.
8. **Then** read the DiffKV CUDA and diff our approach against theirs. Record the differences.

## 9. Open items

- Confirm Qwen2.5-1.5B's exact head/KV-head geometry from its `config.json`; page sizing depends on
  head_dim.
- Decide the attention-score extraction strategy (risk 2 above) before writing kernel #2.
- Pick the long-context eval. LongBench is where compression matters most, but may be too hard for a
  1B model to score meaningfully.
