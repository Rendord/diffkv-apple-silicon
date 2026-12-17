# DiffKV on Apple Silicon — results

Reimplementation of DiffKV (Zhang et al., SOSP 2025, [arXiv:2412.03131](https://arxiv.org/abs/2412.03131))
in Metal on an M1 Max, tested on Qwen2.5-1.5B, 7B and 14B. This file collects every result
behind the write-up, with the caveat that applies to each. The full engineering record is
`docs/specs/2026-09-17-diffkv-metal-reproduction.md` (§§4–7); raw logs are in `results/`.

## Setup

| | |
| --- | --- |
| Hardware | MacBook Pro, Apple M1 Max (32 GPU cores), 64 GB unified memory |
| Framework | MLX 0.32.2 / mlx-lm 0.31.3; KV path in hand-written Metal via `mx.fast.metal_kernel` |
| Models | Qwen2.5-1.5B / 7B / 14B Instruct, bf16 weights (mlx-community) |
| Paper's setup | NVIDIA L40 48 GB, FP16 weights, Llama3-8B/70B, Qwen2.5-7B/32B, QwQ-32B, R1-Distill-Qwen-14B, R1-Distill-Llama-8B |
| Perplexity | Wikitext-2 test, 1024 tokens: 512-token prefill (exact attention, then compress), 512 tokens teacher-forced through the compressed cache |
| GSM8K | test split, greedy, zero-shot chain-of-thought prompt; **use 512-token cap** (see §6) |
| Quantization | asymmetric affine, FP16 scale/zero; groups `[1,2,2,4]` for `[K high, V high, K low, V low]` as in the reference code |
| KV size | modelled from measured tier counts with the paper's page layout; not yet allocated by the GPU memory manager (≈ +3 points with segment alignment) |

Naming: `K8V4` = 8-bit keys, 4-bit values. The paper's policy keeps important tokens at K8V4,
less important ones at K4V2, and prunes the least important. α_h and α_l are its two thresholds.

## 1. The paper's premise holds at every size

| | 1.5B | 7B | Llama3-8B (paper) |
| --- | --- | --- | --- |
| attention-score spread | 7.3 decades | 7.2 | ~7 |
| value-norm spread | 2.2 decades | 2.9 | ≤2 |

Scores span far more orders of magnitude than value norms, so key error is the dangerous one. At
equal bit budget on real 1.5B tensors, keys-first wins: K8V4 0.101 vs K4V8 0.255; K4V2 0.578 vs K2V4
0.998 (single-layer attention-output error). `scripts/measure_attention_stats.py`,
`scripts/measure_layer_error.py`.

## 2. Keys-first compression without the low tier: near-lossless

Qwen2.5-1.5B, K8V4 for every token, α_l = 0.02 (0.7% pruned):

| | perplexity | GSM8K (n=100, 256 cap) | KV size |
| --- | --- | --- | --- |
| unquantized | 5.339 | 53% | 100% |
| K8V4, no pruning | 5.339 (+0.0%) | — | 42.2% |
| K8V4 + light pruning | 5.367 (+0.5%) | 56% (p = 0.67, unpaired) | 42.2–42.8% |

7B: K8V4 +0.7% perplexity at 42.2%. The 1.5B GSM8K figures use the 256-token cap, which
truncates many answers; the comparison is like-for-like but the absolute values understate the
model (§6).

## 3. Per-layer error ranks bit-widths backwards

Single-layer attention-output error (each layer fed exact inputs) against end-to-end perplexity
(512 scored tokens, one quantization group):

| | per-layer error | perplexity | GSM8K (10) |
| --- | --- | --- | --- |
| **1.5B** unquantized | — | 5.34 | — |
| K4V4 | 0.280 | **13,900** | 0/10, word salad |
| K8V2 | 0.482 | 10.37 (+94%) | 0/10, coherent then wrong and looping |
| **7B** unquantized | — | 4.46 | 5/10 |
| K4V4 | 0.357 | **6,509** | 0/10, word salad |
| K4V4, paper grouping | 0.246 | 1,562 | 0/10 |
| K8V2 | 0.457 | 4.78 (+7%) | 6/10 |

K4V4 uses fewer bits (8 vs 10) and has lower per-layer error, yet collapses; per-layer error picks
the wrong configuration at both sizes. Scale rescues 2-bit values (1.5B +94% → 7B +7%) but not 4-bit
keys. K8V4 at 7B costs +0.7%, so the K4V4 collapse is the keys, not the 4-bit values.

## 4. The paper's full policy breaks Qwen2.5-1.5B and 7B

K8V4 high / K4V2 low, groups `[1,2,2,4]`, α_l = 0.02:

| α_h | low-tier share | 1.5B ppl (base 5.34) | 7B ppl (base 4.46) | KV size |
| --- | --- | --- | --- | --- |
| 0.05 | ~1% | 1,385 | 118 | 42.6% |
| 0.2 | ~10% | 835 | 2,437 | 41.0% |
| 1.0 | ~38% | 1,311 | 8,381 | 36.1% |
| 3.0 | ~60% | 2,071 | 10,700 | ~33% |

7B GSM8K at α_h = 1: 0/10, multilingual word salad. Once collapsed, the size of the number carries
no information — do not rank 800 against 8,000. The paper disables this tier for Qwen2.5-7B and
reports no result for it.

## 5. Cause and fix: outlier key-bias layers

`scripts/diagnose_low_tier.py` measures attention landing on low-tier tokens with exact keys, 4-bit
low-tier keys, and 8-bit low-tier keys (control):

| | 1.5B | 7B | 14B |
| --- | --- | --- | --- |
| layer 0, low-tier attention: exact → 4-bit keys | 1.9% → **64.7%** | 4.8% → **64.9%** | 6.6% → 7.5% |
| 8-bit control | 2.3% | 4.8% | 6.6% |
| other affected layers | none | 27 (39.6% → 61.2%) | none |
| largest `k_proj` bias | 316 (layer 0) | 414 (layer 27) | 33 |
| median layer `k_proj` bias | 5.2 | 8.8 | 7.8 |

Qwen2.5's key projection has a bias, huge in a few layers. One channel of every key carries a large
constant, the 4-bit group scale is set by it, and every other channel in the group is crushed. The
keys of "unimportant" tokens then score high and take the layer's attention: importance measured
before quantization stops predicting attention after it.

**Fix: keep those layers at K8V4 for every token** (`--protect-layers`). Perplexity on the original
passage and two held-out passages (Wikitext offsets 100k, 200k), α_h = 3:

| | original | held-out 100k | held-out 200k | KV size |
| --- | --- | --- | --- | --- |
| 1.5B, protect 0 (base 5.34 / 9.90 / 11.57) | 5.66 (+6.1%) | 10.29 (+3.9%) | 11.76 (+1.7%) | 32.3–32.8% |
| 7B, protect 0, 27 (base 4.46 / 7.88 / 8.59) | 4.54 (+1.9%) | 8.04 (+2.0%) | 8.76 (+2.0%) | 32.8–33.1% |
| 14B, nothing protected (base 3.99 / 7.14 / 7.82) | 4.07 (+1.9%) | 7.15 (+0.2%) | 7.84 (+0.3%) | 30.0–30.4% |

Unprotected, 1.5B and 7B break on every passage (2,574–7,301). On 7B, protecting all six layers with
bias > 30 gives the same result as protecting two. 14B works as published, inside the paper's
19.3%–36.7% band, consistent with the paper running the full policy on R1-Distill-Qwen-14B.

**7B GSM8K, 100 problems, paired, 512-token cap:** unquantized 93, fixed policy (34.4% of FP16) 90.
Discordant 3 vs 0, exact McNemar p = 0.25. The three losses are complete, wrong answers. No
significant loss; a cost of a few points cannot be ruled out.

## 6. Measurement pitfalls found along the way

- **GSM8K cap.** At 256 new tokens ~40% of 7B answers are cut off; the unquantized baseline reads
  65% instead of 93%, and compression looks 7 points worse purely because its answers run slightly
  longer. Greedy decoding is deterministic, so re-running only capped problems at 512 is equivalent
  to a full 512 run (verified on an uncapped problem).
- **Matched windows.** Perplexities are only comparable within the same tokens/prefill/scored
  window. A 64-token window produced noise that looked like a real effect.
- **Prose vs code.** The paper says each key/value vector is quantized independently; the reference
  code groups along the head dimension. Fixing this improved low-bit error by a third.
- **Single-layer error** does not predict end-to-end quality (§3).

## 7. Engineering

- Metal kernels: quantize/pack (bit-exact vs NumPy), two-tier attention emitting attention scores
  as a side output (< 1e-5 vs reference). 228 tests (`pytest tests/`).
- Decode speed: 7.4 tok/s (1.5B) and 3.6 tok/s (7B) against 77 and 21 for MLX's FP16 path. The
  kernels are correctness-first and the cache syncs CPU↔GPU about 3× per layer per token. **No
  throughput claim.**
- On-GPU memory manager (`native/memmgr/`): page pool, bidirectional page tables, circular free list,
  prefix-sum compaction in Metal; bit-identical to NumPy and a CPU baseline. One CPU↔GPU round trip
  costs ~230 µs even on unified memory (38 vs 269 µs per generation step). Not yet wired into decode.

## 8. Limits

- One model family (Qwen2.5). Llama, which the paper reports tolerating 4-bit keys, is untested.
- Perplexity on Wikitext only; GSM8K the only task; short contexts (≤ 1024 tokens).
- KV size is modelled, not allocated.
- 14B is Qwen2.5-14B-Instruct, not the paper's R1-Distill-Qwen-14B; no GSM8K run on 14B.
- Single request, no batching; the paper's throughput results are out of scope.
