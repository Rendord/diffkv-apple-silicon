# DiffKV on Apple Silicon

**[→ Interactive results & charts](https://rendord.github.io/diffkv-apple-silicon/)**

A from-scratch reimplementation of **DiffKV** (Zhang, Hu, Zhao, Lui, Chen — *Differentiated Memory
Management for Large Language Models with Parallel KV Compaction*, SOSP 2025,
[arXiv:2412.03131](https://arxiv.org/abs/2412.03131)) in Metal, tested on Qwen2.5-1.5B, 7B and 14B
on an M1 Max. The authors' implementation is a CUDA/vLLM fork
([zyqCSL/DiffKV](https://github.com/zyqCSL/DiffKV)); this project reimplements the mechanism rather
than porting it.

## Findings

- **Keys over values holds at every size.** Attention scores span ~7 orders of magnitude, value norms
  ~2–3, matching the paper.
- **The paper's full policy breaks Qwen2.5-1.5B and 7B** (perplexity in the thousands, GSM8K output
  degenerates) **and works as published on 14B** (+0.2–1.9% perplexity at ~30% of the FP16 KV cache).
- **The cause is one or two layers with a huge key-projection bias** (up to 414 vs a typical 5–9). It
  wrecks 4-bit key quantization, and low-importance tokens take ~65% of those layers' attention.
- **Keeping those layers at 8-bit keys fixes it.** 7B: +2.0% perplexity on held-out text at ~33% of
  FP16; GSM8K 90 vs 93 on 100 paired problems (p = 0.25).
- **Per-layer quantization error ranks bit-widths backwards.** 4-bit keys + 4-bit values beat 8-bit
  keys + 2-bit values per layer and collapse end to end.

Every number, with its caveat: [`docs/writeup/results.md`](docs/writeup/results.md).
Full engineering record: [`docs/specs/2026-09-17-diffkv-metal-reproduction.md`](docs/specs/2026-09-17-diffkv-metal-reproduction.md).

Limits: one model family, Wikitext perplexity and GSM8K only, contexts ≤ 1024 tokens, KV size modelled
from the page layout rather than allocated, and no throughput claim (the kernels are
correctness-first).

## Layout

| Path | Contents |
| --- | --- |
| `src/diffkv_metal/` | Metal kernels via `mx.fast.metal_kernel`: quantize/pack, two-tier attention, the mlx-lm-compatible cache |
| `src/diffkv_ref/` | NumPy reference implementation; ground truth for every kernel |
| `native/memmgr/` | On-GPU memory manager in C++/metal-cpp (page pool, page tables, free ring, compaction) and benchmark |
| `scripts/` | Evaluation and diagnosis: `eval_diffkv.py`, `eval_gsm8k.py`, `diagnose_low_tier.py`, `measure_layer_error.py`, … |
| `tests/` | 228 tests, including kernel-vs-reference equivalence |
| `results/` | Raw logs and per-problem GSM8K results |
| `docs/writeup/` | Results summary, anticipated questions, post draft |
| `docs/notes/metal-and-cuda.md` | Study notes: the Metal/CUDA execution model as learned on this project |

## Reproducing

Requires Apple Silicon and Python 3.12.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx mlx-lm numpy pytest pyarrow
.venv/bin/python -m pytest tests/ -q

# perplexity: baseline, full policy as published, full policy with the outlier layers protected
.venv/bin/python scripts/eval_perplexity.py --model mlx-community/Qwen2.5-7B-Instruct-bf16 --tokens 1024 --prefill 512
.venv/bin/python scripts/eval_diffkv.py --model mlx-community/Qwen2.5-7B-Instruct-bf16 --tokens 1024 --prefill 512 \
    --alpha-high 3.0 --alpha-low 0.02 --groups 1,2,2,4
.venv/bin/python scripts/eval_diffkv.py --model mlx-community/Qwen2.5-7B-Instruct-bf16 --tokens 1024 --prefill 512 \
    --alpha-high 3.0 --alpha-low 0.02 --groups 1,2,2,4 --protect-layers 0,27

# which layers break, and why
.venv/bin/python scripts/diagnose_low_tier.py --model mlx-community/Qwen2.5-7B-Instruct-bf16

# GSM8K, paired (use --max-tokens 512; 256 truncates ~40% of answers)
.venv/bin/python scripts/eval_gsm8k.py --model mlx-community/Qwen2.5-7B-Instruct-bf16 --problems 100 \
    --max-tokens 512 --fp16 --per-problem results/per_problem/fp16.jsonl
.venv/bin/python scripts/eval_gsm8k.py --model mlx-community/Qwen2.5-7B-Instruct-bf16 --problems 100 \
    --max-tokens 512 --alpha-high 3.0 --alpha-low 0.02 --groups 1,2,2,4 --protect-layers 0,27 \
    --per-problem results/per_problem/fixed.jsonl
.venv/bin/python scripts/mcnemar.py results/per_problem/fp16.jsonl results/per_problem/fixed.jsonl
```

Use `--offset 100000` on the perplexity scripts for a held-out Wikitext passage. Memory manager build:
see `CLAUDE.md` → Commands.

## How it was built

Developed with Claude Code. The kernels were written from the paper first, and the authors' CUDA
code was read only afterwards as a correctness check. That check found a real discrepancy: the
reference groups quantization along the head dimension, which the paper's prose doesn't describe.
