"""End-to-end DiffKV measurement: perplexity and KV footprint against the FP16 baseline.

Protocol, following the paper's two phases. Prefill runs through ordinary exact attention while the
score matrix is captured; those scores tier every prompt token and the cache is compressed. The
remaining tokens are then teacher-forced one at a time through the packed cache via the Metal
kernels, with each step's scores feeding importance accumulation and Algorithm 1 demotion.

Page counts come from applying the unified-page layout to the *measured* tier assignment, not from a
live GPU allocator -- partial-page waste is modelled, allocator fragmentation is not.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from mlx_lm import load
import mlx_lm.models.base as mlx_base

from diffkv_metal.cache import DiffKVCache
from diffkv_ref import Tier, account, fp16_bytes_per_token, make_page_config, token_scores

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-bf16"
WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")


def wikitext_text() -> str:
    path = hf_hub_download(WIKITEXT[0], WIKITEXT[1], repo_type="dataset")
    return "\n".join(pq.read_table(path).column("text").to_pylist())


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def prefill_with_capture(model, tokens: mx.array, caches):
    """Run the prompt phase, returning per-layer causal attention probabilities and the logits."""
    captured = []
    original = mx.fast.scaled_dot_product_attention

    def spy(q, k, v, *, scale, mask=None, **kwargs):
        captured.append((np.array(q.astype(mx.float32))[0], np.array(k.astype(mx.float32))[0], float(scale)))
        return original(q, k, v, scale=scale, mask=mask, **kwargs)

    mx.fast.scaled_dot_product_attention = spy
    try:
        logits = model(tokens[None], cache=caches)
        mx.eval(logits)
    finally:
        mx.fast.scaled_dot_product_attention = original

    probs = []
    for q, k, scale in captured:
        n_q_heads, n, dim = q.shape
        group = n_q_heads // k.shape[0]
        causal = np.arange(n)[None, :] > np.arange(n)[:, None]
        layer = np.empty((n_q_heads, n, n), dtype=np.float32)
        for qh in range(n_q_heads):
            logit = (q[qh] @ k[qh // group].T) * scale
            logit[causal] = -np.inf
            layer[qh] = softmax_rows(logit)
        probs.append(layer)
    return probs, logits


def install_diffkv_sdpa():
    """Route attention to the packed kernel once a cache has been compressed."""
    original = mlx_base.scaled_dot_product_attention

    def dispatch(queries, keys, values, cache, scale, mask=None, sinks=None):
        if isinstance(cache, DiffKVCache) and cache.is_compressed:
            return cache.attend(queries, scale)
        return original(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)

    mlx_base.scaled_dot_product_attention = dispatch

    # The model module imported the symbol directly, so patch that binding too.
    import mlx_lm.models.qwen2 as qwen2
    qwen2.scaled_dot_product_attention = dispatch
    return original


def measure(model, tokens, prefill, alpha_high, alpha_low, window, enable_low, page_bytes,
            high_bits=(8, 4), low_bits=(4, 2), high_groups=(1, 2), low_groups=(2, 4),
            protect_layers=frozenset()):
    n_layers = len(model.model.layers)
    attn = model.model.layers[0].self_attn
    group = attn.n_heads // attn.n_kv_heads
    head_dim = attn.q_proj.weight.shape[0] // attn.n_heads

    caches = [
        DiffKVCache(alpha_high, alpha_low, window=window,
                    enable_low_tier=enable_low and i not in protect_layers,
                    high_bits=high_bits, low_bits=low_bits,
                    high_groups=high_groups, low_groups=low_groups)
        for i in range(n_layers)
    ]

    print(f"prefill {prefill} tokens ...", flush=True)
    probs, logits = prefill_with_capture(model, tokens[:prefill], caches)

    for cache, layer_probs in zip(caches, probs):
        cache.assign_initial_tiers(token_scores(layer_probs, group))
        cache.compress()
    del probs
    print("compressed\n", flush=True)

    nll_sum, counted = 0.0, 0
    start = time.time()

    for i in range(prefill, len(tokens)):
        lp = logits[0, -1].astype(mx.float32)
        nll_sum += -float((lp - mx.logsumexp(lp))[tokens[i]])
        counted += 1

        logits = model(tokens[None, i : i + 1], cache=caches)
        mx.eval(logits)

        if counted % 128 == 0:
            print(f"  {counted:>5} tokens  ppl {np.exp(nll_sum / counted):>8.3f}  "
                  f"{counted / (time.time() - start):>4.1f} tok/s", flush=True)

    cfg = make_page_config(head_dim, page_bytes=page_bytes, high_bits=high_bits,
                           low_bits=low_bits, high_groups=high_groups, low_groups=low_groups)
    total_alloc = 0
    counts = {"high": 0, "low": 0, "pruned": 0}
    for cache in caches:
        report = account(cache.tiers, cfg, n_layers=1)
        total_alloc += report.allocated_bytes
        for key, value in cache.tier_counts().items():
            counts[key] += value

    n_tokens = caches[0].tiers.shape[1]
    baseline = fp16_bytes_per_token(head_dim) * n_tokens * attn.n_kv_heads * n_layers
    return {
        "ppl": float(np.exp(nll_sum / counted)),
        "counted": counted,
        "n_tokens": n_tokens,
        "allocated": total_alloc,
        "baseline": baseline,
        "counts": counts,
        "head_dim": head_dim,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--prefill", type=int, default=512)
    ap.add_argument("--alpha-high", type=float, default=1.0)
    ap.add_argument("--alpha-low", type=float, default=0.02)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--no-low-tier", action="store_true")
    ap.add_argument("--key-bits", type=int, default=8)
    ap.add_argument("--value-bits", type=int, default=4)
    ap.add_argument("--low-key-bits", type=int, default=4)
    ap.add_argument("--low-value-bits", type=int, default=2)
    ap.add_argument("--groups", type=str, default="1,2,2,4",
                    help="k_high,v_high,k_low,v_low quantization groups (paper: 1,2,2,4)")
    ap.add_argument("--page-bytes", type=int, default=4096)
    ap.add_argument("--protect-layers", type=str, default="",
                    help="comma-separated layer indices kept at the high tier for every token")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--offset", type=int, default=0,
                    help="first Wikitext token of the evaluated window, for held-out passages")
    args = ap.parse_args()

    g = [int(x) for x in args.groups.split(",")]
    model, tok = load(args.model)
    ids = tok.encode(wikitext_text())[args.offset : args.offset + args.tokens]
    install_diffkv_sdpa()

    print(f"{args.model}")
    print(f"K{args.key_bits}V{args.value_bits} groups={args.groups}  alpha_high={args.alpha_high} "
          f"alpha_low={args.alpha_low} window={args.window} "
          f"low_tier={'off' if args.no_low_tier else 'on'} protect={args.protect_layers or '-'}\n")

    r = measure(model, mx.array(ids), args.prefill, args.alpha_high, args.alpha_low,
                args.window, not args.no_low_tier, args.page_bytes,
                high_bits=(args.key_bits, args.value_bits),
                low_bits=(args.low_key_bits, args.low_value_bits),
                high_groups=(g[0], g[1]), low_groups=(g[2], g[3]),
                protect_layers=frozenset(int(x) for x in args.protect_layers.split(",") if x))

    total = sum(r["counts"].values())
    ratio = r["allocated"] / r["baseline"]
    print(f"\nperplexity : {r['ppl']:.4f}  over {r['counted']} tokens")
    print(f"tiers      : high {r['counts']['high'] / total:.1%}  "
          f"low {r['counts']['low'] / total:.1%}  pruned {r['counts']['pruned'] / total:.1%}")
    print(f"KV cache   : {r['allocated'] / 2**20:.2f} MiB vs {r['baseline'] / 2**20:.2f} MiB FP16")
    print(f"ratio      : {ratio:.1%} of FP16  ({1 / ratio:.2f}x compression)")
    print(f"peak GPU   : {mx.get_peak_memory() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
