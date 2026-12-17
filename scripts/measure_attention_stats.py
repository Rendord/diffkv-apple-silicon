"""Measure the attention-score statistics DiffKV's key/value asymmetry depends on.

The paper justifies spending more bits on keys with two numbers measured on Llama3-8B: attention
scores span seven orders of magnitude, value norms at most two. Our NumPy reference found the
asymmetry only holds above roughly four decades of score spread, and inverts below it -- so whether
the design applies to this model is an empirical question, not an assumption.

Run with no arguments to measure Qwen2.5-1.5B over Wikitext.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from mlx_lm import load

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-bf16"
WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")


def wikitext_text() -> str:
    path = hf_hub_download(WIKITEXT[0], WIKITEXT[1], repo_type="dataset")
    return "\n".join(pq.read_table(path).column("text").to_pylist())


def collect_qkv(model, tokens: mx.array):
    """Run the model, capturing the exact q/k/v tensors attention is computed over.

    Intercepts ``mx.fast.scaled_dot_product_attention`` rather than reading the KV cache, so the
    queries are real post-RoPE queries and not a stand-in. These are also precisely the tensors the
    quantizer will see.
    """
    captured = []
    original = mx.fast.scaled_dot_product_attention

    def spy(q, k, v, *, scale, mask=None, **kwargs):
        captured.append((
            np.array(q.astype(mx.float32))[0],
            np.array(k.astype(mx.float32))[0],
            np.array(v.astype(mx.float32))[0],
            float(scale),
        ))
        return original(q, k, v, scale=scale, mask=mask, **kwargs)

    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    mx.fast.scaled_dot_product_attention = spy
    try:
        out = model(tokens[None], cache=cache)
        mx.eval(out)
    finally:
        mx.fast.scaled_dot_product_attention = original

    return captured


def score_decades(q: np.ndarray, k: np.ndarray, scale: float, group: int) -> float:
    """Median, over query heads, of the decades spanned by the final query's attention scores."""
    n_q_heads = q.shape[0]
    spans = []
    for qh in range(n_q_heads):
        logits = (q[qh, -1] @ k[qh // group].T) * scale
        p = np.exp(logits - logits.max())
        p /= p.sum()
        nz = p[p > 1e-38]
        if nz.size > 1:
            spans.append(np.log10(nz.max() / nz.min()))
    return float(np.median(spans))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    model, tok = load(args.model)
    ids = tok.encode(wikitext_text())[: args.tokens]
    tokens = mx.array(ids)
    print(f"{args.model}\n{len(ids)} tokens of Wikitext\n")

    layers = collect_qkv(model, tokens)
    n_layers = len(layers)
    cfg = model.model.layers[0].self_attn
    group = cfg.n_heads // cfg.n_kv_heads

    all_v = np.concatenate([v.reshape(-1, v.shape[-1]) for _, _, v, _ in layers])
    all_k = np.concatenate([k.reshape(-1, k.shape[-1]) for _, k, _, _ in layers])
    v_norms = np.linalg.norm(all_v, axis=-1)
    v_decades = np.log10(v_norms.max() / max(v_norms[v_norms > 0].min(), 1e-30))

    print(f"{'layer':>6} {'score decades':>14} {'|k|max':>10} {'|v|max':>10}")
    decades = []
    for i, (q, k, v, scale) in enumerate(layers):
        d = score_decades(q, k, scale, group)
        decades.append(d)
        if i % max(1, n_layers // 8) == 0 or i == n_layers - 1:
            print(f"{i:>6} {d:>14.1f} {np.abs(k).max():>10.1f} {np.abs(v).max():>10.1f}")

    median = float(np.median(decades))
    print(f"\nscore spread : median {median:.1f} decades, "
          f"max {np.max(decades):.1f}, min {np.min(decades):.1f}")
    print(f"value norms  : {v_decades:.1f} decades")
    print("paper (Llama3-8B): scores ~7 decades, value norms <=2")

    print(f"\nmax |k| = {np.abs(all_k).max():.1f}, max |v| = {np.abs(all_v).max():.1f} "
          f"(FP16 metadata limit 65504)")

    if median > 4.0:
        print(f"\n=> {median:.1f} decades is above the ~4-decade crossover: the K>V asymmetry applies.")
    else:
        print(f"\n=> {median:.1f} decades is at or below the ~4-decade crossover. The asymmetry may "
              f"not hold for this model; re-check before trusting K8V4 over K4V8.")


if __name__ == "__main__":
    main()
