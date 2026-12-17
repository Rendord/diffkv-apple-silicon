"""Single-layer attention error for a set of K/V bit-width configurations.

For each layer, attention at the final query position is computed twice from the same captured
q/k/v: once with the unquantized cache and once with K and V quantized. Every layer sees exact
inputs, so each number is the error that layer's cache introduces in isolation; compounding across
layers is deliberately excluded. Reported value is the relative Frobenius error over all query heads,
averaged across layers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from diffkv_ref import relative_error, roundtrip_grouped
from eval_perplexity import wikitext_text

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-bf16"


def capture_qkv(model, tokens: mx.array):
    captured = []
    original = mx.fast.scaled_dot_product_attention

    def spy(q, k, v, *, scale, mask=None, **kwargs):
        captured.append((np.array(q.astype(mx.float32))[0], np.array(k.astype(mx.float32))[0],
                         np.array(v.astype(mx.float32))[0], float(scale)))
        return original(q, k, v, scale=scale, mask=mask, **kwargs)

    mx.fast.scaled_dot_product_attention = spy
    try:
        mx.eval(model(tokens[None], cache=make_prompt_cache(model)))
    finally:
        mx.fast.scaled_dot_product_attention = original
    return captured


def last_query_attention(q, k, v, scale):
    n_q, _, dim = q.shape
    group = n_q // k.shape[0]
    out = np.zeros((n_q, dim), np.float32)
    for h in range(n_q):
        logits = (q[h, -1] @ k[h // group].T) * scale
        p = np.exp(logits - logits.max())
        out[h] = (p / p.sum()) @ v[h // group]
    return out


def parse_config(text: str):
    """'K4V4' or 'K4V2:2,4' -> (key_bits, value_bits, key_groups, value_groups)."""
    name, _, groups = text.partition(":")
    kb, vb = name.upper().lstrip("K").split("V")
    kg, vg = (int(x) for x in groups.split(",")) if groups else (1, 1)
    return int(kb), int(vb), kg, vg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--configs", nargs="+", default=["K8V8", "K8V4", "K8V2", "K4V4", "K4V2"],
                    help="K<bits>V<bits>[:key_groups,value_groups]")
    args = ap.parse_args()

    model, tok = load(args.model)
    ids = tok.encode(wikitext_text())[: args.tokens]
    layers = capture_qkv(model, mx.array(ids))
    exact = [last_query_attention(q, k, v, s) for q, k, v, s in layers]

    print(f"{args.model}\n{len(ids)} tokens, last query position, {len(layers)} layers\n")
    print(f"{'config':<12} {'mean err':>9} {'min':>7} {'max':>7}")
    for text in args.configs:
        kb, vb, kg, vg = parse_config(text)
        errs = []
        for (q, k, v, s), ref in zip(layers, exact):
            k_hat = roundtrip_grouped(k.reshape(-1, k.shape[-1]), kb, kg).reshape(k.shape)
            v_hat = roundtrip_grouped(v.reshape(-1, v.shape[-1]), vb, vg).reshape(v.shape)
            errs.append(relative_error(ref, last_query_attention(q, k_hat, v_hat, s)))
        print(f"{text:<12} {np.mean(errs):>9.4f} {np.min(errs):>7.4f} {np.max(errs):>7.4f}")


if __name__ == "__main__":
    main()
