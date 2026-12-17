"""Why does a small low-precision tier break Qwen2.5?

Two measurements on captured q/k/v, every layer seeing exact inputs:

1. Attention theft. Tier the first 512 tokens with the paper's policy, then for later queries
   compare the attention mass landing on low-tier tokens with exact keys, with 4-bit low-tier keys,
   and with 8-bit low-tier keys (control). If coarse keys lift ignored tokens, the 4-bit column
   jumps and the 8-bit column does not.
2. Key outlier channels. Per-channel mean |k|, the ratio of the largest channel to the median, and
   the key projection bias. A few dominant channels set the quantization scale for every channel
   in their group.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx
import numpy as np
from mlx_lm import load

from diffkv_ref import Tier, assign_tiers, roundtrip_grouped, token_scores
from eval_perplexity import wikitext_text
from measure_layer_error import capture_qkv

PREFILL = 512


def causal_probs(q, k, scale, n):
    n_q, group = q.shape[0], q.shape[0] // k.shape[0]
    mask = np.arange(n)[None, :] > np.arange(n)[:, None]
    out = np.empty((n_q, n, n), np.float32)
    for h in range(n_q):
        lg = (q[h, :n] @ k[h // group, :n].T) * scale
        lg[mask] = -np.inf
        e = np.exp(lg - lg.max(axis=1, keepdims=True))
        out[h] = e / e.sum(axis=1, keepdims=True)
    return out


def low_tier_mass(q, k_used, scale, low_mask, positions):
    """Mean attention mass on low-tier prefill tokens, and how often the top token is low-tier."""
    n_q, group = q.shape[0], q.shape[0] // k_used.shape[0]
    mass, top = [], []
    for pos in positions:
        for h in range(n_q):
            kv = h // group
            lg = (q[h, pos] @ k_used[kv, : pos + 1].T) * scale
            p = np.exp(lg - lg.max())
            p /= p.sum()
            low = low_mask[kv]
            mass.append(p[:PREFILL][low].sum())
            top.append(bool(np.argmax(p) < PREFILL and low[np.argmax(p)]))
    return float(np.mean(mass)), float(np.mean(top))


def quantize_keys(k, tiers, low_key_bits, low_key_groups):
    """Prefill keys at their tier's key precision; later keys at 8-bit, as decode appends them."""
    out = roundtrip_grouped(k.reshape(-1, k.shape[-1]), 8, 1).reshape(k.shape)
    low = np.zeros(k.shape[:2], bool)
    low[:, :PREFILL] = tiers == Tier.LOW
    if low.any():
        out[low] = roundtrip_grouped(k[low], low_key_bits, low_key_groups)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--alpha-high", type=float, default=1.0)
    ap.add_argument("--alpha-low", type=float, default=0.02)
    ap.add_argument("--n-queries", type=int, default=32)
    args = ap.parse_args()

    model, tok = load(args.model)
    ids = tok.encode(wikitext_text())[: args.tokens]
    layers = capture_qkv(model, mx.array(ids))
    positions = np.linspace(PREFILL, len(ids) - 1, args.n_queries).astype(int)

    print(f"{args.model}\nalpha_h={args.alpha_high} alpha_low={args.alpha_low}, "
          f"tiers from {PREFILL}-token prefill, {args.n_queries} later queries\n")
    print("1. Attention mass on low-tier tokens (and share of queries whose top token is low-tier)")
    print(f"{'layer':>5} {'low %':>6} {'exact':>14} {'K4 low keys':>14} {'K8 low keys':>14}")

    rows = []
    for i, (q, k, v, s) in enumerate(layers):
        group = q.shape[0] // k.shape[0]
        scores = token_scores(causal_probs(q, k, s, PREFILL), group)
        tiers = assign_tiers(scores, args.alpha_high, args.alpha_low)
        low = tiers == Tier.LOW

        exact = low_tier_mass(q, k, s, low, positions)
        k4 = low_tier_mass(q, quantize_keys(k, tiers, 4, 2), s, low, positions)
        k8 = low_tier_mass(q, quantize_keys(k, tiers, 8, 1), s, low, positions)
        rows.append((low.mean(), exact, k4, k8))
        if i % max(1, len(layers) // 7) == 0 or i == len(layers) - 1:
            f = lambda m: f"{m[0]:>6.1%} ({m[1]:>4.0%})"
            print(f"{i:>5} {low.mean():>6.0%} {f(exact):>14} {f(k4):>14} {f(k8):>14}")

    arr = np.array([(r[0], r[1][0], r[2][0], r[3][0], r[1][1], r[2][1], r[3][1]) for r in rows])
    m = arr.mean(axis=0)
    print(f"{'mean':>5} {m[0]:>6.0%} {m[1]:>6.1%} ({m[4]:>4.0%}) {m[2]:>6.1%} ({m[5]:>4.0%}) "
          f"{m[3]:>6.1%} ({m[6]:>4.0%})")

    print("\n2. Key channel outliers")
    print(f"{'layer':>5} {'max/median channel |k|':>24} {'top-4 channels share':>21} {'|k_proj bias| max':>18}")
    ratios = []
    for i, (q, k, v, s) in enumerate(layers):
        chan = np.abs(k).mean(axis=1)                        # [kv_heads, head_dim]
        ratio = float(np.median(chan.max(axis=1) / np.median(chan, axis=1)))
        energy = (k ** 2).mean(axis=1)
        top4 = float(np.median(np.sort(energy, axis=1)[:, -4:].sum(axis=1) / energy.sum(axis=1)))
        bias = getattr(model.model.layers[i].self_attn.k_proj, "bias", None)
        bmax = float(mx.abs(bias).max()) if bias is not None else float("nan")
        ratios.append(ratio)
        if i % max(1, len(layers) // 7) == 0 or i == len(layers) - 1:
            print(f"{i:>5} {ratio:>24.1f} {top4:>21.0%} {bmax:>18.1f}")
    print(f"median max/median ratio across layers: {np.median(ratios):.1f}")


if __name__ == "__main__":
    main()
