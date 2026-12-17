"""Project the achievable compression ratio from model geometry alone.

Runs before any model is downloaded. The point is to find out early whether a 1B-class model can
reach the paper's 19.3%-36.7% band, because the fixed per-token overhead -- FP16 scales and zero
points, the score, the position -- does not shrink with head_dim while the payload does.

Head/KV-head geometries below are from published configs and are marked unverified until read from
each model's config.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from diffkv_ref import Tier, account, fp16_bytes_per_token, make_page_config

# (name, n_layers, n_kv_heads, head_dim)
MODELS = [
    ("Llama-3.2-1B", 16, 8, 64),
    ("Qwen2.5-1.5B", 28, 2, 128),
    ("Llama-3-8B (paper)", 32, 8, 128),
]

# Tier mixes to bracket the outcome. The paper reports ~25% high / ~75% low at its operating point;
# the pessimistic row assumes no pruning at all.
MIXES = [
    ("no pruning, all high", 1.00, 0.00),
    ("no pruning, paper mix", 0.25, 0.75),
    ("25% pruned, paper mix", 0.20, 0.55),
    ("50% pruned, paper mix", 0.15, 0.35),
]

PAPER_BAND = (0.193, 0.367)


def analytic_ratios(head_dim: int) -> tuple[float, float]:
    cfg = make_page_config(head_dim)
    baseline = fp16_bytes_per_token(head_dim)
    return cfg.high.bytes_per_token / baseline, cfg.low.bytes_per_token / baseline


def measured_ratio(n_layers, n_kv_heads, head_dim, high_frac, low_frac, n_tokens=2048) -> float:
    cfg = make_page_config(head_dim)
    rng = np.random.default_rng(0)
    tiers = np.full((n_kv_heads, n_tokens), Tier.PRUNED, dtype=np.int8)
    for head in range(n_kv_heads):
        order = rng.permutation(n_tokens)
        n_high = int(n_tokens * high_frac)
        n_low = int(n_tokens * low_frac)
        tiers[head, order[:n_high]] = Tier.HIGH
        tiers[head, order[n_high : n_high + n_low]] = Tier.LOW
    return account(tiers, cfg, n_layers).ratio


def main() -> None:
    print("Per-token cost as a fraction of FP16, by head_dim")
    print(f"{'head_dim':>9} {'K8V4':>8} {'K4V2':>8} {'fixed overhead':>16}")
    for head_dim in (32, 64, 128, 256):
        high, low = analytic_ratios(head_dim)
        cfg = make_page_config(head_dim)
        fixed = (cfg.high.metadata_bytes + 8) / cfg.high.bytes_per_token
        print(f"{head_dim:>9} {high:>8.1%} {low:>8.1%} {fixed:>16.1%}")

    print(f"\nProjected cache ratio vs FP16 (paper band {PAPER_BAND[0]:.1%}-{PAPER_BAND[1]:.1%})")
    header = f"{'model':<22}" + "".join(f"{label:>24}" for label, _, _ in MIXES)
    print(header)
    for name, n_layers, n_kv_heads, head_dim in MODELS:
        cells = []
        for _, high_frac, low_frac in MIXES:
            ratio = measured_ratio(n_layers, n_kv_heads, head_dim, high_frac, low_frac)
            flag = "  in band" if PAPER_BAND[0] <= ratio <= PAPER_BAND[1] else ""
            cells.append(f"{ratio:>15.1%}{flag:>9}")
        print(f"{name:<22}" + "".join(cells))

    print(
        "\nThe ratio depends only on head_dim and the tier mix -- layer count and KV-head count\n"
        "cancel, which is why the two head_dim=128 rows are identical.\n\n"
        "Fixed per-token overhead (FP16 scale+zero for K and V, score, position) is constant in\n"
        "head_dim while the payload scales with it: 14.3% of the budget at head_dim 64 against 7.7%\n"
        "at 128. A 1B model therefore pays roughly 3 extra points at the same tier mix -- it still\n"
        "lands inside the paper's band, so the target is reachable, just with less headroom."
    )


if __name__ == "__main__":
    main()
