"""Median decode-step latency for Qwen2.5-1.5B at batch 1 with the stock FP16 KV cache.

Context for the memory-manager benchmark: management cost as a share of one step (Fig. 13b).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-bf16"
PROMPT, STEPS, WARMUP = 1024, 64, 8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="results/decode-step.json")
    args = ap.parse_args()

    model, _ = load(args.model)
    cache = make_prompt_cache(model)
    prompt = mx.random.randint(0, 1000, (1, PROMPT), key=mx.random.key(0))
    logits = model(prompt, cache=cache)
    token = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(token)

    times = []
    for step in range(WARMUP + STEPS):
        t0 = time.perf_counter()
        logits = model(token, cache=cache)
        token = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(token)
        if step >= WARMUP:
            times.append((time.perf_counter() - t0) * 1e3)

    times.sort()
    out = {
        "model": args.model,
        "prompt": PROMPT,
        "steps": STEPS,
        "median_ms": statistics.median(times),
        "p90_ms": times[int(0.9 * (len(times) - 1))],
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
