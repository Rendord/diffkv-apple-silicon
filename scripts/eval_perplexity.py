"""Teacher-forced perplexity through the KV cache.

Tokens are fed one at a time after a short prefill, so the cache is exercised exactly as it is during
decoding. A single full-sequence forward pass would measure the prompt phase and barely touch the
cache, which is the thing under test.

With no cache override this measures the FP16-KV baseline.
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
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-bf16"
WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")


def wikitext_text() -> str:
    path = hf_hub_download(WIKITEXT[0], WIKITEXT[1], repo_type="dataset")
    return "\n".join(pq.read_table(path).column("text").to_pylist())


def kv_cache_bytes(cache) -> int:
    """Live KV bytes across all layers -- the baseline the compression is measured against."""
    total = 0
    for c in cache:
        if getattr(c, "keys", None) is not None:
            n = c.offset
            for arr in (c.keys, c.values):
                total += int(np.prod(arr.shape[:2])) * n * arr.shape[-1] * arr.dtype.size
    return total


def perplexity(model, tokens: mx.array, prefill: int, report_every: int = 256):
    """Mean NLL over tokens after ``prefill``, stepping one token at a time."""
    cache = make_prompt_cache(model)

    logits = model(tokens[None, :prefill], cache=cache)
    mx.eval(logits)

    nll_sum = 0.0
    counted = 0
    start = time.time()

    for i in range(prefill, len(tokens)):
        target = tokens[i]
        logprobs = logits[0, -1].astype(mx.float32) - mx.logsumexp(logits[0, -1].astype(mx.float32))
        nll_sum += -float(logprobs[target])
        counted += 1

        logits = model(tokens[None, i : i + 1], cache=cache)
        mx.eval(logits)

        if counted % report_every == 0:
            ppl = float(np.exp(nll_sum / counted))
            rate = counted / (time.time() - start)
            print(f"  {counted:>6} tokens  ppl {ppl:>8.3f}  {rate:>5.1f} tok/s", flush=True)

    return nll_sum / counted, counted, cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--prefill", type=int, default=64)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--offset", type=int, default=0,
                    help="first Wikitext token of the evaluated window, for held-out passages")
    args = ap.parse_args()

    model, tok = load(args.model)
    ids = tok.encode(wikitext_text())[args.offset : args.offset + args.tokens]
    tokens = mx.array(ids)

    print(f"{args.model}")
    print(f"{len(ids)} tokens, prefill {args.prefill}, FP16-KV baseline\n")

    mean_nll, counted, cache = perplexity(model, tokens, args.prefill)
    ppl = float(np.exp(mean_nll))
    kv_bytes = kv_cache_bytes(cache)

    print(f"\nperplexity     : {ppl:.4f}  (mean NLL {mean_nll:.4f} over {counted} tokens)")
    print(f"KV cache       : {kv_bytes / 2**20:.2f} MiB at {len(ids)} tokens")
    print(f"               : {kv_bytes / len(ids):.0f} bytes/token across all layers")
    print(f"peak GPU memory: {mx.get_peak_memory() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
