"""GSM8K accuracy through the DiffKV cache.

Perplexity measures next-token calibration over a passage; a task score measures whether the model
can still complete a multi-step chain of thought when its own earlier reasoning is what got
compressed. Generation-based evaluation exercises the cache far harder than teacher forcing, because
errors feed back into subsequent tokens.

With ``--fp16`` this measures the uncompressed baseline through the same harness.
"""

from __future__ import annotations

import argparse
import json
import re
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

from diffkv_metal.cache import DiffKVCache
from diffkv_ref import account, fp16_bytes_per_token, make_page_config, token_scores
from eval_diffkv import install_diffkv_sdpa, prefill_with_capture

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-bf16"
GSM8K = ("openai/gsm8k", "main/test-00000-of-00001.parquet")

PROMPT = (
    "Solve this grade school math problem. Reason step by step, then give the final "
    "numeric answer on its own last line in the form '#### <number>'.\n\nProblem: {q}"
)


def gsm8k_problems(limit: int):
    path = hf_hub_download(GSM8K[0], GSM8K[1], repo_type="dataset")
    table = pq.read_table(path)
    qs = table.column("question").to_pylist()[:limit]
    answers = table.column("answer").to_pylist()[:limit]
    golds = [float(a.split("####")[-1].strip().replace(",", "")) for a in answers]
    return list(zip(qs, golds))


def extract_answer(text: str) -> float | None:
    """Last '#### n', else the last number in the completion."""
    hashed = re.findall(r"####\s*(-?[\d,]*\.?\d+)", text)
    candidates = hashed or re.findall(r"(-?[\d,]*\.?\d+)", text)
    if not candidates:
        return None
    try:
        return float(candidates[-1].replace(",", ""))
    except ValueError:
        return None


def generate(model, tok, prompt_ids, caches, max_tokens: int, eos_ids, compress_fn=None):
    """Greedy decode. ``compress_fn`` runs once after prefill, before the first generated token."""
    tokens = mx.array(prompt_ids)

    if compress_fn is not None:
        logits = compress_fn(tokens, caches)
    else:
        logits = model(tokens[None], cache=caches)
        mx.eval(logits)

    out = []
    for _ in range(max_tokens):
        nxt = int(mx.argmax(logits[0, -1]))
        if nxt in eos_ids:
            break
        out.append(nxt)
        logits = model(mx.array([[nxt]]), cache=caches)
        mx.eval(logits)
    return out


def run(args):
    model, tok = load(args.model)
    n_layers = len(model.model.layers)
    attn = model.model.layers[0].self_attn
    group = attn.n_heads // attn.n_kv_heads
    head_dim = attn.q_proj.weight.shape[0] // attn.n_heads
    eos_ids = {tok.eos_token_id} | set(getattr(tok, "eos_token_ids", []) or [])

    if not args.fp16:
        install_diffkv_sdpa()

    problems = list(enumerate(gsm8k_problems(args.problems)))
    if args.only_idx:
        keep = {int(x) for x in args.only_idx.split(",")}
        problems = [p for p in problems if p[0] in keep]
    correct = 0
    ratios = []
    start = time.time()

    for i, (idx, (question, gold)) in enumerate(problems, 1):
        messages = [{"role": "user", "content": PROMPT.format(q=question)}]
        prompt_ids = tok.apply_chat_template(messages, add_generation_prompt=True)

        if args.fp16:
            caches = make_prompt_cache(model)
            compress_fn = None
        else:
            caches = [
                DiffKVCache(args.alpha_high, args.alpha_low, window=args.window,
                            high_bits=(args.key_bits, args.value_bits),
                            low_bits=(args.low_key_bits, args.low_value_bits),
                            high_groups=(args.g[0], args.g[1]),
                            low_groups=(args.g[2], args.g[3]),
                            enable_low_tier=not args.no_low_tier and i not in args.protect)
                for i in range(n_layers)
            ]

            def compress_fn(tokens, caches):
                probs, logits = prefill_with_capture(model, tokens, caches)
                for cache, layer_probs in zip(caches, probs):
                    cache.assign_initial_tiers(token_scores(layer_probs, group))
                    cache.compress()
                return logits

        completion = tok.decode(
            generate(model, tok, prompt_ids, caches, args.max_tokens, eos_ids, compress_fn)
        )
        got = extract_answer(completion)
        hit = got is not None and abs(got - gold) < 1e-4
        correct += hit
        if args.per_problem:
            with open(args.per_problem, "a") as f:
                f.write(json.dumps({"idx": idx, "gold": gold, "pred": got,
                                    "correct": bool(hit), "completion": completion}) + "\n")

        if not args.fp16:
            cfg = make_page_config(head_dim, high_bits=(args.key_bits, args.value_bits),
                                   low_bits=(args.low_key_bits, args.low_value_bits),
                                   high_groups=(args.g[0], args.g[1]),
                                   low_groups=(args.g[2], args.g[3]))
            alloc = 0
            for cache in caches:
                cache.finalize()
                alloc += account(cache.tiers, cfg, n_layers=1).allocated_bytes
            n_tok = caches[0].tiers.shape[1]
            base = fp16_bytes_per_token(head_dim) * n_tok * attn.n_kv_heads * n_layers
            ratios.append(alloc / base)

        if i % max(1, len(problems) // 10) == 0 or i == len(problems):
            rate = i / (time.time() - start)
            print(f"  {i:>3}/{len(problems)}  acc {correct / i:>6.1%}  "
                  f"{rate * 60:>4.1f} problems/min", flush=True)

    return correct / len(problems), (float(np.mean(ratios)) if ratios else 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--fp16", action="store_true", help="uncompressed baseline")
    ap.add_argument("--alpha-high", type=float, default=1.0)
    ap.add_argument("--alpha-low", type=float, default=0.02)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--no-low-tier", action="store_true")
    ap.add_argument("--key-bits", type=int, default=8)
    ap.add_argument("--value-bits", type=int, default=4)
    ap.add_argument("--low-key-bits", type=int, default=4)
    ap.add_argument("--low-value-bits", type=int, default=2)
    ap.add_argument("--groups", type=str, default="1,2,2,4")
    ap.add_argument("--only-idx", type=str, default="",
                    help="comma-separated problem indices to run, out of the first --problems")
    ap.add_argument("--protect-layers", type=str, default="",
                    help="comma-separated layer indices kept at the high tier for every token")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--per-problem", default=None,
                    help="append one JSON line per problem, for paired comparison across configs")
    args = ap.parse_args()
    args.g = [int(x) for x in args.groups.split(",")]
    args.protect = frozenset(int(x) for x in args.protect_layers.split(",") if x)

    label = "FP16 baseline" if args.fp16 else (
        f"K{args.key_bits}V{args.value_bits}"
        + ("" if args.no_low_tier else f"/K{args.low_key_bits}V{args.low_value_bits}")
        + f" groups={args.groups} a_h={args.alpha_high} a_l={args.alpha_low}"
        + (f" protect={args.protect_layers}" if args.protect_layers else "")
    )
    print(f"{args.model}\nGSM8K, {args.problems} problems, max {args.max_tokens} new tokens")
    print(f"config: {label}\n")

    acc, ratio = run(args)
    print(f"\naccuracy : {acc:.1%}")
    print(f"KV ratio : {ratio:.1%} of FP16")


if __name__ == "__main__":
    main()
