"""Summarise results/memmgr-bench.jsonl into results/memmgr-bench.md.

Crossover: the smallest batch at which the on-GPU manager's kernel time beats every CPU variant's
wall time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CPU = ("cpu-1", "cpu-8", "cpu-10")
VARIANTS = ("gpu", "gpu-sync", *CPU)
PHASES = ("prompt", "generation", "free")


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def fmt(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="results/memmgr-bench.jsonl")
    ap.add_argument("--decode", default="results/decode-step.json")
    ap.add_argument("--out", default="results/memmgr-bench.md")
    args = ap.parse_args()

    rows = load(args.bench)
    by_key = {(r["shape"], r["phase"], r["batch"], r["variant"]): r for r in rows}
    shapes = sorted({r["shape"] for r in rows if r["phase"] in PHASES})
    lines = [
        "# Memory-manager benchmark",
        "",
        "Median latency, microseconds; generation is per step. `gpu`: on-GPU, no round trip. "
        "`gpu-sync`: one round trip per operation. `cpu-N`: N CPU threads, including the round trip "
        "that hands the CPU GPU-produced inputs. `gpu kernel`: summed GPU execution time of the `gpu` "
        "variant's command buffers. Prompt length 1024.",
        "",
        "Crossover compares `gpu kernel` against the best CPU variant's wall time: in a decode "
        "pipeline the management kernels queue behind model kernels with no host wait, so their "
        "cost is GPU execution time, whereas the `gpu` wall-clock column includes one host wait "
        "per timed phase.",
        "",
    ]
    for shape in shapes:
        for phase in PHASES:
            batches = sorted({r["batch"] for r in rows if r["shape"] == shape and r["phase"] == phase})
            if not batches:
                continue
            lines += [f"## {shape}: {phase}", "",
                      "| batch | heads | " + " | ".join(VARIANTS) + " | gpu kernel |",
                      "|" + "---|" * (len(VARIANTS) + 3)]
            crossover = None
            for b in batches:
                cells = [by_key.get((shape, phase, b, v), {}).get("median_us") for v in VARIANTS]
                gpu_row = by_key.get((shape, phase, b, "gpu"), {})
                lines.append(f"| {b} | {gpu_row.get('n_heads', '—')} | "
                             + " | ".join(fmt(c) for c in cells)
                             + f" | {fmt(gpu_row.get('gpu_us'))} |")
                cpu = [c for c in cells[2:] if c is not None]
                kernel = gpu_row.get("gpu_us")
                if crossover is None and kernel is not None and cpu and kernel < min(cpu):
                    crossover = b
            verdict = f"batch {crossover}" if crossover else "none in range"
            lines += ["", f"Crossover (gpu kernel time beats every CPU variant): **{verdict}**", ""]

    rt = [r for r in rows if r["phase"] == "round_trip"]
    if rt:
        lines += ["## CPU↔GPU round trip", "",
                  f"Median {rt[0]['median_us']:.1f} µs, p90 {rt[0]['p90_us']:.1f} µs.", ""]

    payload = [r for r in rows if r["phase"] == "payload"]
    if payload:
        lines += ["## Payload writes (not part of Fig. 13)", "", "| shape | batch | median µs | GB/s |",
                  "|---|---|---|---|"]
        lines += [f"| {r['shape']} | {r['batch']} | {r['median_us']:.1f} | {r['gbps']:.1f} |" for r in payload]
        lines.append("")

    decode = Path(args.decode)
    if decode.exists():
        step_us = json.loads(decode.read_text())["median_ms"] * 1e3
        lines += ["## Share of one decode step (qwen2.5-1.5b, batch 1)", "",
                  f"Decode step: {step_us / 1e3:.2f} ms. Larger batches are not reported: this project "
                  "has no batched model step.", "", "| variant | generation µs/step | share of step |",
                  "|---|---|---|"]
        for v in VARIANTS:
            r = by_key.get(("qwen2.5-1.5b", "generation", 1, v))
            if r:
                lines.append(f"| {v} | {r['median_us']:.1f} | {100 * r['median_us'] / step_us:.2f}% |")
            if r and v == "gpu" and r.get("gpu_us") is not None:
                lines.append(f"| gpu kernel | {r['gpu_us']:.1f} | {100 * r['gpu_us'] / step_us:.2f}% |")
        lines.append("")

    Path(args.out).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
