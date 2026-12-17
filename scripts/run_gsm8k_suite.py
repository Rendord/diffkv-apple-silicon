"""Run the GSM8K comparison across cache configurations.

Results append to results/gsm8k.md after each config, so a crash or a cleared /tmp cannot take the
whole run with it.
"""
import json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N = sys.argv[1] if len(sys.argv) > 1 else "100"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "mlx-community/Qwen2.5-1.5B-Instruct-bf16"
TAG = MODEL.split("/")[-1]
OUT = ROOT / "results" / f"gsm8k-{TAG}.md"
RAW = ROOT / "results" / f"gsm8k-{TAG}.jsonl"
PER = ROOT / "results" / "per_problem"
PER.mkdir(parents=True, exist_ok=True)

RUNS = [
    ("FP16 baseline",             ["--fp16"]),
    ("K8V4 only (a_l=0.02)",      ["--no-low-tier", "--alpha-low", "0.02"]),
    ("K8V4/K8V2 a_h=0.2",         ["--alpha-high", "0.2", "--alpha-low", "0.02",
                                   "--low-key-bits", "8", "--low-value-bits", "2"]),
    ("K8V4/K4V2 a_h=1.0 (paper)", ["--alpha-high", "1.0", "--alpha-low", "0.02"]),
]

header = f"# GSM8K — {TAG}, {N} problems, greedy, max 256 new tokens\n\n"
header += "| config | accuracy | KV ratio | minutes |\n| --- | --- | --- | --- |\n"
OUT.write_text(header)

for name, flags in RUNS:
    t = time.time()
    r = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/eval_gsm8k.py"),
         "--problems", N, "--max-tokens", "256", "--model", MODEL,
         "--per-problem", str(PER / f"{TAG}--{name.split(' (')[0].replace(' ', '_').replace('/', '-')}.jsonl")]
        + flags,
        capture_output=True, text=True, cwd=ROOT,
    )
    acc = re.search(r"^accuracy : ([\d.]+)%", r.stdout, re.M)
    rat = re.search(r"^KV ratio : ([\d.]+)%", r.stdout, re.M)
    mins = (time.time() - t) / 60

    if acc and rat:
        row = f"| {name} | {acc.group(1)}% | {rat.group(1)}% | {mins:.1f} |\n"
        rec = {"config": name, "accuracy": float(acc.group(1)),
               "kv_ratio": float(rat.group(1)), "minutes": round(mins, 1)}
    else:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1][:80] if (r.stderr or r.stdout) else "?"
        row = f"| {name} | FAILED | — | {mins:.1f} |\n"
        rec = {"config": name, "error": tail, "minutes": round(mins, 1)}

    with OUT.open("a") as f:
        f.write(row)
    with RAW.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(row.strip(), flush=True)

print(f"\nwritten to {OUT}")
