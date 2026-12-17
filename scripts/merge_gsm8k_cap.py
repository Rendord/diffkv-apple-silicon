"""Merge a 256-token GSM8K run with 512-token re-runs of the problems that hit the cap.

Greedy decoding is deterministic, so a problem that stopped before the cap gives the same output at
any higher cap; replacing only the capped rows is equivalent to re-running everything at 512.
"""
import json, sys
base, rerun, out = sys.argv[1:4]
rows = {r["idx"]: r for r in map(json.loads, open(base))}
for r in map(json.loads, open(rerun)):
    rows[r["idx"]] = r
with open(out, "w") as f:
    for i in sorted(rows):
        f.write(json.dumps(rows[i]) + "\n")
print(f"{out}: {len(rows)} problems, {sum(r['correct'] for r in rows.values())} correct")
