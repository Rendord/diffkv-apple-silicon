"""Exact McNemar test on two per-problem GSM8K logs over the same problems."""
import json, sys
from math import comb

def load(path):
    return {r["idx"]: r["correct"] for r in map(json.loads, open(path))}

a, b = load(sys.argv[1]), load(sys.argv[2])
idx = sorted(set(a) & set(b))
both = sum(a[i] and b[i] for i in idx)
a_only = sum(a[i] and not b[i] for i in idx)
b_only = sum(b[i] and not a[i] for i in idx)
n = a_only + b_only
p = min(1.0, 2 * sum(comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2 ** n) if n else 1.0
print(f"problems {len(idx)}  A {sum(a[i] for i in idx)}  B {sum(b[i] for i in idx)}")
print(f"both right {both}  A only {a_only}  B only {b_only}  exact McNemar p = {p:.3f}")
