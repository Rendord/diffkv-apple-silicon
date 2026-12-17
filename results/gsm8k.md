# GSM8K — 100 problems, greedy, max 256 new tokens

| config | accuracy | KV ratio | minutes |
| --- | --- | --- | --- |
| FP16 baseline | 53.0% | 100.0% | 6.1 |
| K8V4 only (a_l=0.02) | 56.0% | 42.8% | 39.9 |
| K8V4/K8V2 a_h=0.2 | 59.0% | 43.8% | 36.6 |
| K8V4/K4V2 a_h=1.0 (paper) | 0.0% | 38.6% | 39.2 |
