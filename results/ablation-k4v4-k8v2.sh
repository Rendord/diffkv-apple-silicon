export HF_HUB_DISABLE_XET=1
for kv in "4 4" "8 2"; do
  set -- ${=kv}
  .venv/bin/python scripts/eval_gsm8k.py --problems 10 --no-low-tier --alpha-low 0.02 \
     --key-bits $1 --value-bits $2 --groups 1,1,1,1 \
     --per-problem results/per_problem/ablation-K$1V$2-g1.jsonl 2>&1 | grep -E "^config|^accuracy|^KV ratio"
done
echo DONE
