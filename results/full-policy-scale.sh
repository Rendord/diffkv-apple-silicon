export HF_HUB_DISABLE_XET=1
PY=.venv/bin/python
for M in mlx-community/Qwen2.5-1.5B-Instruct-bf16 mlx-community/Qwen2.5-7B-Instruct-bf16; do
  echo "\n### $M  full policy K8V4/K4V2 groups 1,2,2,4, a_l=0.02 (1024 tok, prefill 512)"
  for AH in 0.05 0.2 1.0 3.0; do
    echo "a_h=$AH"
    $PY scripts/eval_diffkv.py --model $M --tokens 1024 --prefill 512 \
       --alpha-high $AH --alpha-low 0.02 --groups 1,2,2,4 2>&1 | grep -E "^perplexity|^tiers|^ratio"
  done
done
echo "\n### 7B GSM8K full policy a_h=1.0 x10"
rm -f results/per_problem/ablation-7B-full-ah1.jsonl
$PY scripts/eval_gsm8k.py --model mlx-community/Qwen2.5-7B-Instruct-bf16 --problems 10 \
   --alpha-high 1.0 --alpha-low 0.02 --groups 1,2,2,4 \
   --per-problem results/per_problem/ablation-7B-full-ah1.jsonl 2>&1 | grep -E "^accuracy|^KV ratio"
echo DONE
