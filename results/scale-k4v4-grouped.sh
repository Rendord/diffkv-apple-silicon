export HF_HUB_DISABLE_XET=1
PY=.venv/bin/python
M7=mlx-community/Qwen2.5-7B-Instruct-bf16
F='Fetching|Warning|Token indices|warn:|bun-darwin|tok/s'
echo "### 7B per-layer error, 1 group vs paper grouping"
$PY scripts/measure_layer_error.py --model $M7 --configs K4V4 K4V4:2,2 K8V2 K8V2:1,4 2>&1 | grep -vE "$F"
echo "\n### 7B ppl K4V4 groups 2,2 (1024 tok, prefill 512)"
$PY scripts/eval_diffkv.py --model $M7 --tokens 1024 --prefill 512 --no-low-tier --alpha-low 0.02 \
   --key-bits 4 --value-bits 4 --groups 2,2,2,4 2>&1 | grep -E "^perplexity|^ratio"
echo "\n### 7B GSM8K K4V4 groups 2,2 x10"
rm -f results/per_problem/ablation-7B-K4V4-g22.jsonl
$PY scripts/eval_gsm8k.py --model $M7 --problems 10 --no-low-tier --alpha-low 0.02 \
   --key-bits 4 --value-bits 4 --groups 2,2,2,4 \
   --per-problem results/per_problem/ablation-7B-K4V4-g22.jsonl 2>&1 | grep -E "^accuracy|^KV ratio"
echo DONE
