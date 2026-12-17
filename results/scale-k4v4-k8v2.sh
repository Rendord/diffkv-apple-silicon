export HF_HUB_DISABLE_XET=1
PY=.venv/bin/python
F='Fetching|Warning|Token indices|warn:|bun-darwin|tok/s'
M7=mlx-community/Qwen2.5-7B-Instruct-bf16
M15=mlx-community/Qwen2.5-1.5B-Instruct-bf16
echo "### 7B per-layer error"
$PY scripts/measure_layer_error.py --model $M7 2>&1 | grep -vE "$F"
for M in $M15 $M7; do
  echo "\n### ppl $M (1024 tok, prefill 512)"
  $PY scripts/eval_perplexity.py --model $M --tokens 1024 --prefill 512 2>&1 | grep "^perplexity"
  for kv in "4 4" "8 2"; do
    set -- ${=kv}
    echo "K$1V$2:"; $PY scripts/eval_diffkv.py --model $M --tokens 1024 --prefill 512 --no-low-tier \
      --alpha-low 0.02 --key-bits $1 --value-bits $2 --groups 1,1,1,1 2>&1 | grep -E "^perplexity|^ratio"
  done
done
for kv in "4 4" "8 2"; do
  set -- ${=kv}
  echo "\n### 7B GSM8K K$1V$2 x10"
  rm -f results/per_problem/ablation-7B-K$1V$2-g1.jsonl
  $PY scripts/eval_gsm8k.py --model $M7 --problems 10 --no-low-tier --alpha-low 0.02 \
     --key-bits $1 --value-bits $2 --groups 1,1,1,1 \
     --per-problem results/per_problem/ablation-7B-K$1V$2-g1.jsonl 2>&1 | grep -E "^accuracy|^KV ratio"
done
echo "\n### 7B GSM8K FP16 x10"
rm -f results/per_problem/ablation-7B-FP16.jsonl
$PY scripts/eval_gsm8k.py --model $M7 --problems 10 --fp16 --per-problem results/per_problem/ablation-7B-FP16.jsonl 2>&1 | grep -E "^accuracy"
echo DONE
