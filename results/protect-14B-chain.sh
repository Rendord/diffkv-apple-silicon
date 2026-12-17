export HF_HUB_DISABLE_XET=1
PY=.venv/bin/python
F='Fetching|Warning|Token indices|warn:|bun-darwin|tok/s'
M7=mlx-community/Qwen2.5-7B-Instruct-bf16
M14=mlx-community/Qwen2.5-14B-Instruct-bf16
echo "### 7B GSM8K full policy a_h=3.0 protect 0,27 x10"
rm -f results/per_problem/ablation-7B-full-ah3-p0_27.jsonl
$PY scripts/eval_gsm8k.py --model $M7 --problems 10 --alpha-high 3.0 --alpha-low 0.02 --groups 1,2,2,4 \
   --protect-layers 0,27 --per-problem results/per_problem/ablation-7B-full-ah3-p0_27.jsonl 2>&1 | grep -E "^accuracy|^KV ratio"
echo "\n### 14B key bias per layer"
$PY -c "
import mlx.core as mx
from mlx_lm import load
m,_=load('$M14'); b=[float(mx.abs(l.self_attn.k_proj.bias).max()) for l in m.model.layers]
print('median', round(sorted(b)[len(b)//2],1), 'layers>30:', [(i,round(x)) for i,x in enumerate(b) if x>30])" 2>&1 | grep -vE "$F"
echo "\n### 14B baseline ppl"
$PY scripts/eval_perplexity.py --model $M14 --tokens 1024 --prefill 512 2>&1 | grep -E "^perplexity|^peak"
for AH in 1.0 3.0; do
  echo "\n### 14B full policy a_h=$AH, as published"
  $PY scripts/eval_diffkv.py --model $M14 --tokens 1024 --prefill 512 --alpha-high $AH --alpha-low 0.02 \
     --groups 1,2,2,4 2>&1 | grep -E "^perplexity|^tiers|^ratio"
done
echo "\n### 14B diagnosis"
$PY scripts/diagnose_low_tier.py --model $M14 --n-queries 16 2>&1 | grep -vE "$F"
echo DONE
