export HF_HUB_DISABLE_XET=1
M=mlx-community/Qwen2.5-7B-Instruct-bf16
for cfg in "1.0 0,27" "3.0 0,27" "1.0 0,1,3,13,19,27"; do
  set -- ${=cfg}
  echo "== 7B full policy a_h=$1, protected layers $2"
  .venv/bin/python scripts/eval_diffkv.py --model $M --tokens 1024 --prefill 512 --alpha-high $1 \
     --alpha-low 0.02 --groups 1,2,2,4 --protect-layers $2 2>&1 | grep -E "^perplexity|^tiers|^ratio"
done
echo DONE
