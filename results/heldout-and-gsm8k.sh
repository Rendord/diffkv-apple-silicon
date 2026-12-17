export HF_HUB_DISABLE_XET=1
PY=.venv/bin/python
M15=mlx-community/Qwen2.5-1.5B-Instruct-bf16; P15=0
M7=mlx-community/Qwen2.5-7B-Instruct-bf16;   P7=0,27
M14=mlx-community/Qwen2.5-14B-Instruct-bf16; P14=
W="--tokens 1024 --prefill 512"
G="--alpha-low 0.02 --groups 1,2,2,4"
for OFF in 100000 200000; do
  for pair in "$M15 $P15" "$M7 $P7" "$M14 -"; do
    set -- ${=pair}; M=$1; P=$2
    echo "\n### offset $OFF  ${M##*/}"
    echo "baseline:"; $PY scripts/eval_perplexity.py --model $M ${=W} --offset $OFF 2>&1 | grep "^perplexity"
    echo "full policy a_h=1, unprotected:"; $PY scripts/eval_diffkv.py --model $M ${=W} --offset $OFF --alpha-high 1.0 ${=G} 2>&1 | grep -E "^perplexity|^ratio"
    if [ "$P" != "-" ]; then
      echo "full policy a_h=3, protect $P:"; $PY scripts/eval_diffkv.py --model $M ${=W} --offset $OFF --alpha-high 3.0 ${=G} --protect-layers $P 2>&1 | grep -E "^perplexity|^ratio"
    else
      echo "full policy a_h=3, unprotected:"; $PY scripts/eval_diffkv.py --model $M ${=W} --offset $OFF --alpha-high 3.0 ${=G} 2>&1 | grep -E "^perplexity|^ratio"
    fi
  done
done
echo "\nHELDOUT DONE"
echo "\n### 7B GSM8K x100: unquantized"
rm -f results/per_problem/7B-fp16-100.jsonl results/per_problem/7B-full-ah3-p0_27-100.jsonl
$PY scripts/eval_gsm8k.py --model $M7 --problems 100 --fp16 --per-problem results/per_problem/7B-fp16-100.jsonl 2>&1 | grep -E "^accuracy"
echo "\n### 7B GSM8K x100: full policy a_h=3, protect 0,27"
$PY scripts/eval_gsm8k.py --model $M7 --problems 100 --alpha-high 3.0 ${=G} --protect-layers $P7 \
   --per-problem results/per_problem/7B-full-ah3-p0_27-100.jsonl 2>&1 | grep -E "^accuracy|^KV ratio"
echo "\n### McNemar"
$PY scripts/mcnemar.py results/per_problem/7B-fp16-100.jsonl results/per_problem/7B-full-ah3-p0_27-100.jsonl
echo DONE
