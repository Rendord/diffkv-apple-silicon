export HF_HUB_DISABLE_XET=1
PY=.venv/bin/python; M=mlx-community/Qwen2.5-7B-Instruct-bf16; D=results/per_problem
IDX=$(cat $D/7B-capped-idx.txt)
G="--alpha-low 0.02 --groups 1,2,2,4"
echo "### determinism check: problem 0 (uncapped), unquantized, 512-token cap"
rm -f $D/7B-determinism.jsonl
$PY scripts/eval_gsm8k.py --model $M --problems 100 --fp16 --max-tokens 512 --only-idx 0 --per-problem $D/7B-determinism.jsonl 2>&1 | grep "^accuracy"
$PY -c "
import json
a=[r for r in map(json.loads,open('$D/7B-fp16-100.jsonl')) if r['idx']==0][0]
b=json.loads(open('$D/7B-determinism.jsonl').readline())
print('identical output:', a['completion']==b['completion'])"
echo "\n### re-run capped problems, unquantized, 512"
rm -f $D/7B-fp16-rerun512.jsonl
$PY scripts/eval_gsm8k.py --model $M --problems 100 --fp16 --max-tokens 512 --only-idx $IDX --per-problem $D/7B-fp16-rerun512.jsonl 2>&1 | grep "^accuracy"
echo "\n### re-run capped problems, fixed policy, 512"
rm -f $D/7B-fixed-rerun512.jsonl
$PY scripts/eval_gsm8k.py --model $M --problems 100 --max-tokens 512 --alpha-high 3.0 ${=G} --protect-layers 0,27 --only-idx $IDX --per-problem $D/7B-fixed-rerun512.jsonl 2>&1 | grep -E "^accuracy|^KV ratio"
echo "\n### merged, McNemar"
$PY scripts/merge_gsm8k_cap.py $D/7B-fp16-100.jsonl $D/7B-fp16-rerun512.jsonl $D/7B-fp16-100-cap512.jsonl
$PY scripts/merge_gsm8k_cap.py $D/7B-full-ah3-p0_27-100.jsonl $D/7B-fixed-rerun512.jsonl $D/7B-fixed-100-cap512.jsonl
$PY scripts/mcnemar.py $D/7B-fp16-100-cap512.jsonl $D/7B-fixed-100-cap512.jsonl
echo DONE
