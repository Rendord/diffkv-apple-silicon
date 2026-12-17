#!/bin/zsh
# Quick timing + sanity pass on a new model before committing to a full suite.
# Usage: scripts/calibrate_model.sh <hf-model-id>
set -u
M=$1
T=${M##*/}
OUT=results/calibration-$T.log
export HF_HUB_DISABLE_XET=1
PY=.venv/bin/python
: > $OUT
step() { echo "\n### $1" >> $OUT; local s=$(date +%s); shift; "$@" 2>&1 | grep -vE "Fetching|Warning: You are|Token indices|warn: CPU|bun-darwin" >> $OUT; echo "[wall ${$(( $(date +%s) - s ))}s]" >> $OUT; }
step "attention stats"        $PY scripts/measure_attention_stats.py --model $M --tokens 1024
step "perplexity FP16"        $PY scripts/eval_perplexity.py --model $M --tokens 1024 --prefill 512
step "perplexity K8V4 no-low" $PY scripts/eval_diffkv.py --model $M --tokens 1024 --prefill 512 --no-low-tier --alpha-low 0.02
step "gsm8k FP16 x5"          $PY scripts/eval_gsm8k.py --model $M --fp16 --problems 5
step "gsm8k K8V4 x5"          $PY scripts/eval_gsm8k.py --model $M --no-low-tier --alpha-low 0.02 --problems 5
echo "\nDONE" >> $OUT
