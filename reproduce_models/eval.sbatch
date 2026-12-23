#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source env.sh
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
case "$MODEL_ID" in original) MODEL=$W2VBERT_PATH;; pruned) MODEL=$W2V_WORK/runs/$RUN/dense;; esac
mkdir -p "$EVAL_OUT"
out="$EVAL_OUT/${MODEL_ID}_${SPLIT}.json"
[[ ! -e "$out" ]] || { echo "Result exists: $out; choose EVAL_OUT to avoid overwriting"; exit 1; }
echo "Hostname: $(hostname)"; lscpu | grep -E 'Model name|Socket|Thread'
"$AMH_ENV/bin/python" -u evaluate.py --model "$MODEL" --data "$AMH_DATA" --split "$SPLIT" --device cpu --threads "$THREADS" --limit "$LIMIT" --out "$out"
