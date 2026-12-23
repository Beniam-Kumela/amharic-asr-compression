#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source env.sh
PY="$AMH_ENV/bin/python"
[[ -f "$W2VBERT_PATH/model.safetensors" && -f "$AMH_DATA/train.jsonl" && -f "$AMH_DATA/validation.jsonl" ]]
nvidia-smi
"$PY" selftest.py
"$PY" audit_data.py --root "$AMH_DATA"
args=(--stage prune --teacher "$W2VBERT_PATH" --data "$AMH_DATA" --out "$W2V_WORK/runs/$RUN" --sparsity "${SPARSITY:-.5}" --seed 42 --group 64 --batch 1 --amp bf16 --workers 2 --max-sec 40 --lr 2e-5 --gate-lr .01 --dual-lr .01 --rho-init 10 --feat-weight 1 --kd-weight 0 --prefix auto --keep-tol .03 --hard-wer-max 70)
if [[ $SMOKE == 1 ]]; then
    args+=(--steps 12 --ramp 6 --accum 1 --val-limit 8 --train-limit 32 --save-every 12 --smoke)
else
    args+=(--steps 50000 --ramp 10000 --accum "${ACCUM:-4}" --val-limit 400 --train-limit 0 --save-every 1000)
fi
[[ ${RESUME:-0} != 1 ]] || args+=(--resume)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" -m torch.distributed.run --standalone --nproc_per_node="$GPUS" train.py "${args[@]}"
