#!/usr/bin/env bash
# Independent jobs; no existing output is overwritten and no submission by default.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
[[ $# -le 1 && ( $# == 0 || $1 == --submit ) ]] || { echo 'Usage: bash submit_sweep.sh [--submit]'; exit 2; }
# Check every run before submitting any.
for pct in 10 20 30 40 60 70 80; do
    run="${SWEEP_PREFIX:-sweep_prune}${pct}"
    [[ ! -e "$W2V_WORK/runs/$run" ]] || { echo "Existing output: $run; choose a new SWEEP_PREFIX" >&2; exit 1; }
done
for pct in 10 20 30 40 60 70 80; do
    run="${SWEEP_PREFIX:-sweep_prune}${pct}"
    echo "RUN=$run SPARSITY=0.$pct GPUS=1 ACCUM=16 bash run.sh prune"
    if [[ ${1:-} == --submit ]]; then
        RUN="$run" SPARSITY="0.$pct" GPUS=1 ACCUM=16 RESUME=0 WALLTIME="${WALLTIME:-7-00:00:00}" bash run.sh prune
    fi
done
