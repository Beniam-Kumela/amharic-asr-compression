#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; source env.sh; source slurm_options.sh
unset SBATCH_GPUS_PER_NODE SBATCH_GPUS SBATCH_GRES SBATCH_DEPENDENCY
MODE=${1:?Usage: bash run.sh prepare|smoke|prune|eval|architecture}
shift
args=(--parsable --export=ALL --chdir="$PROJECT_ROOT" --nodes=1 --ntasks=1 --output="$PROJECT_ROOT/logs/%x-%j.out")
if [[ -n ${DEPENDS:-} ]]; then args+=(--dependency="afterok:$DEPENDS" --kill-on-invalid-dep=yes); fi
case "$MODE" in
  smoke|prune)
    # Full run defaults to the historical four-GPU recipe; sweep overrides are explicit.
    if [[ $MODE == smoke ]]; then export RUN=${RUN:-smoke50} GPUS=${GPUS:-1} SMOKE=1; else export RUN=${RUN:-prune50} GPUS=${GPUS:-4} SMOKE=0; fi
    if [[ ${RESUME:-0} != 1 && -e "$W2V_WORK/runs/$RUN/last.pt" ]]; then echo "Run exists; choose another RUN or explicitly RESUME=1" >&2; exit 1; fi
    export RESUME=${RESUME:-0}
    slurm_resources gpu "$GPUS"
    sbatch "${args[@]}" "${resource_args[@]}" --cpus-per-task="$((GPUS*4))" --mem="${MEM:-128G}" --time="${WALLTIME:-2-00:00:00}" --job-name="w2vb-$RUN" train.sbatch ;;
  prepare)
    export PREP_SPLIT=${1:-all}
    slurm_resources cpu
    sbatch "${args[@]}" "${resource_args[@]}" --cpus-per-task=4 --mem="${MEM:-16G}" --time="${WALLTIME:-12:00:00}" --job-name="waxal-prepare-$PREP_SPLIT" prepare.sbatch ;;
  eval)
    export RUN=${RUN:-prune50} MODEL_ID=${1:?eval original or pruned} SPLIT=${2:-test} THREADS=${THREADS:-4} LIMIT=${LIMIT:-0}
    [[ $MODEL_ID == original || $MODEL_ID == pruned ]] || exit 2
    [[ $SPLIT == validation || $SPLIT == test ]] || exit 2
    export EVAL_OUT=${EVAL_OUT:-$W2V_WORK/metrics/$RUN}
    slurm_resources cpu
    sbatch "${args[@]}" "${resource_args[@]}" --cpus-per-task="$THREADS" --mem="${MEM:-16G}" --time="${WALLTIME:-12:00:00}" --job-name="w2vb-eval-$MODEL_ID-$SPLIT" eval.sbatch ;;
  architecture)
    export RUN=${RUN:-prune50} THREADS=${THREADS:-4}
    slurm_resources cpu
    sbatch "${args[@]}" "${resource_args[@]}" --cpus-per-task="$THREADS" --mem="${MEM:-16G}" --time="${WALLTIME:-02:00:00}" --job-name=w2vb-arch50 architecture.sbatch ;;
  *) echo "Unknown mode $MODE" >&2; exit 2;;
esac
