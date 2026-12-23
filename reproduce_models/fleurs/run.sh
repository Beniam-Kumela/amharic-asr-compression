#!/bin/bash
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd -P)
# Inherit the shared local settings.
MODE=${1:?prepare, pair, zoo or one}; shift
source "$P/env.sh"
unset SBATCH_GPUS_PER_NODE SBATCH_GPUS SBATCH_GRES SBATCH_DEPENDENCY

cd "$P"
source "$PRUNING_PROJECT/slurm_options.sh"
DEVICE=${DEVICE:-cuda}; THREADS=${THREADS:-4}; LIMIT=${LIMIT:-0}
OUT=${OUT:-$FLEURS_WORK/full_${DEVICE}}
export DEVICE THREADS LIMIT OUT
if [[ $MODE == pair || $MODE == zoo || $MODE == one ]]; then
    [[ -f "$FLEURS_DATA/manifest.json" || -n ${DEPENDS:-} ]] || { echo "Prepare FLEURS first" >&2; exit 1; }
fi
mkdir -p "$OUT" logs
submit() {
    local mode=$1; shift
    local args=(--export=ALL --parsable --chdir="$P" --nodes=1 --ntasks=1 --cpus-per-task="$THREADS" --output="$P/logs/%x-%j.out" --job-name="fleurs-$mode")
    if [[ -n ${DEPENDS:-} ]]; then args+=(--dependency="afterok:$DEPENDS" --kill-on-invalid-dep=yes); fi
    if [[ $mode == prepare || $DEVICE == cpu ]]; then
        slurm_resources cpu
        args+=("${resource_args[@]}" --mem="${MEM:-16G}" --time="${WALLTIME:-04:00:00}")
    else
        slurm_resources gpu 1
        args+=("${resource_args[@]}" --mem="${MEM:-32G}" --time="${WALLTIME:-04:00:00}")
    fi
    sbatch "${args[@]}" "$P/job.sbatch" "$mode" "$@"
}
case "$MODE" in
 prepare) submit prepare ;;
 pair) submit pair w2vb606 w2vb303 ;;
 zoo) if (($#)); then ids=("$@"); else list=$("$AMH_ENV/bin/python" -c 'import json,sys; print(" ".join(s["id"] for s in json.load(open(sys.argv[1])) if s["id"] not in ("w2vb606","w2vb303")))' "$FLEURS_REGISTRY"); read -r -a ids <<< "$list"; fi
      for id in "${ids[@]}"; do echo "$id $(submit one "$id")"; done ;;
 one) submit one "${1:?model id required}" ;;
 *) echo "Unknown mode $MODE" >&2; exit 2;;
esac
