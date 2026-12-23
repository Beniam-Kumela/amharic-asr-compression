#!/bin/bash
set -euo pipefail
# --chdir is set explicitly by run.sh; do not use BASH_SOURCE inside Slurm spool.
cd "$SLURM_SUBMIT_DIR" 2>/dev/null || true
cd "${FLEURS_PROJECT:?}"
source "$FLEURS_PROJECT/env.sh"
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
PY="$AMH_ENV/bin/python"
hostname; getconf GNU_LIBC_VERSION
if [[ $1 == prepare ]]; then
    "$PY" prepare.py --out "$FLEURS_DATA" --revision "${FLEURS_REVISION:-refs/convert/parquet}"
else
    shift
    for id in "$@"; do
        "$PY" evaluate.py --registry "$FLEURS_REGISTRY" --id "$id" --data "$FLEURS_DATA" --out "$OUT" --device "$DEVICE" --threads "$THREADS" --limit "$LIMIT"
    done
fi
