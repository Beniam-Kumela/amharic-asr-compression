#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source env.sh
"$AMH_ENV/bin/python" analyze_arch.py --original "$W2VBERT_PATH" --pruned "$W2V_WORK/runs/$RUN/dense" --out "$W2V_WORK/architecture_$RUN" --threads "$THREADS"
