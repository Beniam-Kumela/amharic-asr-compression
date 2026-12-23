#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
PY="${PLOT_PYTHON:-$ROOT/.venv-plot/bin/python}"
[[ -x "$PY" ]] || { echo 'Set up the plotting environment (see README.md) or set PLOT_PYTHON.' >&2; exit 1; }
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
TMP=$(mktemp -d "${TMPDIR:-/tmp}/asr-figures.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
D="$ROOT/data"; E="$D/evidence"; R="$E/reviewed"; S="$ROOT/scripts"
"$PY" "$S/plot_training.py" "$E/original_run/training.log" --validation "$E/original_run/validation.jsonl" --args "$E/original_run/args.json" --out "$TMP/training"
"$PY" "$S/plot_architecture.py" --data "$E/architecture" --out "$TMP/architecture"
"$PY" "$S/sparsity/reproduce.py" --data "$D/sparsity/data" --out "$TMP/sparsity"
"$PY" "$S/plot_aggregate.py" fleurs "$R/fleurs/comparison.csv" --out "$TMP/fleurs"
"$PY" "$S/matched_quantization/plot_profile_q4.py" "$R/profile_q4" --out "$TMP/profile"
# Verify that numerical table inputs are readable as well; no redundant plots committed.
"$PY" "$S/plot_aggregate.py" waxal "$R/waxal/waxal_comparison.csv" --out "$TMP/waxal"
"$PY" "$S/matched_quantization/plot_deployment.py" "$R/matched_repeat200/summary.csv" --out "$TMP/deployment"
# All plotting commands must succeed before refreshing committed outputs.
OUT="$ROOT/generated_figures"
mkdir -p "$OUT"
cp "$TMP/training/loss_curves.png" "$OUT/training_losses.png"
cp "$TMP/architecture/architecture.png" "$OUT/architecture.png"
cp "$TMP/sparsity/sparsity_sweep.png" "$OUT/sparsity_sweep.png"
cp "$TMP/fleurs/pareto_cer.png" "$OUT/fleurs_pareto.png"
cp "$TMP/profile/architecture_shares.png" "$OUT/profile.png"
# Numerical derivatives used by the plots; no TeX or PDF artifacts are retained.
cp "$TMP/sparsity/sparsity_sweep_data.csv" "$OUT/sparsity_sweep_data.csv"
cp "$TMP/training/training.csv" "$OUT/training.csv"
printf 'All five numerical figures reproduced; inputs from original aggregates.\n'
