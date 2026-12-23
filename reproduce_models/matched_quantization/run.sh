#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; source env.sh
[[ -f "$CHECKPOINT/weights.pt" ]] || { echo 'Missing compact checkpoint; see README'; exit 1; }
mkdir -p "$MODELS"
convert() { "$PYTHON" convert.py --checkpoint "$CHECKPOINT" --models "$MODELS" --mode "$1"; }
case "${1:?parity or quantize}" in
 parity)
  convert F32
  "$PYTHON" experiment.py parity --checkpoint "$CHECKPOINT" --models "$MODELS" --data "$VAL_DATA" --threads "$THREADS" --attention "$ATTENTION" --split validation --out "$MODELS/parity_${ATTENTION}.json" ;;
 quantize) for m in F16 Q8_ALL_WEIGHT Q4_ALL_WEIGHT; do convert "$m"; done
  "$PYTHON" audit_coverage.py "$MODELS" ;;
 *) echo 'Usage: bash run.sh parity|quantize' >&2; exit 2;;
esac
