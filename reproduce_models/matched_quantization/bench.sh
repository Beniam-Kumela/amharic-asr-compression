#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"; source env.sh
[[ -x "$PYTHON" ]] || { echo 'Run bash install.sh first'; exit 1; }
action=${1:?Use parity, quantize, final, profile}; shift
common=(--checkpoint "$CHECKPOINT" --models "$MODELS" --threads "$THREADS" --attention "$ATTENTION")
case "$action" in
 parity) bash run.sh parity "$@" ;;
 quantize) bash run.sh quantize "$@" ;;
 final) caffeinate -i "$PYTHON" final_suite.py "$@" "${common[@]}" --original "$ORIGINAL" ;;
 profile) caffeinate -i "$PYTHON" profile_q4.py "$@" "${common[@]}" --data "$VAL_DATA" ;;
 *) echo "Unknown action: $action"; exit 2;;
esac
