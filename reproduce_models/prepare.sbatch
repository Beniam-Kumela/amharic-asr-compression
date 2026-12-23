#!/usr/bin/env bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source env.sh
PY="$AMH_ENV/bin/python"
revision=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$W2V_WORK/waxal_source.json")
splits=(train validation test)
if [[ ${PREP_SPLIT:-all} != all ]]; then splits=("$PREP_SPLIT"); fi
# Avoid simultaneous writers to the same WAXAL directory.
mkdir -p "$AMH_DATA"
exec 9>"$AMH_DATA/.prepare.lock"
flock -n 9 || { echo 'Another preparation job is running'; exit 1; }
"$PY" prepare_waxal.py --root "$AMH_DATA" --revision "$revision" --splits "${splits[@]}"
if [[ -f "$AMH_DATA/train.jsonl" && -f "$AMH_DATA/validation.jsonl" && -f "$AMH_DATA/test.jsonl" ]]; then
    "$PY" audit_data.py --root "$AMH_DATA" --check-audio
fi
