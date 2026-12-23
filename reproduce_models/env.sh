#!/usr/bin/env bash
# Source from Bash. Local settings and environment overrides are optional.
export PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ -f "$PROJECT_ROOT/config.local.sh" ]]; then
    source "$PROJECT_ROOT/config.local.sh" || return 1
fi
export SCRATCH_ROOT=${SCRATCH_ROOT:-$HOME/asr-prune50}
export AMH_ENV=${AMH_ENV:-$SCRATCH_ROOT/env}
export AMH_WORK=${AMH_WORK:-$SCRATCH_ROOT/data_sources}
export AMH_DATA=${AMH_DATA:-$SCRATCH_ROOT/waxal_amh}
export W2V_WORK=${W2V_WORK:-$SCRATCH_ROOT/work}
export HF_HOME=${HF_HOME:-$SCRATCH_ROOT/huggingface}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HF_HOME/datasets}
export TEACHER_REVISION=edda1ab0af0d3cca4f4a6fd0b17ef3726bcce12a
export W2VBERT_PATH=${W2VBERT_PATH:-$HF_HUB_CACHE/models--badrex--Ethio-ASR-amharic/snapshots/$TEACHER_REVISION}
export DATASET_SOURCE=badrex/waxalNLP-ethiopic-final
export FLEURS_REGISTRY=${FLEURS_REGISTRY:-$PROJECT_ROOT/fleurs/registry.json}
# Optional historical data provenance supplied by the researcher.
if [[ -z ${DATA_REVISION:-} && -f "$AMH_WORK/sources.json" && -x "$AMH_ENV/bin/python" ]]; then
    DATA_REVISION=$("$AMH_ENV/bin/python" -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["dataset"]=="badrex/waxalNLP-ethiopic-final"; print(d["dataset_revision"])' "$AMH_WORK/sources.json") || return 1
    export DATA_REVISION
fi
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export MPLBACKEND=Agg
mkdir -p "$W2V_WORK" "$AMH_WORK" "$HF_HOME" "$PROJECT_ROOT/logs"
