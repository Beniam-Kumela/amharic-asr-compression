#!/usr/bin/env bash
# Source from Bash (not zsh), or set variables manually.
export APPLE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export ARTIFACT_ROOT=${ARTIFACT_ROOT:-$(cd "$APPLE_ROOT/.." && pwd -P)}
if [[ -f "$APPLE_ROOT/config.local.sh" ]]; then source "$APPLE_ROOT/config.local.sh"; fi
export CHECKPOINT=${CHECKPOINT:-$ARTIFACT_ROOT/models/compact}
export ORIGINAL=${ORIGINAL:-$ARTIFACT_ROOT/models/original}
export MODELS=${MODELS:-$ARTIFACT_ROOT/models/mlx_matched}
export VAL_DATA=${VAL_DATA:-$ARTIFACT_ROOT/data/validation200}
export TEST_ROOT=${TEST_ROOT:-$ARTIFACT_ROOT/data}
export THREADS=${THREADS:-4} ATTENTION=${ATTENTION:-fast}
export DATA="$VAL_DATA"
export PYTHON="$APPLE_ROOT/.venv/bin/python"
export MLX_ENABLE_TF32=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
