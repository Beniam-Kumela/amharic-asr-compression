#!/bin/bash
FLEURS_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export FLEURS_PROJECT
export PRUNING_PROJECT=${PRUNING_PROJECT:-$(cd "$FLEURS_PROJECT/.." && pwd -P)}
source "$PRUNING_PROJECT/env.sh" || return 1
export FLEURS_WORK=${FLEURS_WORK:-$W2V_WORK/fleurs_benchmark}
export FLEURS_DATA=${FLEURS_DATA:-$FLEURS_WORK/data}
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$FLEURS_WORK" "$FLEURS_PROJECT/logs"

export RUN=${RUN:-prune50}
export COMPACT_PATH=${COMPACT_PATH:-$W2V_WORK/runs/$RUN/dense}
