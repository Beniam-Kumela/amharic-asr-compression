# Copy to config.local.sh (ignored). Set paths relative to the chosen repository.
# Set ARTIFACT_ROOT to your private artifact directory before sourcing env.sh. These are example paths; edit to point to actual model and data directories.
export CHECKPOINT="${ARTIFACT_ROOT}/models/compact"
export ORIGINAL="${ARTIFACT_ROOT}/models/original"
export MODELS="${ARTIFACT_ROOT}/models/mlx_matched"
export VAL_DATA="${ARTIFACT_ROOT}/data/validation200"
export TEST_ROOT="${ARTIFACT_ROOT}/data"
export THREADS=4
export ATTENTION=fast
# export PYTHON_BOOTSTRAP=python3.11
