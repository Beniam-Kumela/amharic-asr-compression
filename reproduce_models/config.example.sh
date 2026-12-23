# Copy to config.local.sh (ignored by Git). Use paths valid on your own cluster.
# Defaults below are examples, not names of real cluster resources.
export SCRATCH_ROOT="${SCRATCH_ROOT:-$HOME/asr-prune50}"
# export AMH_ENV="$SCRATCH_ROOT/python-environment"
# export AMH_DATA="$SCRATCH_ROOT/prepared-waxal"
# export W2V_WORK="$SCRATCH_ROOT/experiment-outputs"
# export HF_HOME="$SCRATCH_ROOT/huggingface-cache"
# export FLEURS_DATA="$SCRATCH_ROOT/prepared-fleurs"
# export DATA_REVISION="<immutable WAXAL commit SHA>"
# export FLEURS_REVISION="<immutable FLEURS commit SHA>"
# Set these to your scheduler's actual resource names, if required.
# export CPU_PARTITION="<cpu-partition>"
# export GPU_PARTITION="<gpu-partition>"
# export GPU_TYPE="<gpu-GRES-type>"  # omit for --gres=gpu:N
# export SLURM_ACCOUNT="<allocation-account>"
# export SLURM_QOS="<qos>"
# export SLURM_CONSTRAINT="<node-feature>"
# export NODE="<optional-specific-node>"  # normally leave unset
# export FLEURS_REGISTRY="$PROJECT_ROOT/fleurs/registry.local.json"
# Optional: source your site module setup here (e.g. module load ...).
# setup.sh creates a conda environment by default; alternatively:
# export ENV_MANAGER=venv
# export PYTHON_BIN=python3.10
