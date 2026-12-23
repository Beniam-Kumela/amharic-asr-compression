#!/usr/bin/env bash
# Shared resource argument builder. No site-specific defaults.
# Usage: slurm_resources cpu|gpu [gpu_count]; populates resource_args array.
slurm_resources() {
    local kind=$1 count=${2:-1} partition gres
    resource_args=()
    if [[ $kind == gpu ]]; then
        partition=${GPU_PARTITION:-}
        gres="gpu:${count}"
        [[ -z ${GPU_TYPE:-} ]] || gres="gpu:${GPU_TYPE}:${count}"
        resource_args+=(--gres="$gres")
    else
        partition=${CPU_PARTITION:-}
    fi
    [[ -z $partition ]] || resource_args+=(--partition="$partition")
    [[ -z ${SLURM_ACCOUNT:-} ]] || resource_args+=(--account="$SLURM_ACCOUNT")
    [[ -z ${SLURM_QOS:-} ]] || resource_args+=(--qos="$SLURM_QOS")
    [[ -z ${SLURM_CONSTRAINT:-} ]] || resource_args+=(--constraint="$SLURM_CONSTRAINT")
    [[ -z ${NODE:-} ]] || resource_args+=(--nodelist="$NODE")
    return 0
}
