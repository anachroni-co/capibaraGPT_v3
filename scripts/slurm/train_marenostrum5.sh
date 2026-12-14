#!/usr/bin/env bash
# Submission template. Supply account, partition, QoS, walltime, resources,
# and output paths explicitly via sbatch according to your BSC allocation.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside an allocated SLURM job}"
: "${CAPIBARA_REPO:?Set absolute repository path}"
: "${CAPIBARA_CONFIG:?Set absolute experiment JSON path}"
: "${CAPIBARA_PYTHON:?Set absolute Python executable in staged environment}"
[[ "$CAPIBARA_REPO" = /* && "$CAPIBARA_CONFIG" = /* && "$CAPIBARA_PYTHON" = /* ]]
[[ -d "$CAPIBARA_REPO" && -r "$CAPIBARA_CONFIG" && -x "$CAPIBARA_PYTHON" ]]
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
cd "$CAPIBARA_REPO"
args=()
if [[ "${CAPIBARA_RESUME:-0}" == 1 ]]; then args+=(--resume); fi
srun --kill-on-bad-exit=1 --ntasks="$SLURM_NNODES" --ntasks-per-node=1 \
    "$CAPIBARA_PYTHON" scripts/train_jax_hpc.py --config "$CAPIBARA_CONFIG" "${args[@]}"
