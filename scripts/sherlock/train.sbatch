#!/bin/bash
#SBATCH --job-name=cardiac-train
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --constraint="GPU_GEN:TUR|GPU_GEN:AMP|GPU_GEN:LOV|GPU_GEN:HPR"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=cardiac_train_%j.log
# Train one experiment config on a single GPU.
#   source scripts/sherlock/env.sh
#   sbatch scripts/sherlock/train.sbatch tr1311_surface_rr80_to_rr40 [hydra overrides...]
#
# Resubmitting the same config resumes from its latest checkpoint.
# The GPU constraint excludes the older Pascal/Volta cards, which the container's
# CUDA version is not expected to support.
set -euo pipefail

config="${1:?usage: sbatch train.sbatch <config-name> [hydra overrides...]}"; shift
: "${CARDIAC_REPO:?source scripts/sherlock/env.sh first}"
mkdir -p "$CARDIAC_RUNS_DIR" "$PYTHONUSERBASE" "$MPLCONFIGDIR"

nvidia-smi
apptainer exec --nv "$CARDIAC_IMAGE" \
    bash "$CARDIAC_REPO/scripts/run_recipe.sh" train "$config" "$@"
