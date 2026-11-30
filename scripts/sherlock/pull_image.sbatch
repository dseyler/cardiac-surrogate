#!/bin/bash
#SBATCH --job-name=pull-physicsnemo
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=pull_image_%j.log
# One-time download of the PhysicsNeMo container image. Converting it takes well over an hour.
#   source scripts/sherlock/env.sh && sbatch scripts/sherlock/pull_image.sbatch
set -euo pipefail

: "${CARDIAC_IMAGE:?source scripts/sherlock/env.sh first}"
# Unpack on the node's local disk: the image holds hundreds of thousands of
# small files, and unpacking them on the shared scratch filesystem takes hours.
export APPTAINER_TMPDIR="${L_SCRATCH_JOB:-${L_SCRATCH:-$APPTAINER_TMPDIR}}"
mkdir -p "$(dirname "$CARDIAC_IMAGE")" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

apptainer pull "$CARDIAC_IMAGE" docker://nvcr.io/nvidia/physicsnemo/physicsnemo:26.08
ls -lh "$CARDIAC_IMAGE"
