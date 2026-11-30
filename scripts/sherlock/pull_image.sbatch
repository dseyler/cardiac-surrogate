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
mkdir -p "$(dirname "$CARDIAC_IMAGE")" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

apptainer pull "$CARDIAC_IMAGE" docker://nvcr.io/nvidia/physicsnemo/physicsnemo:26.08
ls -lh "$CARDIAC_IMAGE"
