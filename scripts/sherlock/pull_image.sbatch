#!/bin/bash
#SBATCH --job-name=pull-physicsnemo
#SBATCH --partition=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=pull_image_%j.log
# One-time download of the PhysicsNeMo container image.
#   source scripts/sherlock/env.sh && sbatch scripts/sherlock/pull_image.sbatch
set -euo pipefail

: "${CARDIAC_IMAGE:?source scripts/sherlock/env.sh first}"
# Unpack on the node's local disk: the image holds hundreds of thousands of
# small files, and unpacking them on the shared scratch filesystem takes hours.
export APPTAINER_TMPDIR="${L_SCRATCH_JOB:-${L_SCRATCH:-$APPTAINER_TMPDIR}}"
mkdir -p "$(dirname "$CARDIAC_IMAGE")" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# `apptainer pull` fails on this image here: the mksquashfs bundled with
# Apptainer segfaults while writing the SIF. So unpack the image to a directory,
# compress it with the system mksquashfs, and wrap the result in a SIF by hand.
DOCKER_URI=docker://nvcr.io/nvidia/physicsnemo/physicsnemo:26.08
MKSQUASHFS="${MKSQUASHFS:-/usr/sbin/mksquashfs}"
[[ -x "$MKSQUASHFS" ]] || { echo "mksquashfs not found at $MKSQUASHFS" >&2; exit 1; }
work="$APPTAINER_TMPDIR/build"
mkdir -p "$work"

apptainer build --sandbox --fix-perms "$work/rootfs" "$DOCKER_URI"
"$MKSQUASHFS" "$work/rootfs" "$work/rootfs.sqfs" -noappend -all-root -no-xattrs \
    -no-progress -processors "${SLURM_CPUS_PER_TASK:-4}"

rm -f "$CARDIAC_IMAGE.partial"
apptainer sif new "$CARDIAC_IMAGE.partial"
# data type 4 = partition; file system 1 = squashfs; partition type 2 = primary system
apptainer sif add --datatype 4 --partfs 1 --parttype 2 --partarch 2 --groupid 1 \
    "$CARDIAC_IMAGE.partial" "$work/rootfs.sqfs"
apptainer exec "$CARDIAC_IMAGE.partial" python -c "import physicsnemo; print('physicsnemo', physicsnemo.__version__)"
mv "$CARDIAC_IMAGE.partial" "$CARDIAC_IMAGE"
ls -lh "$CARDIAC_IMAGE"
