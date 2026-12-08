#!/usr/bin/env bash
# Give a new experiment the final weights of a finished one as its starting point
# (fine-tuning). Run once, before the first training job of the new experiment.
#
#   scripts/start_from_checkpoint.sh <finished-experiment> <new-experiment>
#
# Copies the newest model file of $CARDIAC_RUNS_DIR/<finished-experiment>/checkpoints
# into the new run's checkpoints folder as epoch 0. The recipe's train.py loads the
# newest model file it finds; since the optimizer and schedule state are not copied,
# training starts at epoch 0 with the learning-rate schedule of the new config.
# The new config must also read the finished run's normalisation statistics
# (see src/cardiac_surrogate/datapipes/frozen_stats.py).
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <finished-experiment> <new-experiment>" >&2
    exit 2
fi
: "${CARDIAC_RUNS_DIR:?set CARDIAC_RUNS_DIR to the folder for run outputs}"
src="$CARDIAC_RUNS_DIR/$1/checkpoints"; dst="$CARDIAC_RUNS_DIR/$2/checkpoints"

# Newest = highest epoch; file names are <Class>.<rank>.<epoch>.mdlus.
newest=""; newest_epoch=-1
for f in "$src"/*.mdlus; do
    [[ -e "$f" ]] || continue
    epoch="${f%.mdlus}"; epoch="${epoch##*.}"
    if (( epoch > newest_epoch )); then newest="$f"; newest_epoch="$epoch"; fi
done
if [[ -z "$newest" ]]; then
    echo "no model file in $src" >&2
    exit 1
fi
if [[ -d "$dst" && -n "$(ls -A "$dst")" ]]; then
    echo "$dst is not empty: the new experiment has already started" >&2
    exit 1
fi
name="$(basename "$newest")"          # <Class>.<rank>.<epoch>.mdlus
mkdir -p "$dst"
cp "$newest" "$dst/${name%.*.mdlus}.0.mdlus"
echo "$dst/${name%.*.mdlus}.0.mdlus  <-  $newest"
