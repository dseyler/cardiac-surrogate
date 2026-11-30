# Copy to scripts/sherlock/env.sh (git-ignored), edit, and `source` it.
# Everything is kept on scratch because home directories on Sherlock are small.

export CARDIAC_REPO=$SCRATCH/cardiac-surrogate
export CARDIAC_DATA_ROOT=$SCRATCH/cardiac_data/tr1311_surface_compact
export CARDIAC_RUNS_DIR=$SCRATCH/cardiac_runs

# Container image with PhysicsNeMo 2.2.0 (see pull_image.sbatch)
export CARDIAC_IMAGE=$SCRATCH/containers/physicsnemo_26.08.sif

# Keep caches and user-level Python packages off $HOME
export APPTAINER_CACHEDIR=$SCRATCH/.apptainer/cache
export APPTAINER_TMPDIR=$SCRATCH/.apptainer/tmp
export PYTHONUSERBASE=$SCRATCH/.cardiac_pyuser
export MPLCONFIGDIR=$SCRATCH/.mpl
