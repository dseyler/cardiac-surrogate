# Copy to scripts/sherlock/env.sh (git-ignored), edit, and `source` it.
# Everything is kept on scratch because home directories on Sherlock are small.

export CARDIAC_REPO=$SCRATCH/cardiac-surrogate
export CARDIAC_DATA_ROOT=$SCRATCH/cardiac_data/tr1311_surface_compact
export CARDIAC_RUNS_DIR=$SCRATCH/cardiac_runs

# Python environment with PhysicsNeMo 2.2.0, used inside a small Debian container
# because Sherlock's OS is too old for current PyTorch (see setup_venv.sh)
export CARDIAC_BASE_IMAGE=$SCRATCH/containers/python-3.12-slim-bookworm.sif
export CARDIAC_VENV=$SCRATCH/venvs/cardiac-physicsnemo-2.2.0

# Keep caches and user-level Python packages off $HOME
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
export APPTAINER_CACHEDIR=$SCRATCH/.apptainer/cache
export PYTHONUSERBASE=$SCRATCH/.cardiac_pyuser
export MPLCONFIGDIR=$SCRATCH/.mpl
