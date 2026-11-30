# Copy to scripts/sherlock/env.sh (git-ignored), edit, and `source` it.
# Everything is kept on scratch because home directories on Sherlock are small.

export CARDIAC_REPO=$SCRATCH/cardiac-surrogate
export CARDIAC_DATA_ROOT=$SCRATCH/cardiac_data/tr1311_surface_compact
export CARDIAC_RUNS_DIR=$SCRATCH/cardiac_runs

# Python environment with PhysicsNeMo 2.2.0 (see setup_venv.sh)
export CARDIAC_VENV=$SCRATCH/venvs/cardiac-physicsnemo-2.2.0

# Keep caches and user-level Python packages off $HOME
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
export PYTHONUSERBASE=$SCRATCH/.cardiac_pyuser
export MPLCONFIGDIR=$SCRATCH/.mpl
