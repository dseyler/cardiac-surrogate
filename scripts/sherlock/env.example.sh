# Copy to scripts/sherlock/env.sh (git-ignored), edit, and `source` it.
# Everything is kept on scratch because home directories on Sherlock are small.

export CARDIAC_REPO=$SCRATCH/cardiac-surrogate
export CARDIAC_DATA_ROOT=$SCRATCH/cardiac_data/tr1311_surface_compact          # tr1311_* configs
export CARDIAC_DATA_ROOT_TR3=$SCRATCH/cardiac_data/tr3_surface_aligned_compact  # tr3_* configs
export CARDIAC_DATA_ROOT_TR3_RESAMPLED=$SCRATCH/cardiac_data/tr3_surface_aligned_resampled  # *_resample configs
export CARDIAC_RUNS_DIR=$SCRATCH/cardiac_runs

# Python environment with PhysicsNeMo 2.2.0, used inside a Debian Python container
# because Sherlock's OS is too old for current PyTorch (see setup_venv.sh)
export CARDIAC_BASE_IMAGE=$SCRATCH/containers/python-3.12-bookworm.sif
export CARDIAC_VENV=$SCRATCH/venvs/cardiac-physicsnemo-2.2.0
# The same with PyTorch Geometric, for the MeshGraphNet (_mgn) configs
# (setup_venv.sh --gnn; run those jobs with CARDIAC_VENV=$CARDIAC_GNN_VENV)
export CARDIAC_GNN_VENV=$SCRATCH/venvs/cardiac-physicsnemo-2.2.0-gnn

# Keep caches and user-level Python packages off $HOME
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
export APPTAINER_CACHEDIR=$SCRATCH/.apptainer/cache
export PYTHONUSERBASE=$SCRATCH/.cardiac_pyuser
export MPLCONFIGDIR=$SCRATCH/.mpl
