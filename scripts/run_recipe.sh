#!/usr/bin/env bash
# Run the PhysicsNeMo crash recipe's train.py or inference.py with one of this
# repository's experiment configs.
#
#   scripts/run_recipe.sh train     tr1311_surface_rr80_to_rr40 [hydra overrides...]
#   scripts/run_recipe.sh inference tr1311_surface_rr80_to_rr40 [hydra overrides...]
#
# Needs CARDIAC_DATA_ROOT and CARDIAC_RUNS_DIR (see scripts/sherlock/env.example.sh).
# Run it in an environment that has PhysicsNeMo installed (on Sherlock, see
# scripts/sherlock/setup_venv.sh).
set -euo pipefail

if [[ $# -lt 2 || ( "$1" != "train" && "$1" != "inference" ) ]]; then
    echo "usage: $0 {train|inference} <config-name> [hydra overrides...]" >&2
    exit 2
fi
mode="$1"; config="$2"; shift 2

: "${CARDIAC_DATA_ROOT:?set CARDIAC_DATA_ROOT to the compact dataset root}"
: "${CARDIAC_RUNS_DIR:?set CARDIAC_RUNS_DIR to the folder for run outputs}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
recipe="${PHYSICSNEMO_CRASH_RECIPE:-$repo_root/external/physicsnemo/examples/structural_mechanics/crash}"

if [[ ! -f "$recipe/train.py" ]]; then
    echo "PhysicsNeMo crash recipe not found at $recipe (run scripts/setup_external.sh)" >&2
    exit 1
fi
if [[ ! -f "$repo_root/conf/$config.yaml" ]]; then
    echo "no such experiment config: conf/$config.yaml" >&2
    exit 1
fi

export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"

# Single-process run unless a launcher (e.g. torchrun) already set these. Without them,
# PhysicsNeMo falls back to Slurm's variables and, in an interactive srun session, tries
# to reach the login node the session was started from.
if [[ -z "${RANK:-}" ]]; then
    export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost
    # Spread ports by job ID so jobs sharing a node do not collide.
    export MASTER_PORT="${MASTER_PORT:-$((20000 + ${SLURM_JOB_ID:-$$} % 20000))}"
fi
cd "$recipe"
exec python "$mode.py" --config-dir "$repo_root/conf" --config-name "$config" "$@"
