#!/usr/bin/env bash
# Run a command in the project's Python environment (see setup_venv.sh): inside the
# base container, with the GPU driver bound in and the virtual environment active.
#   scripts/sherlock/in_env.sh python scripts/sherlock/check_gpu.py
#   scripts/sherlock/in_env.sh bash scripts/run_recipe.sh train <config> [overrides...]
set -euo pipefail

: "${CARDIAC_VENV:?source scripts/sherlock/env.sh first}"
: "${CARDIAC_BASE_IMAGE:?source scripts/sherlock/env.sh first}"
[[ $# -gt 0 ]] || { echo "usage: $0 <command> [args...]" >&2; exit 2; }

exec apptainer exec --nv "$CARDIAC_BASE_IMAGE" \
    env PATH="$CARDIAC_VENV/bin:/usr/local/bin:/usr/bin:/bin" VIRTUAL_ENV="$CARDIAC_VENV" "$@"
