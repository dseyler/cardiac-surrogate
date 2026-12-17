#!/usr/bin/env bash
# One-time setup: a Python environment with PhysicsNeMo 2.2.0 built against CUDA 12.
#   source scripts/sherlock/env.sh && bash scripts/sherlock/setup_venv.sh
#
# With --gnn it builds a second environment, $CARDIAC_GNN_VENV, for the MeshGraphNet
# (_mgn) configs: the same, plus PyTorch Geometric and torch_scatter, which PhysicsNeMo's
# graph layers need. torch_scatter has no build for PyTorch 2.13, so this environment has
# PyTorch 2.12 (the newest with one). The main environment is left as it is.
#   bash scripts/sherlock/setup_venv.sh --gnn
#
# Two Sherlock constraints shape this:
# - The GPU driver is R550 (CUDA 12.4). NVIDIA's PhysicsNeMo container and the default
#   PyPI builds of Warp need CUDA 13 (driver R580+), so CUDA 12 builds are installed.
# - The OS is CentOS 7 (glibc 2.17), too old for current PyTorch wheels. So the virtual
#   environment is created and used inside a Debian Python container
#   ($CARDIAC_BASE_IMAGE). Run everything in it through scripts/sherlock/in_env.sh.
# Runs on a login node or any compute node; it needs no GPU.
set -euo pipefail

: "${CARDIAC_VENV:?source scripts/sherlock/env.sh first}"
: "${CARDIAC_BASE_IMAGE:?source scripts/sherlock/env.sh first}"
: "${PIP_CACHE_DIR:?source scripts/sherlock/env.sh first}"

# The full image (not -slim): Triton, which PyTorch uses for some GPU kernels, compiles
# a small C helper at run time and needs gcc.
BASE_IMAGE_URI=docker://python:3.12-bookworm
PHYSICSNEMO_VERSION=2.2.0   # must match PHYSICSNEMO_TAG in scripts/setup_external.sh
TORCH_VERSION=2.13.0
TORCHVISION_VERSION=0.28.0
TORCH_INDEX=https://download.pytorch.org/whl/cu126
WARP_VERSION=1.19.0
# PyPI's Warp wheels need CUDA 13; NVIDIA publishes CUDA 12 builds on GitHub.
WARP_WHEEL="https://github.com/NVIDIA/warp/releases/download/v${WARP_VERSION}/warp_lang-${WARP_VERSION}+cu12-py3-none-manylinux_2_28_x86_64.whl"

inside=false; gnn=false
for arg in "$@"; do
    case "$arg" in
        --inside) inside=true ;;
        --gnn)    gnn=true ;;
        *) echo "usage: $0 [--gnn]" >&2; exit 2 ;;
    esac
done
if $gnn; then
    CARDIAC_VENV="${CARDIAC_GNN_VENV:?set CARDIAC_GNN_VENV (see env.example.sh)}"
    TORCH_VERSION=2.12.0
    TORCHVISION_VERSION=0.27.0
    PYG_VERSION=2.8.1
    TORCH_SCATTER_VERSION=2.1.2
    PYG_INDEX="https://data.pyg.org/whl/torch-${TORCH_VERSION}+cu126.html"
fi

if ! $inside; then
    # On the host: build the base image if needed, then rerun this script inside it.
    if [[ ! -f "$CARDIAC_BASE_IMAGE" ]]; then
        mkdir -p "$(dirname "$CARDIAC_BASE_IMAGE")"
        tmp="$(mktemp -d "${L_SCRATCH_JOB:-${TMPDIR:-/tmp}}/apptainer.XXXXXX")"
        APPTAINER_TMPDIR="$tmp" apptainer build "$CARDIAC_BASE_IMAGE" "$BASE_IMAGE_URI"
        rm -rf "$tmp"
    fi
    exec apptainer exec "$CARDIAC_BASE_IMAGE" bash "$0" --inside "$@"
fi

# Inside the container from here on.
# A venv made with the host's Python does not work in the container: start over.
if [[ -f "$CARDIAC_VENV/pyvenv.cfg" ]] && ! grep -q "^home = /usr/local/bin" "$CARDIAC_VENV/pyvenv.cfg"; then
    echo "Removing $CARDIAC_VENV: it was not created inside the base image."
    rm -rf "$CARDIAC_VENV"
fi
[[ -x "$CARDIAC_VENV/bin/python" ]] || python3 -m venv "$CARDIAC_VENV"
py="$CARDIAC_VENV/bin/python"
"$py" -m pip install --upgrade pip

# Install the CUDA 12 builds first so PhysicsNeMo's own requirements are already met
# and pip does not replace them with the default (CUDA 13) builds.
"$py" -m pip install --index-url "$TORCH_INDEX" \
    "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
"$py" -m pip install "$WARP_WHEEL"
"$py" -m pip install \
    "nvidia-physicsnemo==$PHYSICSNEMO_VERSION" \
    "pyvista>=0.43" tabulate "tensorboard>=2.20" torchinfo \
    scikit-learn pytest      # baselines (docs/baselines.md) and the test suite
if $gnn; then
    "$py" -m pip install "torch_geometric==$PYG_VERSION" \
        "torch_scatter==$TORCH_SCATTER_VERSION" --find-links "$PYG_INDEX"
fi

# Fail now, not in the first training job, if a pin was overridden.
"$py" - <<EOF
import torch, warp, physicsnemo
from physicsnemo.models.geotransolver import GeoTransolver  # noqa: F401
assert physicsnemo.__version__ == "$PHYSICSNEMO_VERSION", physicsnemo.__version__
assert torch.__version__.startswith("$TORCH_VERSION+cu12"), torch.__version__
assert warp.__version__.startswith("$WARP_VERSION"), warp.__version__
print("physicsnemo", physicsnemo.__version__, "| torch", torch.__version__, "| warp", warp.__version__)
EOF
if $gnn; then
    "$py" - <<EOF
import torch_geometric, torch_scatter
from physicsnemo.models.meshgraphnet import MeshGraphNet  # noqa: F401
from physicsnemo.nn.module.gnn_layers.graph_types import PYG_AVAILABLE
assert PYG_AVAILABLE, "PhysicsNeMo does not see PyTorch Geometric and torch_scatter"
print("torch_geometric", torch_geometric.__version__, "| torch_scatter", torch_scatter.__version__)
EOF
fi
echo "Environment ready. On a GPU node, check it with:"
echo "  scripts/sherlock/in_env.sh python scripts/sherlock/check_gpu.py"
