#!/usr/bin/env bash
# One-time setup: a Python environment with PhysicsNeMo 2.2.0 built against CUDA 12.
#   source scripts/sherlock/env.sh && bash scripts/sherlock/setup_venv.sh
#
# Why not the PhysicsNeMo container: its CUDA 13 needs an R580 or newer GPU driver, and
# Sherlock's GPU nodes run R550 (CUDA 12.4). CUDA 12 builds of PyTorch and Warp run on
# that driver. Runs on a login node; it needs no GPU.
set -euo pipefail

: "${CARDIAC_VENV:?source scripts/sherlock/env.sh first}"
: "${PIP_CACHE_DIR:?source scripts/sherlock/env.sh first}"

# Versions. PhysicsNeMo must match PHYSICSNEMO_TAG in scripts/setup_external.sh.
PHYSICSNEMO_VERSION=2.2.0
TORCH_VERSION=2.13.0
TORCHVISION_VERSION=0.28.0
TORCH_INDEX=https://download.pytorch.org/whl/cu126
WARP_VERSION=1.19.0
# PyPI's Warp wheels need CUDA 13; NVIDIA publishes CUDA 12 builds on GitHub.
WARP_WHEEL="https://github.com/NVIDIA/warp/releases/download/v${WARP_VERSION}/warp_lang-${WARP_VERSION}+cu12-py3-none-manylinux_2_28_x86_64.whl"

module load python/3.12.1

if [[ ! -x "$CARDIAC_VENV/bin/python" ]]; then
    python3 -m venv "$CARDIAC_VENV"
fi
py="$CARDIAC_VENV/bin/python"
"$py" -m pip install --upgrade pip

# Install the CUDA 12 builds first so PhysicsNeMo's own requirements are already met
# and pip does not replace them with the default (CUDA 13) builds.
"$py" -m pip install --index-url "$TORCH_INDEX" \
    "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
"$py" -m pip install "$WARP_WHEEL"
"$py" -m pip install \
    "nvidia-physicsnemo==$PHYSICSNEMO_VERSION" \
    "pyvista>=0.43" tabulate "tensorboard>=2.20" torchinfo

# Fail now, not in the first training job, if the pins were overridden.
"$py" - <<EOF
import torch, warp, physicsnemo
from physicsnemo.models.geotransolver import GeoTransolver  # noqa: F401
assert physicsnemo.__version__ == "$PHYSICSNEMO_VERSION", physicsnemo.__version__
assert torch.__version__.startswith("$TORCH_VERSION+cu12"), torch.__version__
assert warp.__version__.startswith("$WARP_VERSION"), warp.__version__
print("physicsnemo", physicsnemo.__version__, "| torch", torch.__version__, "| warp", warp.__version__)
EOF
echo "Environment ready at $CARDIAC_VENV. On a GPU node, check it with:"
echo "  $CARDIAC_VENV/bin/python $CARDIAC_REPO/scripts/sherlock/check_gpu.py"
