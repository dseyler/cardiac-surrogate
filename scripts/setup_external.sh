#!/usr/bin/env bash
# Fetch the pinned PhysicsNeMo checkout into external/ (git-ignored).
# The training and inference entry points are run from its crash recipe, unmodified.
set -euo pipefail

PHYSICSNEMO_TAG="v2.2.0"   # must match PHYSICSNEMO_VERSION in scripts/sherlock/setup_venv.sh

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$repo_root/external/physicsnemo"

if [[ -d "$dest/.git" ]]; then
    current="$(git -C "$dest" describe --tags --exact-match 2>/dev/null || echo unknown)"
    if [[ "$current" != "$PHYSICSNEMO_TAG" ]]; then
        echo "external/physicsnemo is at '$current', expected '$PHYSICSNEMO_TAG'." >&2
        echo "Remove external/physicsnemo and run this script again." >&2
        exit 1
    fi
    echo "external/physicsnemo already at $PHYSICSNEMO_TAG"
    exit 0
fi

mkdir -p "$repo_root/external"
git clone --depth 1 --branch "$PHYSICSNEMO_TAG" https://github.com/NVIDIA/physicsnemo.git "$dest"
echo "PhysicsNeMo $PHYSICSNEMO_TAG checked out in external/physicsnemo"
