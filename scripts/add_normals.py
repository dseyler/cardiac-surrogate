#!/usr/bin/env python3
"""Add outward surface normals to the files of a compact dataset, in place.

Every ``.vtp`` file of the chosen splits gains the point array ``normal`` (unit vectors,
float32): the normal of the stored surface at each node, pointing out of the tissue. A
config uses it as a per-node input with ``datapipe.static_features: [normal]``.

    python scripts/add_normals.py $CARDIAC_DATA_ROOT_TR3

Nothing else in a file changes: a file is replaced only after its rewritten copy has been
read back and found identical in points, triangles and all existing arrays. Files that
already have the array are skipped, so the script can be run again.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardiac_surrogate.conventions import SPLITS
from cardiac_surrogate.data.normals import NORMAL_FIELD, add_normals_to_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("dataset_root", help="compact dataset root (contains train/, validation/, test/)")
    p.add_argument("--splits", nargs="+", default=list(SPLITS),
                   help="split folders to process (default: all three)")
    args = p.parse_args()

    root = Path(args.dataset_root)
    added = skipped = 0
    for split in args.splits:
        files = sorted((root / split).glob("*.vtp"))
        if not files:
            raise SystemExit(f"no .vtp files in {root / split}")
        for path in files:
            if add_normals_to_file(path):
                added += 1
            else:
                skipped += 1
        print(f"{split}: {len(files)} files", flush=True)

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        fields = manifest.get("static_fields")
        if isinstance(fields, list) and NORMAL_FIELD not in fields:
            manifest["static_fields"] = sorted([*fields, NORMAL_FIELD])
            manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"added '{NORMAL_FIELD}' to {added} file(s); {skipped} already had it")


if __name__ == "__main__":
    main()
