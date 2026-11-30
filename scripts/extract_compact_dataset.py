#!/usr/bin/env python3
"""Extract a compact training dataset from the full simulation output.

Example (frames 0, 4, ..., 76 of the surface meshes; the default):

    python scripts/extract_compact_dataset.py \
        --source /path/to/cardiac_dataset --output /path/to/tr1311_surface_compact

Run it where the full dataset lives, on a compute node (it reads every surface file).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardiac_surrogate.data.extract import extract_dataset


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True, help="full dataset root (contains surface/, splits.json)")
    p.add_argument("--output", required=True, help="compact dataset root to create")
    p.add_argument("--frames", type=int, nargs="+", default=list(range(0, 80, 4)),
                   help="saved-frame indices to keep (default: every 4th, 0..76)")
    p.add_argument("--fields", nargs="*", default=[],
                   help="extra per-frame fields to keep besides displacement, e.g. fiber_strain")
    p.add_argument("--workers", type=int, default=1, help="parallel processes")
    p.add_argument("--overwrite", action="store_true", help="write into a non-empty output folder")
    a = p.parse_args()

    manifest = extract_dataset(a.source, a.output, a.frames, a.fields,
                               workers=a.workers, overwrite=a.overwrite)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
