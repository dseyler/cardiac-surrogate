#!/usr/bin/env python3
"""Write a copy of one split of a compact dataset with new points drawn on each surface.

Every run of a subject has the same surface nodes. This draws other points on the same
triangles (and carries the displacements over exactly), to test a model on points it was
not trained on, or to train it on a different point cloud for every run.

A resampled test set, scored like any other split (see docs/baselines.md):

    python scripts/resample_dataset.py --source $CARDIAC_DATA_ROOT_TR3 \
        --output /path/to/tr3_resampled --split test --out-split poisson1x_s0

A resampled training set:

    python scripts/resample_dataset.py --source $CARDIAC_DATA_ROOT_TR3 \
        --output /path/to/tr3_resampled --split train
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardiac_surrogate.data.resample import METHODS, resample_split


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True, help="compact dataset root (contains train/, test/, ...)")
    p.add_argument("--output", required=True, help="root of the resampled dataset")
    p.add_argument("--split", required=True, help="folder of the source to resample, e.g. test")
    p.add_argument("--out-split", help="folder to write in the output root (default: same as --split)")
    p.add_argument("--method", choices=METHODS, default="poisson",
                   help="poisson: roughly even spacing (default). area_random: independent "
                        "points, with gaps and clumps")
    p.add_argument("--density", type=float, default=1.0,
                   help="number of points as a multiple of the run's node count (default 1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shared-cloud", action="store_true",
                   help="one cloud per subject instead of one per run")
    p.add_argument("--overwrite", action="store_true", help="write into a non-empty output folder")
    a = p.parse_args()
    record = resample_split(a.source, a.output, a.split, a.out_split, a.method, a.density,
                            a.seed, a.shared_cloud, a.overwrite)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
