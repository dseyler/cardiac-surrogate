#!/usr/bin/env python
"""Fit the baselines that need no neural network and write their test-set predictions.

    python scripts/run_classical_baselines.py --target-frame 48

Three run folders are created under the runs directory, one per baseline
(``<prefix>_no_motion``, ``<prefix>_mean``, ``<prefix>_pca_gp``), each with predictions
in the layout ``scripts/evaluate.py`` reads. Fitting uses the training runs; the number
of PCA components is chosen on the validation runs; the test runs are only predicted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardiac_surrogate.baselines.classical import MeanDisplacement, NoMotion, select_pca_gp
from cardiac_surrogate.baselines.fields import load_split, write_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", default=os.environ.get("CARDIAC_DATA_ROOT"),
                        help="compact dataset root (default: $CARDIAC_DATA_ROOT)")
    parser.add_argument("--runs-dir", default=os.environ.get("CARDIAC_RUNS_DIR"),
                        help="where run folders are written (default: $CARDIAC_RUNS_DIR)")
    parser.add_argument("--target-frame", type=int, required=True,
                        help="saved frame to predict, e.g. 48 for RR40")
    parser.add_argument("--prefix", default="tr1311_surface_rr80_to_rr40",
                        help="run folders are named <prefix>_<baseline>")
    parser.add_argument("--pca-components", type=int, nargs="+", default=[5, 10, 20, 40],
                        help="numbers of PCA components to try")
    args = parser.parse_args()
    if not args.data_root or not args.runs_dir:
        parser.error("set --data-root and --runs-dir (or CARDIAC_DATA_ROOT and CARDIAC_RUNS_DIR)")

    train = load_split(args.data_root, "train", args.target_frame)
    val = load_split(args.data_root, "validation", args.target_frame)
    test = load_split(args.data_root, "test", args.target_frame)
    print(f"{len(train.run_ids)} train / {len(val.run_ids)} validation / {len(test.run_ids)} "
          f"test runs, {len(train.points)} nodes, target frame {args.target_frame}")

    pca_gp, val_errors = select_pca_gp(
        train.params, train.displacements, val.params, val.displacements, args.pca_components
    )
    print("PCA + GP validation error (mm) by number of components:",
          {k: round(v, 3) for k, v in val_errors.items()}, f"-> using {pca_gp.n_components}")

    models = {
        "no_motion": (NoMotion().fit(train.params, train.displacements), {}),
        "mean": (MeanDisplacement().fit(train.params, train.displacements), {}),
        "pca_gp": (pca_gp, {
            "n_components": pca_gp.n_components,
            "explained_variance": pca_gp.explained_variance_,
            "validation_mean_error_mm_by_n_components": val_errors,
        }),
    }
    for name, (model, details) in models.items():
        run_dir = Path(args.runs_dir) / f"{args.prefix}_{name}"
        write_predictions(run_dir, args.data_root, "test", test.run_ids, model.predict(test.params))
        fit = {
            "baseline": name,
            "target_frame": args.target_frame,
            "n_train": len(train.run_ids),
            "n_validation": len(val.run_ids),
            **details,
        }
        (run_dir / "fit.json").write_text(json.dumps(fit, indent=2))
        print(f"wrote {len(test.run_ids)} predictions to {run_dir}")


if __name__ == "__main__":
    main()
