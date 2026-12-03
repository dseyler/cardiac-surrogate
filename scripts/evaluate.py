#!/usr/bin/env python
"""Score predictions against the simulations and print one comparison table.

    python scripts/evaluate.py --target-frame 48 <run-dir> [<run-dir> ...]

Each run folder must hold predictions as written by the PhysicsNeMo recipe's inference
script or by ``scripts/run_classical_baselines.py``. A ``metrics.json`` with per-run
numbers is written into each folder. All errors are node distances in mm.

With ``--split train`` (or ``validation``) it scores predictions made for that split, read
from ``predicted_vtps_<split>/`` and written to ``metrics_<split>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cardiac_surrogate.conventions import prediction_subdir
from cardiac_surrogate.evaluation.metrics import evaluate_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="run folders to score")
    parser.add_argument("--data-root", default=os.environ.get("CARDIAC_DATA_ROOT"),
                        help="compact dataset root (default: $CARDIAC_DATA_ROOT)")
    parser.add_argument("--target-frame", type=int, required=True,
                        help="saved frame the models predict, e.g. 48 for RR40")
    parser.add_argument("--split", default="test",
                        help="dataset split the predictions are for (default: test). Another "
                             "split is read from predicted_vtps_<split>/ and its numbers are "
                             "written to metrics_<split>.json")
    args = parser.parse_args()
    if not args.data_root:
        parser.error("set --data-root or CARDIAC_DATA_ROOT")

    subdir = prediction_subdir(args.split)
    metrics_name = "metrics.json" if args.split == "test" else f"metrics_{args.split}.json"
    results = {}
    for run_dir in args.run_dirs:
        if not (run_dir / subdir).is_dir():
            print(f"skipping {run_dir.name}: no predictions yet ({subdir}/ missing)")
            continue
        result = evaluate_run_dir(run_dir, args.data_root, args.target_frame, args.split)
        (run_dir / metrics_name).write_text(json.dumps(result, indent=2))
        results[run_dir.name] = result

    if not results:
        parser.error("none of the given folders contains predictions")

    groups = [g for g in ("all", "heart", "slab") if any(g in r["summary"] for r in results.values())]
    width = max(len(name) for name in results)
    n_runs = {r["n_runs"] for r in results.values()}
    print(f"\nNode error in mm on the {args.split} split "
          f"({', '.join(str(n) for n in sorted(n_runs))} runs), target frame {args.target_frame}")
    for group in groups:
        print(f"\n[{group} nodes]")
        print(f"{'model':<{width}}  {'mean':>8}  {'worst run':>10}  {'max node':>9}  worst run id")
        for name, result in results.items():
            s = result["summary"].get(group)
            if s is None:
                continue
            print(f"{name:<{width}}  {s['mean_error']:>8.3f}  {s['worst_run_mean_error']:>10.3f}  "
                  f"{s['max_error']:>9.3f}  {s['worst_run']}")
    subjects = sorted({s for r in results.values() for s in r.get("by_subject", {})})
    if subjects:
        print("\n[all nodes, mean error by subject]")
        print(f"{'model':<{width}}  " + "  ".join(f"{s:>9}" for s in subjects))
        for name, result in results.items():
            by_subject = result.get("by_subject", {})
            cells = [f"{by_subject[s]['all']['mean_error']:>9.3f}" if s in by_subject else f"{'-':>9}"
                     for s in subjects]
            print(f"{name:<{width}}  " + "  ".join(cells))
    print("\nmean: node error averaged over nodes, then runs. worst run: highest per-run mean. "
          "max node: largest single-node error in any run.")


if __name__ == "__main__":
    main()
