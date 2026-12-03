"""Node-wise distance between predicted and simulated geometries, in mm."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyvista as pv

from cardiac_surrogate.conventions import (
    SLAB_REGION,
    displacement_name,
    prediction_subdir,
    subject_of,
)


def node_error_summary(predicted: np.ndarray, exact: np.ndarray) -> dict[str, float]:
    """Summary of the per-node Euclidean distance between two ``[N, 3]`` point sets."""
    if predicted.shape != exact.shape:
        raise ValueError(f"shape mismatch: predicted {predicted.shape}, exact {exact.shape}")
    distance = np.linalg.norm(np.asarray(predicted, float) - np.asarray(exact, float), axis=-1)
    return {
        "mean": float(distance.mean()),
        "rms": float(np.sqrt((distance**2).mean())),
        "p95": float(np.percentile(distance, 95)),
        "max": float(distance.max()),
    }


def find_predictions(run_dir: str | os.PathLike, split: str = "test") -> dict[str, Path]:
    """Map run ID to the predicted mesh file inside a run folder.

    Expects ``<run_dir>/predicted_vtps/rank0/run_XXX/frame_000_pred.vtp``, the layout
    written by the recipe's inference script for a single target frame. Predictions for a
    split other than ``test`` are looked for in ``predicted_vtps_<split>/rank0``.
    """
    root = Path(run_dir) / prediction_subdir(split)
    if not root.is_dir():
        raise FileNotFoundError(f"no predictions found: {root} does not exist")
    found = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(folder.glob("*_pred.vtp"))
        if len(files) != 1:
            raise ValueError(
                f"{folder}: expected exactly one *_pred.vtp (one target frame), found {len(files)}"
            )
        found[folder.name] = files[0]
    if not found:
        raise FileNotFoundError(f"no run folders in {root}")
    return found


def evaluate_run_dir(
    run_dir: str | os.PathLike,
    data_root: str | os.PathLike,
    target_frame: int,
    split: str = "test",
) -> dict:
    """Score every prediction in ``run_dir`` against the dataset.

    The truth is ``points + displacement_t<target_frame>`` from
    ``<data_root>/<split>/run_XXX.vtp``. Errors are reported over all nodes and, where the
    dataset has a ``region`` array, separately for heart tissue and for the slab. For a
    dataset with several subjects the summary is also given per subject (``by_subject``).
    """
    predictions = find_predictions(run_dir, split)
    array = displacement_name(target_frame)
    per_run = {}
    for run_id, pred_path in predictions.items():
        truth_path = Path(data_root) / split / f"{run_id}.vtp"
        if not truth_path.is_file():
            raise FileNotFoundError(f"{pred_path}: no matching dataset file {truth_path}")
        truth = pv.read(truth_path)
        if array not in truth.point_data:
            raise KeyError(f"{truth_path}: no array '{array}'")
        exact = np.asarray(truth.points, float) + np.asarray(truth.point_data[array], float)
        predicted = np.asarray(pv.read(pred_path).points, float)
        if predicted.shape != exact.shape:
            raise ValueError(
                f"{pred_path}: {len(predicted)} nodes, but {truth_path} has {len(exact)}"
            )

        entry = {"all": node_error_summary(predicted, exact)}
        if "region" in truth.point_data:
            slab = np.asarray(truth.point_data["region"]) == SLAB_REGION
            if slab.any() and not slab.all():
                entry["heart"] = node_error_summary(predicted[~slab], exact[~slab])
                entry["slab"] = node_error_summary(predicted[slab], exact[slab])
        per_run[run_id] = entry

    subjects = sorted({subject_of(r) for r in per_run} - {None})
    result = {
        "units": "mm",
        "split": split,
        "target_frame": target_frame,
        "n_runs": len(per_run),
        "summary": _summarize(per_run),
    }
    if len(subjects) > 1:
        result["by_subject"] = {
            s: _summarize({r: e for r, e in per_run.items() if subject_of(r) == s})
            for s in subjects
        }
    result["per_run"] = per_run
    return result


def _summarize(per_run: dict) -> dict:
    """Aggregate per-run node errors: mean over runs, worst run, largest single-node error."""
    groups = sorted({g for entry in per_run.values() for g in entry})
    summary = {}
    for group in groups:
        runs = {r: e[group] for r, e in per_run.items() if group in e}
        means = {r: m["mean"] for r, m in runs.items()}
        worst = max(means, key=means.get)
        summary[group] = {
            "n_runs": len(runs),
            "mean_error": float(np.mean(list(means.values()))),
            "worst_run": worst,
            "worst_run_mean_error": means[worst],
            "max_error": float(max(m["max"] for m in runs.values())),
        }
    return summary
