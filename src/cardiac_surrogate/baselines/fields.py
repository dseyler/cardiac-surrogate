"""Load displacement fields and parameters for models that treat each run as one vector.

This only works because every run shares one mesh: same nodes, same order, same
reference positions. ``load_split`` checks that and fails if it does not hold.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv

from cardiac_surrogate.conventions import (
    PARAMETERS,
    SPLITS,
    displacement_name,
    frames_available,
    prediction_subdir,
    subject_of,
)
from cardiac_surrogate.readers.surface_vtp import find_run_files, load_global_features


@dataclass
class SplitFields:
    """One split of the dataset as arrays.

    ``params`` is ``[n_runs, n_parameters]`` (scaled to [0, 1]), ``points`` is the shared
    reference geometry ``[N, 3]`` and ``displacements`` is ``[n_runs, N, 3]``, both in mm.
    """

    run_ids: list[str]
    params: np.ndarray
    points: np.ndarray
    displacements: np.ndarray


def load_split(
    data_root: str | os.PathLike,
    split: str,
    target_frame: int,
    parameters: Sequence[str] = PARAMETERS,
    subject: str | None = None,
) -> SplitFields:
    """Read every run of ``split`` from a compact dataset rooted at ``data_root``.

    In a dataset holding several subjects, ``subject`` selects the runs of one of them;
    the runs loaded together must share one mesh.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split '{split}', expected one of {SPLITS}")
    data_root = Path(data_root)
    run_files = find_run_files(data_root / split)
    if subject is not None:
        run_files = [p for p in run_files if subject_of(p.stem) == subject]
    if not run_files:
        of_subject = f" for subject '{subject}'" if subject else ""
        raise FileNotFoundError(f"no .vtp files{of_subject} in {data_root / split}")
    all_params = load_global_features(data_root / "global_features.json")
    array = displacement_name(target_frame)

    run_ids, params, displacements, points = [], [], [], None
    for path in run_files:
        run_id = path.stem
        if run_id not in all_params:
            raise KeyError(f"run '{run_id}' not found in {data_root / 'global_features.json'}")
        absent = [p for p in parameters if p not in all_params[run_id]]
        if absent:
            raise KeyError(f"run '{run_id}' has no value for parameter(s) {absent}")

        mesh = pv.read(path)
        if array not in mesh.point_data:
            raise KeyError(
                f"{path}: no array '{array}'. Frames in this file: "
                f"{frames_available(mesh.point_data.keys())}"
            )
        run_points = np.asarray(mesh.points, dtype=np.float64)
        if points is None:
            points = run_points
        elif run_points.shape != points.shape or not np.allclose(run_points, points, atol=1e-4):
            raise ValueError(
                f"{path}: reference mesh differs from {run_files[0].name}. These baselines "
                "need the same nodes in the same order in every run (in a dataset with "
                "several subjects, load one subject at a time)."
            )
        run_ids.append(run_id)
        params.append([float(all_params[run_id][p]) for p in parameters])
        displacements.append(np.asarray(mesh.point_data[array], dtype=np.float64))

    return SplitFields(run_ids, np.array(params), points, np.stack(displacements))


def write_predictions(
    run_dir: str | os.PathLike,
    data_root: str | os.PathLike,
    split: str,
    run_ids: Sequence[str],
    displacements: np.ndarray,
) -> None:
    """Write predicted geometries where the evaluation script looks for them.

    One file per run, ``<run_dir>/predicted_vtps/rank0/run_XXX/frame_000_pred.vtp`` (for the
    test split; see ``conventions.prediction_subdir`` for the others): the
    dataset mesh moved to the predicted positions, with the predicted displacement as a
    point array. This is the layout of the PhysicsNeMo recipe's inference output.
    """
    if len(run_ids) != len(displacements):
        raise ValueError(f"{len(run_ids)} run IDs but {len(displacements)} displacement fields")
    for run_id, displacement in zip(run_ids, displacements):
        source = pv.read(Path(data_root) / split / f"{run_id}.vtp")
        mesh = pv.PolyData(
            (np.asarray(source.points, float) + displacement).astype(np.float32),
            source.faces.copy(),
        )
        mesh.point_data["displacement"] = displacement.astype(np.float32)
        out_dir = Path(run_dir) / prediction_subdir(split) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        mesh.save(out_dir / "frame_000_pred.vtp")


def subjects_in(data_root: str | os.PathLike, split: str = "train") -> list[str | None]:
    """Subject IDs present in a split, sorted; ``[None]`` for a single-subject dataset."""
    found = {subject_of(p.stem) for p in find_run_files(Path(data_root) / split)}
    if None in found and len(found) > 1:
        raise ValueError(f"{Path(data_root) / split} mixes qualified and plain run IDs")
    return sorted(found, key=lambda s: s or "")
