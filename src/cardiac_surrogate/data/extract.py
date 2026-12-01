"""Extract a compact training dataset from the full simulation output.

The full dataset stores 80 frames of displacement, stress and strain per run (about
170 MB per surface file). Training needs a handful of frames and no stress, so this
module writes slim per-run files holding only the selected frames, already sorted
into ``train/``, ``validation/`` and ``test/`` folders as the training recipe expects.

Layout of the full dataset (input) and of the compact dataset (output) is described in
docs/dataset.md.
"""

from __future__ import annotations

import datetime as _dt
import json
import shutil
import subprocess
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyvista as pv

from cardiac_surrogate.conventions import (
    SPLITS,
    STATIC_FIELDS,
    STATIC_VECTOR_FIELDS,
    displacement_name,
    frame_array_name,
    frames_available,
    qualified_run_id,
)
from cardiac_surrogate.data.align import (
    fit_rotation,
    mean_surface_distance,
    rotation_angle_deg,
    surface_centroid,
)

METADATA_FILES = ("global_features.json", "splits.json", "parameters_raw.json")


def extract_run(
    src: Path,
    dst: Path,
    frames: Sequence[int],
    fields: Sequence[str] = (),
    origin: np.ndarray | None = None,
    rotation: np.ndarray | None = None,
) -> dict:
    """Write a compact copy of one run's surface file. Returns a small summary.

    With ``origin`` and ``rotation`` the run is moved to the pose ``x' = R (x - origin)``:
    points are shifted and rotated, displacements and static direction vectors are rotated.
    """
    mesh = pv.read(src)
    names = set(mesh.point_data.keys())

    wanted = [displacement_name(f) for f in frames]
    wanted += [frame_array_name(field, f) for field in fields for f in frames]
    missing = [n for n in wanted if n not in names]
    if missing:
        raise KeyError(
            f"{src}: missing array(s) {missing[:5]}{'...' if len(missing) > 5 else ''}. "
            f"Displacement frames in this file: {frames_available(names)}"
        )

    moved = origin is not None or rotation is not None
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)

    def turn(vectors: np.ndarray, name: str) -> np.ndarray:
        if not moved:
            return vectors
        if vectors.ndim != 2 or vectors.shape[1] != 3:
            raise ValueError(
                f"{src}: cannot rotate array '{name}' with shape {vectors.shape}; only "
                "3-component vectors and the displacement are supported in an aligned dataset"
            )
        return vectors.astype(np.float64) @ rotation.T

    points = np.asarray(mesh.points, dtype=np.float64)
    if moved:
        points = (points - origin) @ rotation.T
    out = pv.PolyData(points.astype(np.float32), mesh.faces.copy())
    for name in STATIC_FIELDS:
        if name in names:
            values = np.asarray(mesh.point_data[name])
            if name in STATIC_VECTOR_FIELDS:
                values = turn(values, name).astype(values.dtype)
            out.point_data[name] = values
    for name in wanted:
        values = np.asarray(mesh.point_data[name])
        if moved and (name.startswith("displacement_t") or values.ndim > 1):
            values = turn(values, name)
        out.point_data[name] = values.astype(np.float32)

    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, binary=True)
    return {"run": src.stem, "n_points": int(out.n_points), "n_cells": int(out.n_cells)}


def extract_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    frames: Sequence[int],
    fields: Sequence[str] = (),
    mesh_subdir: str = "surface",
    workers: int = 1,
    overwrite: bool = False,
) -> dict:
    """Extract every run listed in the source ``splits.json``. Returns the manifest."""
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    frames = sorted({int(f) for f in frames})
    if not frames:
        raise ValueError("no frames selected")

    with open(source_dir / "splits.json") as f:
        splits = json.load(f)
    with open(source_dir / "global_features.json") as f:
        global_features = json.load(f)

    jobs = []
    for split in SPLITS:
        for run_id in splits[split]:
            if run_id not in global_features:
                raise KeyError(f"{run_id} is in splits.json but not in global_features.json")
            src = source_dir / mesh_subdir / f"{run_id}.vtp"
            if not src.is_file():
                raise FileNotFoundError(src)
            jobs.append((src, output_dir / split / f"{run_id}.vtp"))

    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{output_dir} is not empty (pass overwrite=True to replace)")
    output_dir.mkdir(parents=True, exist_ok=True)

    args = [(src, dst, frames, tuple(fields)) for src, dst in jobs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            summaries = list(pool.map(_extract_run_star, args))
    else:
        summaries = [_extract_run_star(a) for a in args]

    for name in METADATA_FILES:
        if (source_dir / name).is_file():
            shutil.copy2(source_dir / name, output_dir / name)

    manifest = {
        "description": "Compact extraction of a cardiac simulation dataset (see docs/dataset.md).",
        "source": "/".join(source_dir.resolve().parts[-2:]),
        "mesh": mesh_subdir,
        "frames": frames,
        "per_frame_fields": ["displacement", *fields],
        "static_fields": sorted(set(STATIC_FIELDS)),
        "n_runs": {split: len(splits[split]) for split in SPLITS},
        "n_points": sorted({s["n_points"] for s in summaries}),
        "n_cells": sorted({s["n_cells"] for s in summaries}),
        "code_commit": _git_commit(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def subject_transform(mesh_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Centroid and centred points of the reference surface in one run file."""
    mesh = pv.read(mesh_path)
    centroid = surface_centroid(mesh.points, mesh.faces)
    return centroid, np.asarray(mesh.points, dtype=np.float64) - centroid


def extract_multi_subject(
    sources: dict[str, str | Path],
    output_dir: str | Path,
    frames: Sequence[int],
    reference: str,
    fields: Sequence[str] = (),
    mesh_subdir: str = "surface",
    workers: int = 1,
    overwrite: bool = False,
) -> dict:
    """Extract several subjects into one dataset, in a common pose.

    ``sources`` maps a subject ID (lowercase letters and digits, e.g. ``"tr1311"``) to its
    full dataset folder. Every heart is centred on its surface centroid and rotated onto
    the ``reference`` subject by shape alone (see ``data/align.py``). Runs are named
    ``<subject>_run_XXX`` in the files and in the JSON metadata. Each subject keeps its
    own split from its ``splits.json``. Returns the manifest, which records every
    subject's transform so predictions can be mapped back to the original frame.
    """
    output_dir = Path(output_dir)
    sources = {subject: Path(path) for subject, path in sources.items()}
    frames = sorted({int(f) for f in frames})
    if not frames:
        raise ValueError("no frames selected")
    if reference not in sources:
        raise KeyError(f"reference subject '{reference}' is not among {sorted(sources)}")

    splits = {split: [] for split in SPLITS}
    global_features, parameters_raw, jobs, per_subject = {}, {}, [], {}
    first_run = {}
    for subject, source_dir in sources.items():
        with open(source_dir / "splits.json") as f:
            subject_splits = json.load(f)
        with open(source_dir / "global_features.json") as f:
            subject_features = json.load(f)
        raw_path = source_dir / "parameters_raw.json"
        subject_raw = json.loads(raw_path.read_text()) if raw_path.is_file() else {}
        for run_id, values in subject_raw.items():
            parameters_raw[qualified_run_id(subject, run_id)] = values
        for split in SPLITS:
            for run_id in subject_splits[split]:
                if run_id not in subject_features:
                    raise KeyError(
                        f"{subject}: {run_id} is in splits.json but not in global_features.json"
                    )
                src = source_dir / mesh_subdir / f"{run_id}.vtp"
                if not src.is_file():
                    raise FileNotFoundError(src)
                qualified = qualified_run_id(subject, run_id)
                splits[split].append(qualified)
                global_features[qualified] = subject_features[run_id]
                jobs.append((subject, src, output_dir / split / f"{qualified}.vtp"))
                first_run.setdefault(subject, src)
        per_subject[subject] = {
            "source": "/".join(source_dir.resolve().parts[-2:]),
            "n_runs": {split: len(subject_splits[split]) for split in SPLITS},
        }

    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{output_dir} is not empty (pass overwrite=True to replace)")
    output_dir.mkdir(parents=True, exist_ok=True)

    # One transform per subject, from the reference geometry stored in its first run.
    _, reference_points = subject_transform(first_run[reference])
    transforms = {}
    for subject, src in first_run.items():
        centroid, centred = subject_transform(src)
        rotation = np.eye(3) if subject == reference else fit_rotation(centred, reference_points)
        transforms[subject] = (centroid, rotation)
        per_subject[subject].update(
            centroid=[float(v) for v in centroid],
            rotation=[[float(v) for v in row] for row in rotation],
            rotation_angle_deg=rotation_angle_deg(rotation),
            mean_distance_to_reference_centred_mm=mean_surface_distance(centred, reference_points),
            mean_distance_to_reference_aligned_mm=mean_surface_distance(
                centred @ rotation.T, reference_points
            ),
        )

    args = [(src, dst, frames, tuple(fields), *transforms[subject]) for subject, src, dst in jobs]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            summaries = list(pool.map(_extract_run_star, args))
    else:
        summaries = [_extract_run_star(a) for a in args]
    for (subject, _, _), summary in zip(jobs, summaries):
        per_subject[subject]["n_points"] = summary["n_points"]
        per_subject[subject]["n_cells"] = summary["n_cells"]

    for name, content in (
        ("global_features.json", global_features),
        ("splits.json", splits),
        ("parameters_raw.json", parameters_raw),
    ):
        (output_dir / name).write_text(json.dumps(content, indent=1) + "\n")

    manifest = {
        "description": (
            "Compact extraction of several cardiac simulation datasets in a common pose "
            "(see docs/dataset.md). Positions are x' = R (x - centroid) per subject."
        ),
        "mesh": mesh_subdir,
        "frames": frames,
        "per_frame_fields": ["displacement", *fields],
        "static_fields": sorted(set(STATIC_FIELDS)),
        "reference_subject": reference,
        "subjects": per_subject,
        "n_runs": {split: len(splits[split]) for split in SPLITS},
        "code_commit": _git_commit(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(output_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def _extract_run_star(args) -> dict:
    return extract_run(*args)


def _git_commit() -> str | None:
    """Commit of this repository, if it is a git checkout with at least one commit."""
    try:
        repo = Path(__file__).resolve().parents[3]
        out = subprocess.run(
            ["git", "-C", str(repo), "describe", "--always", "--dirty"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None
