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
    displacement_name,
    frame_array_name,
    frames_available,
)

METADATA_FILES = ("global_features.json", "splits.json", "parameters_raw.json")


def extract_run(
    src: Path,
    dst: Path,
    frames: Sequence[int],
    fields: Sequence[str] = (),
) -> dict:
    """Write a compact copy of one run's surface file. Returns a small summary."""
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

    out = pv.PolyData(np.asarray(mesh.points, dtype=np.float32), mesh.faces.copy())
    for name in STATIC_FIELDS:
        if name in names:
            out.point_data[name] = np.asarray(mesh.point_data[name])
    for name in wanted:
        out.point_data[name] = np.asarray(mesh.point_data[name], dtype=np.float32)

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
