"""Build a tiny fake dataset with the same layout as the full simulation output."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyvista as pv

PARAMS = ("tau_max", "param_a", "param_a4f", "b", "b4f")
N_FRAMES = 12
SPLITS = {
    "seed": 0,
    "train": ["run_000", "run_001", "run_003"],
    "validation": ["run_004"],
    "test": ["run_005"],
}


def make_full_dataset(root: Path, n_frames: int = N_FRAMES) -> Path:
    """Write ``root/surface/run_XXX.vtp`` plus the JSON files. ``run_002`` is a failed run."""
    rng = np.random.default_rng(0)
    sphere = pv.Sphere(theta_resolution=8, phi_resolution=8).triangulate()
    points = np.asarray(sphere.points, dtype=np.float32)
    (root / "surface").mkdir(parents=True)

    global_features, parameters_raw = {}, {}
    for i in range(6):
        run_id = f"run_{i:03d}"
        scaled = {k: float(v) for k, v in zip(PARAMS, rng.random(len(PARAMS)))}
        if i == 2:
            parameters_raw[run_id] = {"status": "failed", **scaled}
            continue
        parameters_raw[run_id] = {"status": "converged", **scaled}
        global_features[run_id] = scaled

        mesh = pv.PolyData(points.copy(), sphere.faces.copy())
        mesh.point_data["fiber"] = np.tile(np.float32([1, 0, 0]), (len(points), 1))
        mesh.point_data["region"] = np.ones(len(points), dtype=np.int32)
        mesh.point_data["surface_tag"] = np.full(len(points), 3, dtype=np.int32)
        for k in range(n_frames):
            # Radial contraction that depends on the run and grows with the frame index.
            u = -0.01 * k * (1 + scaled["tau_max"]) * points
            mesh.point_data[f"displacement_t{k:03d}"] = u.astype(np.float32)
            mesh.point_data[f"stress_t{k:03d}"] = np.zeros((len(points), 6), dtype=np.float32)
            mesh.point_data[f"fiber_strain_t{k:03d}"] = np.full(len(points), -0.01 * k, np.float32)
        mesh.save(root / "surface" / f"{run_id}.vtp")

    (root / "global_features.json").write_text(json.dumps(global_features))
    (root / "parameters_raw.json").write_text(json.dumps(parameters_raw))
    (root / "splits.json").write_text(json.dumps(SPLITS))
    return root
