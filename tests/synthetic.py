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


def heart_like_shape(resolution: int) -> pv.PolyData:
    """A closed surface with no symmetry, so that its orientation is well defined."""
    surface = pv.Sphere(theta_resolution=resolution, phi_resolution=resolution).triangulate()
    p = np.asarray(surface.points, dtype=np.float64) * np.array([1.0, 0.7, 0.5])
    p[p[:, 0] > 0] *= np.array([1.5, 1.0, 1.0])       # longer on one side
    p[:, 1] += 0.3 * p[:, 0] ** 2                      # bent
    p[:, 2] += 0.2 * p[:, 0] * p[:, 1]                 # twisted
    surface.points = p
    return surface


def rotation_about(axis, degrees: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = np.radians(degrees)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def make_full_dataset(
    root: Path,
    n_frames: int = N_FRAMES,
    surface: pv.PolyData | None = None,
    rotation: np.ndarray | None = None,
    shift=(0.0, 0.0, 0.0),
) -> Path:
    """Write ``root/surface/run_XXX.vtp`` plus the JSON files. ``run_002`` is a failed run.

    ``surface`` replaces the default sphere; ``rotation`` and ``shift`` place the whole
    simulation (geometry, displacements and fibres) in another pose: ``x -> R x + shift``.
    """
    rng = np.random.default_rng(0)
    sphere = pv.Sphere(theta_resolution=8, phi_resolution=8).triangulate() if surface is None \
        else surface
    rotation = np.eye(3) if rotation is None else rotation
    base = np.asarray(sphere.points, dtype=np.float64)
    points = (base @ rotation.T + np.asarray(shift)).astype(np.float32)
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
        mesh.point_data["fiber"] = np.tile(np.float32(rotation @ [1, 0, 0]), (len(points), 1))
        mesh.point_data["region"] = np.ones(len(points), dtype=np.int32)
        mesh.point_data["surface_tag"] = np.full(len(points), 3, dtype=np.int32)
        for k in range(n_frames):
            # Radial contraction that depends on the run and grows with the frame index.
            u = -0.01 * k * (1 + scaled["tau_max"]) * (base @ rotation.T)
            mesh.point_data[f"displacement_t{k:03d}"] = u.astype(np.float32)
            mesh.point_data[f"stress_t{k:03d}"] = np.zeros((len(points), 6), dtype=np.float32)
            mesh.point_data[f"fiber_strain_t{k:03d}"] = np.full(len(points), -0.01 * k, np.float32)
        mesh.save(root / "surface" / f"{run_id}.vtp")

    (root / "global_features.json").write_text(json.dumps(global_features))
    (root / "parameters_raw.json").write_text(json.dumps(parameters_raw))
    (root / "splits.json").write_text(json.dumps(SPLITS))
    return root
