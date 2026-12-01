"""Put several hearts in a common pose using their shape only.

Each heart is centred on the area-weighted centroid of its reference surface and then
rotated about that point onto a reference heart. No anatomical labels, fibres or
landmarks are used. The transform of a heart is ``x' = R (x - c)``; row-vector arrays
are transformed as ``(x - c) @ R.T`` and displacement vectors as ``u @ R.T``.
"""

from __future__ import annotations

import numpy as np


def surface_centroid(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted centroid of a triangle surface.

    ``faces`` is the flat VTK array ``[3, i, j, k, 3, i, j, k, ...]``. Weighting by area
    makes the result independent of how finely each part of the surface is meshed.
    """
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(faces).reshape(-1, 4)
    if not (triangles[:, 0] == 3).all():
        raise ValueError("surface_centroid needs an all-triangle surface")
    a, b, c = (points[triangles[:, k]] for k in (1, 2, 3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return (area[:, None] * (a + b + c) / 3.0).sum(axis=0) / area.sum()


def fit_rotation(
    points: np.ndarray,
    reference_points: np.ndarray,
    iterations: int = 60,
    trim_percentile: float = 95.0,
) -> np.ndarray:
    """Rotation ``R`` (3x3, about the origin) that best lays ``points`` onto the reference.

    Iterative closest point: match every point to its nearest reference point, solve for
    the best rotation (Kabsch), repeat. The worst matches (above ``trim_percentile``) are
    ignored in each step so that parts present in only one heart do not drive the fit.
    Both point sets must already be centred. This converges to the nearest local optimum,
    so the hearts must start within a few tens of degrees of each other.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    reference_points = np.asarray(reference_points, dtype=np.float64)
    tree = cKDTree(reference_points)
    rotation = np.eye(3)
    for _ in range(iterations):
        moved = points @ rotation.T
        distance, index = tree.query(moved)
        keep = distance <= np.percentile(distance, trim_percentile)
        u, _, vt = np.linalg.svd(moved[keep].T @ reference_points[index[keep]])
        fix = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
        rotation = (vt.T @ fix @ u.T) @ rotation
    return rotation


def mean_surface_distance(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """Mean nearest-neighbour distance between two point sets, averaged over both directions."""
    from scipy.spatial import cKDTree

    a, b = np.asarray(points_a, float), np.asarray(points_b, float)
    return float(0.5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()))


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Angle of a rotation matrix, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))))
