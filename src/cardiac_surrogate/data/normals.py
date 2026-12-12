"""Outward unit normals of a closed surface mesh, one per node.

The surface files hold the boundary of the tissue as a watertight triangle mesh whose
triangles are wound so that their normals point out of the tissue: away from the wall on
the epicardium and into the blood on the endocardium. A node's normal is the
area-weighted mean of the normals of its triangles. It tells a model which side of the
wall a node is on, which the node's position alone does not.

``add_normals_to_file`` adds the normals to a dataset file as the point array ``normal``,
for use as a static node feature (``datapipe.static_features: [normal]``).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyvista as pv

NORMAL_FIELD = "normal"


def _triangles(faces: np.ndarray) -> np.ndarray:
    """Corner indices ``[M, 3]`` from a VTK face array (``3, i, j, k, 3, ...``) or as given."""
    faces = np.asarray(faces)
    if faces.ndim == 2 and faces.shape[1] == 3:
        return faces
    cells = faces.reshape(-1, 4)
    if not (cells[:, 0] == 3).all():
        raise ValueError("the surface must consist of triangles only")
    return cells[:, 1:]


def signed_volume(points: np.ndarray, faces: np.ndarray) -> float:
    """Volume enclosed by a closed mesh; positive when the triangle normals point outward."""
    points = np.asarray(points, dtype=np.float64)
    a, b, c = (points[_triangles(faces)[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def check_outward(points: np.ndarray, faces: np.ndarray) -> None:
    """Raise unless the mesh is closed, consistently wound and wound outward.

    Closed and consistently wound: every edge belongs to exactly two triangles, which run
    along it in opposite directions. Outward: the signed volume is positive.
    """
    corners = _triangles(faces).astype(np.int64)
    n = int(corners.max()) + 1
    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    forward = edges[:, 0] * n + edges[:, 1]
    backward = edges[:, 1] * n + edges[:, 0]
    if len(np.unique(forward)) != len(forward):
        raise ValueError("the surface is not consistently wound: an edge is used twice in "
                         "the same direction")
    if not np.isin(backward, forward).all():
        raise ValueError("the surface is not closed: an edge belongs to one triangle only")
    volume = signed_volume(points, faces)
    if volume <= 0:
        raise ValueError(f"the triangles are wound inward (signed volume {volume:.3g})")


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normal ``[N, 3]`` at every node: area-weighted mean of its triangles' normals.

    The direction follows the triangle winding; call ``check_outward`` first to be sure
    that is out of the enclosed volume.
    """
    points = np.asarray(points, dtype=np.float64)
    corners = _triangles(faces)
    a, b, c = (points[corners[:, i]] for i in range(3))
    area_normals = np.cross(b - a, c - a)          # length = 2 x triangle area
    normals = np.zeros_like(points)
    for i in range(3):
        np.add.at(normals, corners[:, i], area_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    if (length == 0).any():
        raise ValueError(f"{int((length == 0).sum())} node(s) have no triangle or a zero normal")
    return normals / length


def add_normals_to_file(path: str | os.PathLike) -> bool:
    """Add the array ``normal`` to one surface file, in place. Returns False if it was there.

    The normals are those of the mesh as stored (the input geometry). The file is replaced
    only after the new file has been read back and its points, triangles and every array
    it had before are found identical to the original's.
    """
    path = Path(path)
    mesh = pv.read(path)
    if NORMAL_FIELD in mesh.point_data:
        return False
    check_outward(mesh.points, mesh.faces)
    normals = vertex_normals(mesh.points, mesh.faces).astype(np.float32)

    out = mesh.copy(deep=True)
    out.point_data[NORMAL_FIELD] = normals
    tmp = path.with_name(path.stem + ".adding_normals" + path.suffix)
    try:
        out.save(tmp, binary=True)
        back = pv.read(tmp)
        same = (
            np.array_equal(np.asarray(back.points), np.asarray(mesh.points))
            and np.array_equal(np.asarray(back.faces), np.asarray(mesh.faces))
            and set(back.point_data.keys()) == set(mesh.point_data.keys()) | {NORMAL_FIELD}
            and all(
                np.asarray(back.point_data[name]).dtype == np.asarray(mesh.point_data[name]).dtype
                and np.array_equal(np.asarray(back.point_data[name]),
                                   np.asarray(mesh.point_data[name]))
                for name in list(mesh.point_data)
            )
            and all(np.array_equal(np.asarray(back.cell_data[name]),
                                   np.asarray(mesh.cell_data[name]))
                    for name in list(mesh.cell_data))
            and np.array_equal(np.asarray(back.point_data[NORMAL_FIELD]), normals)
        )
        if not same:
            raise RuntimeError(f"{path}: the rewritten file differs from the original; "
                               "left unchanged")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return True
