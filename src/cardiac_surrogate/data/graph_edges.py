"""Graph edges for a closed surface mesh made of several separate surfaces.

The surface files hold the boundary of the tissue: the epicardium (with the base) and the
two endocardia, three closed meshes that share no node. A graph built from the triangle
edges alone has three pieces, and a graph network on it could never pass a message
through the wall, from the inner to the outer surface.

``through_wall_edges`` joins them. From every node a ray goes into the tissue, against
the outward normal (``normals.vertex_normals``), to the first triangle it meets: the
surface on the other side of the wall. The node is linked to that triangle's nearest
corner. A ray that starts into the tissue leaves it at the first surface it crosses, so
no edge passes through a cavity.

``surface_graph_edges`` returns the triangle edges and the through-wall edges together,
for the reader option ``graph_edges: triangles_and_wall``.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv

from cardiac_surrogate.data.normals import _triangles, check_outward, vertex_normals

# A ray starts this far inside the tissue, and a hit closer than MIN_HIT counts as the
# node's own surface (mesh units: mm in the dataset; the mesh edges are about 1.2 mm).
_START = 1e-3
MIN_HIT = 0.05


def triangle_edges(faces: np.ndarray) -> np.ndarray:
    """The edges of the triangles, ``[E, 2]``, each once with the smaller index first."""
    corners = _triangles(faces).astype(np.int64)
    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def through_wall_edges(
    points: np.ndarray, faces: np.ndarray, max_length: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """One edge per node to the surface across the wall, and the wall thickness there.

    Returns ``edges`` ``[M, 2]`` (node, node across the wall) and ``lengths`` ``[M]``, the
    distance along the ray to the hit. A node whose ray meets no triangle within
    ``max_length`` gets no edge. The mesh must be closed and wound outward
    (``normals.check_outward``), since the normals decide which side is the tissue.
    """
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
    from vtkmodules.vtkFiltersGeneral import vtkOBBTree

    points = np.asarray(points, dtype=np.float64)
    corners = _triangles(faces).astype(np.int64)
    check_outward(points, corners)
    inward = -vertex_normals(points, corners)

    flat = np.hstack([np.full((len(corners), 1), 3), corners]).ravel()
    polydata = pv.PolyData(points, flat)
    tree = vtkOBBTree()
    tree.SetDataSet(polydata)
    tree.BuildLocator()

    hits, cell_ids = vtkPoints(), vtkIdList()
    sources, targets, lengths = [], [], []
    for i in range(len(points)):
        start = points[i] + _START * inward[i]
        tree.IntersectWithLine(start, points[i] + max_length * inward[i], hits, cell_ids)
        n_hits = hits.GetNumberOfPoints()
        if n_hits == 0:
            continue
        where = vtk_to_numpy(hits.GetData()).reshape(n_hits, 3)
        cell = np.array([cell_ids.GetId(k) for k in range(n_hits)])
        t = (where - points[i]) @ inward[i]
        keep = (t >= MIN_HIT) & ~(corners[cell] == i).any(axis=1)
        if not keep.any():
            continue
        k = np.flatnonzero(keep)[np.argmin(t[keep])]
        triangle = corners[cell[k]]
        nearest = triangle[np.argmin(np.linalg.norm(points[triangle] - where[k], axis=1))]
        sources.append(i)
        targets.append(int(nearest))
        lengths.append(float(t[k]))
    edges = np.stack([np.array(sources, dtype=np.int64), np.array(targets, dtype=np.int64)],
                     axis=1) if sources else np.zeros((0, 2), dtype=np.int64)
    return edges, np.array(lengths, dtype=np.float64)


def surface_graph_edges(
    points: np.ndarray, faces: np.ndarray, max_length: float = 30.0
) -> np.ndarray:
    """Triangle edges and through-wall edges, ``[E, 2]``, each once, smaller index first."""
    wall, _ = through_wall_edges(points, faces, max_length)
    edges = np.concatenate([triangle_edges(faces), np.sort(wall, axis=1)])
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(edges, axis=0)


def n_components(n_nodes: int, edges: np.ndarray) -> int:
    """Number of connected pieces of the graph with these edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    adjacency = coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_nodes, n_nodes)
    )
    return int(connected_components(adjacency, directed=False)[0])
