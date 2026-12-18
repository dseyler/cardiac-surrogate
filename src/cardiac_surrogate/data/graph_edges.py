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

``cloud_graph_edges`` builds the same kind of graph for points drawn on a surface that
come without triangles of their own (the resampled test sets): each point is linked to
its ``k`` nearest points on the same closed surface, and through the wall to the point
nearest to where its ray, cast against the original surface, comes out. Reader option
``graph_edges: knn_and_wall``.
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


def _polydata(points: np.ndarray, corners: np.ndarray) -> pv.PolyData:
    flat = np.hstack([np.full((len(corners), 1), 3), corners]).ravel()
    return pv.PolyData(points, flat)


def _cast_rays(points, corners, origins, directions, skip, max_length):
    """First triangle hit by each ray ``origin + t * direction``, ``MIN_HIT <= t <= max_length``.

    ``skip(i, cells)`` marks the triangles ray ``i`` must ignore (its own surface). Yields
    ``(i, triangle index, hit point, t)`` for every ray that hits.
    """
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
    from vtkmodules.vtkFiltersGeneral import vtkOBBTree

    tree = vtkOBBTree()
    tree.SetDataSet(_polydata(points, corners))
    tree.BuildLocator()
    hits, cell_ids = vtkPoints(), vtkIdList()
    for i in range(len(origins)):
        start = origins[i] + _START * directions[i]
        tree.IntersectWithLine(start, origins[i] + max_length * directions[i], hits, cell_ids)
        n_hits = hits.GetNumberOfPoints()
        if n_hits == 0:
            continue
        where = vtk_to_numpy(hits.GetData()).reshape(n_hits, 3)
        cell = np.array([cell_ids.GetId(k) for k in range(n_hits)])
        t = (where - origins[i]) @ directions[i]
        keep = (t >= MIN_HIT) & ~skip(i, cell)
        if not keep.any():
            continue
        k = np.flatnonzero(keep)[np.argmin(t[keep])]
        yield i, int(cell[k]), where[k], float(t[k])


def _edge_array(sources, targets) -> np.ndarray:
    if not len(sources):
        return np.zeros((0, 2), dtype=np.int64)
    return np.stack([np.asarray(sources, dtype=np.int64), np.asarray(targets, dtype=np.int64)],
                    axis=1)


def through_wall_edges(
    points: np.ndarray, faces: np.ndarray, max_length: float = 30.0
) -> tuple[np.ndarray, np.ndarray]:
    """One edge per node to the surface across the wall, and the wall thickness there.

    Returns ``edges`` ``[M, 2]`` (node, node across the wall) and ``lengths`` ``[M]``, the
    distance along the ray to the hit. A node whose ray meets no triangle within
    ``max_length`` gets no edge. The mesh must be closed and wound outward
    (``normals.check_outward``), since the normals decide which side is the tissue.
    """
    points = np.asarray(points, dtype=np.float64)
    corners = _triangles(faces).astype(np.int64)
    check_outward(points, corners)
    inward = -vertex_normals(points, corners)

    sources, targets, lengths = [], [], []
    for i, cell, where, t in _cast_rays(points, corners, points, inward,
                                        lambda i, cells: (corners[cells] == i).any(axis=1),
                                        max_length):
        triangle = corners[cell]
        sources.append(i)
        targets.append(int(triangle[np.argmin(np.linalg.norm(points[triangle] - where, axis=1))]))
        lengths.append(t)
    return _edge_array(sources, targets), np.array(lengths, dtype=np.float64)


def surface_graph_edges(
    points: np.ndarray, faces: np.ndarray, max_length: float = 30.0
) -> np.ndarray:
    """Triangle edges and through-wall edges, ``[E, 2]``, each once, smaller index first."""
    wall, _ = through_wall_edges(points, faces, max_length)
    edges = np.concatenate([triangle_edges(faces), np.sort(wall, axis=1)])
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(edges, axis=0)


def cloud_graph_edges(
    cloud: np.ndarray, points: np.ndarray, faces: np.ndarray, k: int = 6,
    max_length: float = 30.0,
) -> np.ndarray:
    """Graph edges for ``cloud``, points lying on the closed surface ``points``, ``faces``.

    Each cloud point belongs to the triangle nearest to it, and through it to one of the
    surface's closed pieces and to that triangle's outward normal. It is linked to its
    ``k`` nearest cloud points on the same piece (``k = 6`` is the typical number of
    triangle neighbours of a mesh node), and to the cloud point nearest to where a ray
    from it into the tissue leaves the tissue (as in ``through_wall_edges``). Returns
    ``[E, 2]`` edges, each once, smaller index first.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from vtkmodules.vtkCommonCore import reference
    from vtkmodules.vtkCommonDataModel import vtkGenericCell, vtkStaticCellLocator

    cloud = np.asarray(cloud, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    corners = _triangles(faces).astype(np.int64)
    check_outward(points, corners)

    # Piece of the surface each triangle belongs to.
    tri = triangle_edges(corners)
    adjacency = coo_matrix((np.ones(len(tri)), (tri[:, 0], tri[:, 1])),
                           shape=(len(points), len(points)))
    piece_of_node = connected_components(adjacency, directed=False)[1]
    piece_of_triangle = piece_of_node[corners[:, 0]]
    a, b, c = (points[corners[:, i]] for i in range(3))
    face_normals = np.cross(b - a, c - a)
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)

    # Triangle under each cloud point.
    locator = vtkStaticCellLocator()
    locator.SetDataSet(_polydata(points, corners))
    locator.BuildLocator()
    closest, cell, sub, dist2 = [0.0, 0.0, 0.0], reference(0), reference(0), reference(0.0)
    generic = vtkGenericCell()
    triangle_of = np.empty(len(cloud), dtype=np.int64)
    for i, p in enumerate(cloud):
        locator.FindClosestPoint(p, closest, generic, cell, sub, dist2)
        triangle_of[i] = int(cell)
    piece = piece_of_triangle[triangle_of]

    edges = []
    for value in np.unique(piece):
        members = np.flatnonzero(piece == value)
        n_neighbours = min(k, len(members) - 1)
        if n_neighbours < 1:
            continue
        _, nearest = cKDTree(cloud[members]).query(cloud[members], n_neighbours + 1)
        for j in range(1, n_neighbours + 1):
            edges.append(np.stack([members, members[nearest[:, j]]], axis=1))

    whole = cKDTree(cloud)
    sources, targets = [], []
    for i, _, where, _ in _cast_rays(points, corners, cloud, -face_normals[triangle_of],
                                     lambda i, cells: cells == triangle_of[i], max_length):
        j = int(whole.query(where)[1])
        if j != i:
            sources.append(i)
            targets.append(j)
    edges.append(_edge_array(sources, targets))

    edges = np.sort(np.concatenate(edges), axis=1)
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
