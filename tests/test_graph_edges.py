import numpy as np
import pytest
import pyvista as pv

from cardiac_surrogate.data.graph_edges import (
    n_components,
    surface_graph_edges,
    through_wall_edges,
    triangle_edges,
)
from cardiac_surrogate.readers.surface_vtp import Reader


def sphere(radius, resolution=30):
    return pv.Sphere(radius=radius, theta_resolution=resolution,
                     phi_resolution=resolution).triangulate().clean()


def hollow_ball(outer_radius=2.0, inner_radius=1.5):
    """Two closed surfaces with tissue between them: the outer wound outward, the inner
    (the cavity) wound inward. Returns points, VTK faces and the number of outer nodes."""
    outer, inner = sphere(outer_radius), sphere(inner_radius)
    inner_faces = inner.faces.reshape(-1, 4)[:, [0, 1, 3, 2]].copy()
    inner_faces[:, 1:] += outer.n_points
    points = np.vstack([outer.points, inner.points]).astype(np.float64)
    faces = np.concatenate([outer.faces, inner_faces.ravel()])
    return points, faces, outer.n_points


def test_triangle_edges_of_a_cube():
    cube = pv.Cube().triangulate().clean()
    edges = triangle_edges(cube.faces)
    # 12 cube edges and one diagonal per square face.
    assert len(edges) == 12 + 6
    assert (edges[:, 0] < edges[:, 1]).all()
    assert len(np.unique(edges, axis=0)) == len(edges)


def test_through_wall_edges_cross_the_shell():
    points, faces, n_outer = hollow_ball()
    edges, lengths = through_wall_edges(points, faces)
    assert len(edges) == len(points)            # every ray reaches the other surface
    outer_side = edges < n_outer
    assert (outer_side[:, 0] != outer_side[:, 1]).all()
    # The ray runs along the radius, so it is as long as the wall is thick (the
    # flat triangles of the inner sphere lie slightly inside it).
    assert np.allclose(lengths, 0.5, atol=0.02)
    # The linked node is close to where the ray came out.
    gap = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
    assert gap.max() < 0.5 + 0.15


def test_solid_ball_rays_cross_to_the_far_side():
    mesh = sphere(1.0)
    edges, lengths = through_wall_edges(mesh.points, mesh.faces)
    assert len(edges) == mesh.n_points
    assert np.allclose(lengths, 2.0, atol=0.02)


def test_union_is_one_connected_graph():
    points, faces, _ = hollow_ball()
    assert n_components(len(points), triangle_edges(faces)) == 2
    edges = surface_graph_edges(points, faces)
    assert n_components(len(points), edges) == 1
    assert (edges[:, 0] < edges[:, 1]).all()
    assert len(np.unique(edges, axis=0)) == len(edges)


def test_short_rays_find_nothing():
    points, faces, _ = hollow_ball()
    edges, lengths = through_wall_edges(points, faces, max_length=0.3)
    assert len(edges) == 0 and len(lengths) == 0


def test_inward_or_open_meshes_are_refused():
    mesh = sphere(1.0)
    flipped = mesh.faces.reshape(-1, 4)[:, [0, 1, 3, 2]].ravel()
    with pytest.raises(ValueError, match="inward"):
        through_wall_edges(mesh.points, flipped)
    open_mesh = mesh.faces.reshape(-1, 4)[1:].ravel()
    with pytest.raises(ValueError, match="not closed"):
        through_wall_edges(mesh.points, open_mesh)


def read(compact_dataset, **kw):
    return Reader(frames=[0, 8], **kw)(
        data_dir=str(compact_dataset / "train"),
        num_samples=2,
        split="train",
        global_features_filepath=str(compact_dataset / "global_features.json"),
    )


def test_reader_returns_no_edges_by_default(compact_dataset):
    srcs, dsts, _, _ = read(compact_dataset)
    assert all(len(s) == 0 for s in srcs) and all(len(d) == 0 for d in dsts)


@pytest.mark.parametrize("kind", ["triangles", "triangles_and_wall"])
def test_reader_edges(compact_dataset, kind):
    srcs, dsts, point_data, _ = read(compact_dataset, graph_edges=kind)
    mesh = pv.read(compact_dataset / "train" / "run_000.vtp")
    expected = triangle_edges(mesh.faces) if kind == "triangles" \
        else surface_graph_edges(mesh.points, mesh.faces)
    for s, d, rec in zip(srcs, dsts, point_data):
        np.testing.assert_array_equal(np.stack([s, d], axis=1), expected)
        assert s.dtype == np.int64 and s.max() < rec["coords"].shape[1]
    if kind == "triangles_and_wall":
        assert len(expected) > len(triangle_edges(mesh.faces))


def test_reader_rejects_unknown_edges():
    with pytest.raises(ValueError, match="graph_edges"):
        Reader(frames=[0, 8], graph_edges="radius")
