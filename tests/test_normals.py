import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from cardiac_surrogate.data.normals import (
    add_normals_to_file,
    check_outward,
    signed_volume,
    vertex_normals,
)

REPO = Path(__file__).resolve().parents[1]


def sphere(radius=2.0):
    return pv.Sphere(radius=radius, theta_resolution=40, phi_resolution=40).triangulate().clean()


def test_sphere_normals_are_radial_and_unit():
    mesh = sphere()
    check_outward(mesh.points, mesh.faces)
    normals = vertex_normals(mesh.points, mesh.faces)
    radial = mesh.points / np.linalg.norm(mesh.points, axis=1, keepdims=True)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert np.einsum("ij,ij->i", normals, radial).min() > 0.995
    assert signed_volume(mesh.points, mesh.faces) == pytest.approx(4 / 3 * np.pi * 8, rel=0.02)


def test_cube_corner_normals_point_along_the_diagonal():
    mesh = pv.Cube().triangulate().clean()
    check_outward(mesh.points, mesh.faces)
    normals = vertex_normals(mesh.points, mesh.faces)
    diagonal = mesh.points / np.linalg.norm(mesh.points, axis=1, keepdims=True)
    assert np.einsum("ij,ij->i", normals, diagonal).min() > 0.9


def test_cavity_normals_point_into_the_cavity():
    """A hollow ball: on the inner surface, out of the material is towards the centre."""
    outer, inner = sphere(2.0), sphere(1.0)
    inner_faces = inner.faces.reshape(-1, 4)[:, [0, 1, 3, 2]].copy()      # wound the other way
    inner_faces[:, 1:] += outer.n_points
    points = np.vstack([outer.points, inner.points])
    faces = np.concatenate([outer.faces, inner_faces.ravel()])
    check_outward(points, faces)
    normals = vertex_normals(points, faces)
    radial = points / np.linalg.norm(points, axis=1, keepdims=True)
    along = np.einsum("ij,ij->i", normals, radial)
    assert along[:outer.n_points].min() > 0.99 and along[outer.n_points:].max() < -0.99


def test_inward_or_open_meshes_are_refused():
    mesh = sphere()
    flipped = mesh.faces.reshape(-1, 4)[:, [0, 1, 3, 2]].ravel()
    with pytest.raises(ValueError, match="inward"):
        check_outward(mesh.points, flipped)
    with pytest.raises(ValueError, match="not closed"):
        check_outward(mesh.points, mesh.faces.reshape(-1, 4)[1:].ravel())
    mixed = mesh.faces.reshape(-1, 4).copy()
    mixed[0] = mixed[0][[0, 1, 3, 2]]
    with pytest.raises(ValueError):
        check_outward(mesh.points, mixed.ravel())


def _dataset(tmp_path):
    root = tmp_path / "data"
    for split in ("train", "validation", "test"):
        (root / split).mkdir(parents=True)
        mesh = sphere()
        rng = np.random.default_rng(0)
        mesh.point_data["displacement_t000"] = np.zeros((mesh.n_points, 3), np.float32)
        mesh.point_data["displacement_t048"] = rng.normal(size=(mesh.n_points, 3)).astype(np.float32)
        mesh.point_data["region"] = rng.integers(1, 5, mesh.n_points).astype(np.int32)
        mesh.save(root / split / "aa_run_000.vtp", binary=True)
    (root / "manifest.json").write_text(json.dumps({"static_fields": ["region"]}, indent=2))
    return root


def test_add_normals_changes_nothing_else_and_can_be_repeated(tmp_path):
    root = _dataset(tmp_path)
    path = root / "train" / "aa_run_000.vtp"
    before = pv.read(path)
    assert add_normals_to_file(path) is True
    after = pv.read(path)
    assert np.array_equal(after.points, before.points)
    assert np.array_equal(after.faces, before.faces)
    assert sorted(after.point_data.keys()) == sorted([*before.point_data.keys(), "normal"])
    for name in list(before.point_data):
        assert after.point_data[name].dtype == before.point_data[name].dtype
        assert np.array_equal(after.point_data[name], before.point_data[name])
    assert after.point_data["normal"].dtype == np.float32
    assert np.allclose(np.linalg.norm(after.point_data["normal"], axis=1), 1.0, atol=1e-6)
    assert add_normals_to_file(path) is False
    assert not list(path.parent.glob("*adding_normals*"))


def test_a_bad_mesh_is_left_untouched(tmp_path):
    mesh = sphere()
    open_mesh = pv.PolyData(mesh.points, mesh.faces.reshape(-1, 4)[1:].ravel())
    path = tmp_path / "open.vtp"
    open_mesh.save(path)
    stamp = path.read_bytes()
    with pytest.raises(ValueError):
        add_normals_to_file(path)
    assert path.read_bytes() == stamp


def test_script_processes_all_splits_and_the_manifest(tmp_path):
    root = _dataset(tmp_path)
    run = lambda: subprocess.run([sys.executable, str(REPO / "scripts/add_normals.py"), str(root)],
                                 capture_output=True, text=True, check=True).stdout
    assert "to 3 file(s); 0 already had it" in run()
    assert "to 0 file(s); 3 already had it" in run()
    for split in ("train", "validation", "test"):
        assert "normal" in pv.read(root / split / "aa_run_000.vtp").point_data
    assert json.loads((root / "manifest.json").read_text())["static_fields"] == ["normal", "region"]


def test_aligned_extraction_turns_the_normals(tmp_path):
    from cardiac_surrogate.data.extract import extract_run
    from synthetic import rotation_about

    mesh = sphere()
    mesh.points = mesh.points * np.array([1.0, 0.7, 1.4], dtype=np.float32)   # not a sphere
    mesh.point_data["displacement_t000"] = np.zeros((mesh.n_points, 3), np.float32)
    mesh.point_data["normal"] = vertex_normals(mesh.points, mesh.faces).astype(np.float32)
    src, dst = tmp_path / "run_000.vtp", tmp_path / "out" / "run_000.vtp"
    mesh.save(src)
    rotation = rotation_about([1.0, 2.0, 0.5], 25.0)
    extract_run(src, dst, frames=[0], origin=np.array([0.3, -0.2, 0.1]), rotation=rotation)
    out = pv.read(dst)
    np.testing.assert_allclose(out.point_data["normal"], mesh.point_data["normal"] @ rotation.T,
                               atol=1e-6)
    np.testing.assert_allclose(out.point_data["normal"], vertex_normals(out.points, out.faces),
                               atol=1e-5)
