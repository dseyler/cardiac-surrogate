import itertools

import numpy as np
import pytest
import pyvista as pv
from scipy.spatial import cKDTree

from cardiac_surrogate.conventions import prediction_subdir
from cardiac_surrogate.data.resample import (
    dominant_corner_labels,
    fit_min_distance,
    interpolate,
    resample_split,
    sample_surface,
    single_label_triangles,
    triangle_areas,
    triangle_corners,
)
from cardiac_surrogate.evaluation.metrics import evaluate_run_dir
from cardiac_surrogate.readers.surface_vtp import Reader


@pytest.fixture(scope="module")
def sphere():
    surface = pv.Sphere(theta_resolution=24, phi_resolution=24).triangulate()
    return np.asarray(surface.points, dtype=np.float64), triangle_corners(surface.faces)


def distance_to_triangle_plane(position, points, corners, triangle):
    a, b, c = (points[corners[triangle, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.abs(((position - a) * normal).sum(axis=1))


@pytest.mark.parametrize("method", ["poisson", "area_random"])
def test_points_lie_on_their_triangles(sphere, method):
    points, corners = sphere
    triangle, weights = sample_surface(points, corners, 400, np.random.default_rng(0), method)
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    position = interpolate(points, corners, triangle, weights)
    assert distance_to_triangle_plane(position, points, corners, triangle).max() < 1e-12
    # Inside the sphere's hull but never deeper than the flat triangles themselves.
    radius = np.linalg.norm(position, axis=1)
    assert radius.max() <= 0.5 + 1e-9
    assert radius.min() > 0.5 * np.cos(np.pi / 12)


def test_linear_field_is_reproduced_exactly(sphere):
    points, corners = sphere
    matrix, offset = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0]]), np.array([0.5, -2.0])
    field = points @ matrix.T + offset
    triangle, weights = sample_surface(points, corners, 300, np.random.default_rng(1))
    position = interpolate(points, corners, triangle, weights)
    np.testing.assert_allclose(interpolate(field, corners, triangle, weights),
                               position @ matrix.T + offset, atol=1e-12)
    np.testing.assert_allclose(interpolate(field[:, 0], corners, triangle, weights),
                               position @ matrix[0] + offset[0], atol=1e-12)


def test_poisson_keeps_the_minimum_distance_and_the_count(sphere):
    points, corners = sphere
    n = 500
    spacing = fit_min_distance(points, corners, n, np.random.default_rng(2))
    for seed in (3, 4):
        triangle, weights = sample_surface(points, corners, n, np.random.default_rng(seed),
                                           min_distance=spacing)
        position = interpolate(points, corners, triangle, weights)
        nearest = cKDTree(position).query(position, k=2)[0][:, 1]
        assert nearest.min() >= spacing
        assert abs(len(position) - n) <= 0.05 * n


def test_poisson_is_more_even_than_area_random(sphere):
    points, corners = sphere

    def nearest_spread(method):
        triangle, weights = sample_surface(points, corners, 500, np.random.default_rng(5), method)
        position = interpolate(points, corners, triangle, weights)
        nearest = cKDTree(position).query(position, k=2)[0][:, 1]
        return nearest.std() / nearest.mean()

    assert nearest_spread("poisson") < 0.5 * nearest_spread("area_random")


def test_area_random_follows_area(sphere):
    points, corners = sphere
    areas = triangle_areas(points, corners)
    upper = points[corners].mean(axis=1)[:, 2] > 0
    triangle, _ = sample_surface(points, corners, 20000, np.random.default_rng(6), "area_random")
    assert len(triangle) == 20000
    assert upper[triangle].mean() == pytest.approx(areas[upper].sum() / areas.sum(), abs=0.02)


def test_only_allowed_triangles_are_sampled(sphere):
    points, corners = sphere
    labels = np.where(points[:, 2] > 0, 1, 2)
    allowed = single_label_triangles(labels, corners)
    assert 0 < allowed.sum() < len(corners)
    triangle, _ = sample_surface(points, corners, 300, np.random.default_rng(7),
                                 allowed=allowed)
    assert allowed[triangle].all()
    # Every point then has one label: that of all three corners of its triangle.
    point_labels = labels[corners[triangle]]
    assert (point_labels == point_labels[:, :1]).all()


def test_labels_come_from_the_dominant_corner(sphere):
    points, corners = sphere
    labels = np.where(points[:, 2] > 0, 1, 2)
    triangle, weights = sample_surface(points, corners, 2000, np.random.default_rng(10))
    got = dominant_corner_labels(labels, corners, triangle, weights)
    np.testing.assert_array_equal(got, labels[corners[triangle, weights.argmax(axis=1)]])
    mixed = ~single_label_triangles(labels, corners)[triangle]
    assert mixed.any() and set(got[mixed]) == {1, 2}
    # Away from the seam a point simply has its triangle's label.
    np.testing.assert_array_equal(got[~mixed], labels[corners[triangle[~mixed], 0]])


def test_same_seed_gives_the_same_cloud(sphere):
    points, corners = sphere
    first = sample_surface(points, corners, 200, np.random.default_rng(8))
    second = sample_surface(points, corners, 200, np.random.default_rng(8))
    other = sample_surface(points, corners, 200, np.random.default_rng(9))
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert len(first[0]) != len(other[0]) or not np.array_equal(first[0], other[0])


def test_bad_input_is_reported(sphere):
    points, corners = sphere
    with pytest.raises(ValueError, match="method"):
        sample_surface(points, corners, 10, np.random.default_rng(0), "grid")
    with pytest.raises(ValueError, match="positive area"):
        sample_surface(points, corners, 10, np.random.default_rng(0),
                       allowed=np.zeros(len(corners), dtype=bool))
    with pytest.raises(ValueError, match="all-triangle"):
        triangle_corners(np.array([4, 0, 1, 2, 4, 3, 2, 1]))


# ---- a whole split, written as point-cloud files ---------------------------------

@pytest.fixture(scope="module")
def resampled(compact_dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("resampled")
    records = {
        "train": resample_split(compact_dataset, out, "train", density=3.0, seed=1),
        "shared": resample_split(compact_dataset, out, "train", "shared", density=3.0, seed=1,
                                 shared_cloud=True),
        "test": resample_split(compact_dataset, out, "test", "test_random",
                               method="area_random", density=2.0),
    }
    return compact_dataset, out, records


def test_split_files_hold_the_interpolated_fields(resampled):
    source, out, records = resampled
    assert records["train"]["n_runs"] == 3
    for path in sorted((source / "train").glob("*.vtp")):
        original, cloud = pv.read(path), pv.read(out / "train" / path.name)
        assert cloud.n_points == pytest.approx(3 * original.n_points, rel=0.1)
        assert cloud.n_cells == cloud.n_points and len(cloud.faces) == 0     # points only
        assert set(cloud.point_data.keys()) == {
            "displacement_t000", "displacement_t004", "displacement_t008", "region"}
        # The synthetic displacement is a multiple of the position, so it stays one
        # after linear interpolation.
        position = np.asarray(cloud.points, float)
        nodes = np.asarray(original.points, float)
        factor = (np.asarray(original.point_data["displacement_t008"], float) * nodes).sum() \
            / (nodes * nodes).sum()
        np.testing.assert_allclose(cloud.point_data["displacement_t008"], factor * position,
                                   atol=1e-6)
        # On the flat triangles: never outside the sphere, never far inside it.
        radius = np.linalg.norm(position, axis=1)
        assert radius.max() <= 0.5 + 1e-6 and radius.min() > 0.4


def test_every_run_gets_its_own_cloud_unless_shared(resampled):
    _, out, records = resampled
    own = [pv.read(p).points for p in sorted((out / "train").glob("*.vtp"))]
    shared = [pv.read(p).points for p in sorted((out / "shared").glob("*.vtp"))]
    assert not any(a.shape == b.shape and np.allclose(a, b) for a, b in itertools.pairwise(own))
    for other in shared[1:]:
        np.testing.assert_array_equal(shared[0], other)
    assert records["shared"]["shared_cloud"] and records["train"]["min_distance"]["all"] > 0
    assert (out / "global_features.json").is_file() and (out / "resample_shared.json").is_file()


def test_reader_and_evaluation_accept_point_clouds(resampled, tmp_path, monkeypatch):
    _, out, _ = resampled
    monkeypatch.chdir(tmp_path)
    reader = Reader(frames=[0, 8])
    _, _, point_data, features = reader(
        data_dir=str(out / "test_random"), num_samples=1, split="test",
        global_features_filepath=str(out / "global_features.json"))
    coords = point_data[0]["coords"]
    assert coords.shape[0] == 2 and features[0]
    # The frame file the recipe's inference writes its prediction into has every point.
    template = pv.read(tmp_path / "output_run_005" / "frame_000.vtp")
    assert template.n_points == coords.shape[1]

    # A prediction written the way the recipe does it is scored against the cloud's truth.
    prediction = template.copy()
    prediction.points = coords[1] + np.float32(0.01)
    folder = tmp_path / "model" / prediction_subdir("test_random") / "run_005"
    folder.mkdir(parents=True)
    prediction.save(folder / "frame_000_pred.vtp")
    result = evaluate_run_dir(tmp_path / "model", out, 8, "test_random")
    assert result["summary"]["all"]["mean_error"] == pytest.approx(0.01 * np.sqrt(3), rel=1e-3)


def test_split_errors(compact_dataset, tmp_path):
    with pytest.raises(FileNotFoundError):
        resample_split(compact_dataset, tmp_path, "nothing")
    with pytest.raises(ValueError, match="plain name"):
        resample_split(compact_dataset, tmp_path, "test", "a/b")
    with pytest.raises(ValueError, match="source folder"):
        resample_split(compact_dataset, compact_dataset, "test")
    resample_split(compact_dataset, tmp_path, "test")
    with pytest.raises(FileExistsError):
        resample_split(compact_dataset, tmp_path, "test")
    resample_split(compact_dataset, tmp_path, "test", overwrite=True)
