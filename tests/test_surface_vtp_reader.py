import numpy as np
import pytest
import pyvista as pv

from cardiac_surrogate.readers.surface_vtp import Reader


def read(compact_dataset, split="train", n=3, frames=(0, 8), **kw):
    return Reader(frames=list(frames), **kw)(
        data_dir=str(compact_dataset / split),
        num_samples=n,
        split=split,
        global_features_filepath=str(compact_dataset / "global_features.json"),
    )


def test_contract_shapes(compact_dataset):
    srcs, dsts, point_data, global_features = read(compact_dataset)
    assert len(srcs) == len(dsts) == len(point_data) == len(global_features) == 3
    n_points = pv.read(compact_dataset / "train" / "run_000.vtp").n_points
    for rec in point_data:
        assert rec["coords"].shape == (2, n_points, 3)
        assert rec["coords"].dtype == np.float32


def test_first_frame_is_the_reference_mesh(compact_dataset):
    _, _, point_data, _ = read(compact_dataset)
    mesh = pv.read(compact_dataset / "train" / "run_000.vtp")
    np.testing.assert_allclose(point_data[0]["coords"][0], mesh.points)
    np.testing.assert_allclose(
        point_data[0]["coords"][1], mesh.points + mesh.point_data["displacement_t008"], rtol=1e-6
    )


def test_frame_order_is_respected(compact_dataset):
    _, _, forward, _ = read(compact_dataset, frames=(0, 4, 8))
    _, _, reverse, _ = read(compact_dataset, frames=(8, 4, 0))
    np.testing.assert_array_equal(forward[0]["coords"], reverse[0]["coords"][::-1])


def test_global_features_follow_the_file_name(compact_dataset):
    import json

    expected = json.loads((compact_dataset / "global_features.json").read_text())
    _, _, _, global_features = read(compact_dataset)
    assert global_features == [expected[r] for r in ("run_000", "run_001", "run_003")]


def test_static_fields_passed_through(compact_dataset):
    _, _, point_data, _ = read(compact_dataset)
    assert set(point_data[0]["point_data"]) == {"fiber", "region", "surface_tag"}
    _, _, point_data, _ = read(compact_dataset, static_fields=["fiber"])
    assert set(point_data[0]["point_data"]) == {"fiber"}


def test_missing_frame_is_an_error(compact_dataset):
    with pytest.raises(KeyError, match=r"frame\(s\) \[5\]"):
        read(compact_dataset, frames=(0, 5))


def test_too_few_files_is_an_error(compact_dataset):
    with pytest.raises(ValueError, match="only 3"):
        read(compact_dataset, n=4)


def test_unknown_run_in_global_features(compact_dataset, tmp_path):
    (tmp_path / "gf.json").write_text("{}")
    with pytest.raises(KeyError, match="run_000"):
        Reader(frames=[0, 8])(data_dir=str(compact_dataset / "train"), num_samples=1,
                              split="train", global_features_filepath=str(tmp_path / "gf.json"))


def test_frames_validation():
    with pytest.raises(ValueError):
        Reader(frames=[0])
    with pytest.raises(ValueError):
        Reader(frames=[0, 0])


def test_test_split_writes_frame_templates(compact_dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    read(compact_dataset, split="test", n=1, frames=(0, 4, 8))
    frames = sorted(p.name for p in (tmp_path / "output_run_005").iterdir())
    assert frames == ["frame_000.vtp", "frame_001.vtp", "frame_002.vtp"]
    assert pv.read(tmp_path / "output_run_005" / "frame_000.vtp").n_cells > 0


def test_train_split_writes_nothing(compact_dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    read(compact_dataset)
    assert not list(tmp_path.iterdir())
