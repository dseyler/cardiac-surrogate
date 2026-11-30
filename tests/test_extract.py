import json

import numpy as np
import pytest
import pyvista as pv

from cardiac_surrogate.data.extract import extract_dataset
from synthetic import SPLITS


def test_layout_follows_splits(compact_dataset):
    for split in ("train", "validation", "test"):
        found = sorted(p.stem for p in (compact_dataset / split).glob("*.vtp"))
        assert found == SPLITS[split]
    for name in ("global_features.json", "splits.json", "parameters_raw.json", "manifest.json"):
        assert (compact_dataset / name).is_file()


def test_failed_run_is_not_extracted(compact_dataset):
    assert not list(compact_dataset.rglob("run_002.vtp"))


def test_only_selected_frames_and_static_fields_kept(compact_dataset):
    mesh = pv.read(compact_dataset / "train" / "run_000.vtp")
    assert sorted(mesh.point_data.keys()) == [
        "displacement_t000", "displacement_t004", "displacement_t008",
        "fiber", "region", "surface_tag",
    ]


def test_values_match_source(full_dataset, compact_dataset):
    src = pv.read(full_dataset / "surface" / "run_001.vtp")
    out = pv.read(compact_dataset / "train" / "run_001.vtp")
    np.testing.assert_array_equal(out.points, src.points)
    np.testing.assert_array_equal(out.faces, src.faces)
    np.testing.assert_array_equal(out.point_data["displacement_t008"],
                                  src.point_data["displacement_t008"])


def test_manifest(compact_dataset):
    manifest = json.loads((compact_dataset / "manifest.json").read_text())
    assert manifest["frames"] == [0, 4, 8]
    assert manifest["n_runs"] == {"train": 3, "validation": 1, "test": 1}
    assert manifest["per_frame_fields"] == ["displacement"]


def test_extra_fields(full_dataset, tmp_path):
    extract_dataset(full_dataset, tmp_path / "out", frames=[0, 4], fields=["fiber_strain"])
    mesh = pv.read(tmp_path / "out" / "test" / "run_005.vtp")
    assert "fiber_strain_t004" in mesh.point_data
    assert "stress_t004" not in mesh.point_data


def test_missing_frame_is_an_error(full_dataset, tmp_path):
    with pytest.raises(KeyError, match="missing array"):
        extract_dataset(full_dataset, tmp_path / "out", frames=[0, 99])


def test_refuses_to_overwrite(full_dataset, compact_dataset):
    with pytest.raises(FileExistsError):
        extract_dataset(full_dataset, compact_dataset, frames=[0, 4])
