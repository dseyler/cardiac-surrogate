import numpy as np
import pytest
import pyvista as pv

from cardiac_surrogate.conventions import subject_of
from cardiac_surrogate.data.extract import extract_multi_subject
from cardiac_surrogate.readers.surface_vtp import Reader
from synthetic import heart_like_shape, make_full_dataset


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


# ---- several subjects: reading only some of them in a split ----


@pytest.fixture(scope="module")
def two_subject_dataset(tmp_path_factory):
    """Subjects "aa" and "bb" in one dataset: 3 training runs, 1 validation and 1 test run each."""
    root = tmp_path_factory.mktemp("subjects")
    a = make_full_dataset(root / "a", surface=heart_like_shape(60), n_frames=9)
    b = make_full_dataset(root / "b", surface=heart_like_shape(50), n_frames=9)
    out = root / "aligned"
    extract_multi_subject({"aa": a, "bb": b}, out, frames=[0, 8], reference="aa")
    return out


def subjects_read(dataset, split, n, subjects):
    """Subject of every run the reader returns, told apart by their node counts."""
    n_nodes = {}
    for path in sorted((dataset / "train").glob("*.vtp")):
        n_nodes.setdefault(pv.read(path).n_points, subject_of(path.stem))
    assert len(n_nodes) == 2
    _, _, point_data, global_features = read(dataset, split=split, n=n, subjects=subjects)
    assert len(point_data) == len(global_features) == n
    return [n_nodes[rec["coords"].shape[1]] for rec in point_data]


def test_subjects_are_selected_per_split(two_subject_dataset):
    held_out = {"train": ["aa"], "validation": ["bb"]}
    assert subjects_read(two_subject_dataset, "train", 3, held_out) == ["aa"] * 3
    assert subjects_read(two_subject_dataset, "validation", 1, held_out) == ["bb"]
    both = {"train": ["aa", "bb"]}
    assert subjects_read(two_subject_dataset, "train", 6, both) == ["aa"] * 3 + ["bb"] * 3


def test_unlisted_splits_read_every_subject(two_subject_dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the test split writes frame templates
    only_train = {"train": ["aa"]}
    assert subjects_read(two_subject_dataset, "validation", 2, only_train) == ["aa", "bb"]
    assert subjects_read(two_subject_dataset, "test", 2, only_train) == ["aa", "bb"]
    # Inference hands the reader one file at a time, of any subject.
    assert subjects_read(two_subject_dataset, "test", 1, {"train": ["bb"]}) == ["aa"]


def test_sample_count_must_match_the_selected_subjects(two_subject_dataset):
    for n in (2, 4):
        with pytest.raises(ValueError, match="must be equal"):
            read(two_subject_dataset, n=n, subjects={"train": ["aa"]})


def test_subject_without_files_is_an_error(two_subject_dataset):
    with pytest.raises(ValueError, match=r"no files of subject\(s\) \['cc'\]"):
        read(two_subject_dataset, n=3, subjects={"train": ["aa", "cc"]})


def test_subjects_validation():
    with pytest.raises(ValueError, match="test folder"):
        Reader(frames=[0, 8], subjects={"test": ["aa"]})
    with pytest.raises(ValueError, match="non-empty list"):
        Reader(frames=[0, 8], subjects={"train": []})
    with pytest.raises(ValueError, match="non-empty list"):
        Reader(frames=[0, 8], subjects={"train": "aa"})
    with pytest.raises(TypeError, match="must map"):
        Reader(frames=[0, 8], subjects=["aa"])
