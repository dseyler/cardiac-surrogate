import json

import numpy as np
import pytest
import pyvista as pv

from cardiac_surrogate.baselines.classical import MeanDisplacement
from cardiac_surrogate.baselines.fields import load_split, subjects_in, write_predictions
from cardiac_surrogate.conventions import qualified_run_id, subject_of
from cardiac_surrogate.data.align import (
    fit_rotation,
    mean_surface_distance,
    rotation_angle_deg,
    surface_centroid,
)
from cardiac_surrogate.data.extract import extract_multi_subject
from cardiac_surrogate.evaluation.metrics import evaluate_run_dir
from synthetic import heart_like_shape, make_full_dataset, rotation_about

KNOWN_ROTATION = rotation_about([1.0, 2.0, 0.5], 12.0)
SHIFT = (40.0, -15.0, 7.0)


@pytest.fixture(scope="module")
def two_subjects(tmp_path_factory):
    """Subject "aa" in the reference pose; "bb" is the same shape, meshed differently,
    rotated by a known amount and shifted."""
    root = tmp_path_factory.mktemp("subjects")
    a = make_full_dataset(root / "a", surface=heart_like_shape(60), n_frames=9)
    b = make_full_dataset(root / "b", surface=heart_like_shape(50), n_frames=9,
                          rotation=KNOWN_ROTATION, shift=SHIFT)
    out = root / "aligned"
    manifest = extract_multi_subject({"aa": a, "bb": b}, out, frames=[0, 8], reference="aa")
    return a, b, out, manifest


def test_qualified_run_ids():
    assert qualified_run_id("tr1311", "run_017") == "tr1311_run_017"
    assert subject_of("tr1311_run_017") == "tr1311"
    assert subject_of("run_017") is None
    with pytest.raises(ValueError):
        qualified_run_id("TR-1311", "run_017")


def test_surface_centroid_ignores_mesh_density():
    coarse, fine = heart_like_shape(12), heart_like_shape(40)
    np.testing.assert_allclose(
        surface_centroid(coarse.points, coarse.faces),
        surface_centroid(fine.points, fine.faces), atol=0.02,
    )


def test_fit_rotation_recovers_known_rotation():
    reference = np.asarray(heart_like_shape(60).points, float)
    other = np.asarray(heart_like_shape(50).points, float) @ KNOWN_ROTATION.T
    reference = reference - reference.mean(0)
    other = other - other.mean(0)
    fitted = fit_rotation(other, reference)
    assert rotation_angle_deg(fitted @ KNOWN_ROTATION) < 0.5
    assert mean_surface_distance(other @ fitted.T, reference) < \
        0.5 * mean_surface_distance(other, reference)


def test_layout_and_metadata(two_subjects):
    _, _, out, manifest = two_subjects
    assert sorted(p.stem for p in (out / "train").glob("*.vtp")) == [
        "aa_run_000", "aa_run_001", "aa_run_003", "bb_run_000", "bb_run_001", "bb_run_003",
    ]
    splits = json.loads((out / "splits.json").read_text())
    features = json.loads((out / "global_features.json").read_text())
    assert splits["test"] == ["aa_run_005", "bb_run_005"]
    assert set(features) == {r for s in ("train", "validation", "test") for r in splits[s]}
    assert manifest["n_runs"] == {"train": 6, "validation": 2, "test": 2}
    assert manifest["reference_subject"] == "aa"
    assert manifest["subjects"]["aa"]["rotation_angle_deg"] == pytest.approx(0.0, abs=1e-6)
    assert manifest["subjects"]["bb"]["n_points"] != manifest["subjects"]["aa"]["n_points"]


def test_hearts_are_centred_and_aligned(two_subjects):
    _, _, out, manifest = two_subjects
    a = pv.read(out / "train" / "aa_run_000.vtp")
    b = pv.read(out / "train" / "bb_run_000.vtp")
    for mesh in (a, b):
        np.testing.assert_allclose(surface_centroid(mesh.points, mesh.faces), 0, atol=1e-4)
    info = manifest["subjects"]["bb"]
    assert info["rotation_angle_deg"] == pytest.approx(12.0, abs=0.5)
    assert rotation_angle_deg(np.array(info["rotation"]) @ KNOWN_ROTATION) < 0.5
    assert info["mean_distance_to_reference_aligned_mm"] < \
        0.5 * info["mean_distance_to_reference_centred_mm"]
    assert mean_surface_distance(a.points, b.points) == pytest.approx(
        info["mean_distance_to_reference_aligned_mm"], rel=1e-3)


def test_transform_matches_manifest_and_rotates_vectors(two_subjects):
    _, b_source, out, manifest = two_subjects
    info = manifest["subjects"]["bb"]
    rotation, centroid = np.array(info["rotation"]), np.array(info["centroid"])
    src = pv.read(b_source / "surface" / "run_001.vtp")
    out_mesh = pv.read(out / "train" / "bb_run_001.vtp")
    np.testing.assert_allclose(
        out_mesh.points, (np.asarray(src.points, float) - centroid) @ rotation.T, atol=1e-4)
    for name in ("displacement_t008", "fiber"):
        np.testing.assert_allclose(
            out_mesh.point_data[name],
            np.asarray(src.point_data[name], float) @ rotation.T, atol=1e-5)
    # Lengths are unchanged, so errors in mm mean the same in either frame.
    np.testing.assert_allclose(
        np.linalg.norm(out_mesh.point_data["displacement_t008"], axis=1),
        np.linalg.norm(src.point_data["displacement_t008"], axis=1), atol=1e-5)


def test_tensor_fields_are_refused(two_subjects, tmp_path):
    a, b, _, _ = two_subjects
    with pytest.raises(ValueError, match="cannot rotate array 'stress_t000'"):
        extract_multi_subject({"aa": a, "bb": b}, tmp_path / "out", frames=[0],
                              reference="aa", fields=["stress"])


def test_unknown_reference(two_subjects, tmp_path):
    a, b, _, _ = two_subjects
    with pytest.raises(KeyError, match="reference subject"):
        extract_multi_subject({"aa": a, "bb": b}, tmp_path / "out", frames=[0], reference="cc")


def test_baselines_load_one_subject_at_a_time(two_subjects):
    _, _, out, _ = two_subjects
    assert subjects_in(out) == ["aa", "bb"]
    with pytest.raises(ValueError, match="one subject at a time"):
        load_split(out, "train", target_frame=8)
    train = load_split(out, "train", target_frame=8, subject="bb")
    assert train.run_ids == ["bb_run_000", "bb_run_001", "bb_run_003"]
    with pytest.raises(FileNotFoundError, match="subject 'zz'"):
        load_split(out, "train", target_frame=8, subject="zz")


def test_evaluation_reports_each_subject(two_subjects, tmp_path):
    _, _, out, _ = two_subjects
    for subject, offset in (("aa", 0.0), ("bb", 3.0)):
        train = load_split(out, "train", target_frame=8, subject=subject)
        test = load_split(out, "test", target_frame=8, subject=subject)
        exact_plus_offset = test.displacements + np.array([offset, 0.0, 0.0])
        MeanDisplacement().fit(train.params, train.displacements)
        write_predictions(tmp_path / "run", out, "test", test.run_ids, exact_plus_offset)
    result = evaluate_run_dir(tmp_path / "run", out, target_frame=8)
    assert result["n_runs"] == 2
    assert result["by_subject"]["aa"]["all"]["mean_error"] == pytest.approx(0.0, abs=1e-5)
    assert result["by_subject"]["bb"]["all"]["mean_error"] == pytest.approx(3.0, abs=1e-5)
    assert result["summary"]["all"]["mean_error"] == pytest.approx(1.5, abs=1e-5)
    assert result["summary"]["all"]["worst_run"] == "bb_run_005"
