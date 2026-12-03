import numpy as np
import pytest

from cardiac_surrogate.baselines.fields import load_split, write_predictions
from cardiac_surrogate.evaluation.metrics import (
    evaluate_run_dir,
    find_predictions,
    node_error_summary,
)


def test_node_error_summary():
    exact = np.zeros((4, 3))
    predicted = np.array([[3.0, 4.0, 0.0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    summary = node_error_summary(predicted, exact)
    assert summary["max"] == pytest.approx(5.0)
    assert summary["mean"] == pytest.approx(1.25)
    assert summary["rms"] == pytest.approx(2.5)
    with pytest.raises(ValueError, match="shape mismatch"):
        node_error_summary(predicted[:2], exact)


def test_perfect_and_shifted_predictions(compact_dataset, tmp_path):
    test = load_split(compact_dataset, "test", target_frame=8)

    write_predictions(tmp_path / "exact", compact_dataset, "test", test.run_ids, test.displacements)
    result = evaluate_run_dir(tmp_path / "exact", compact_dataset, target_frame=8)
    assert result["n_runs"] == 1
    assert result["summary"]["all"]["max_error"] < 1e-5

    shifted = test.displacements + np.array([0.0, 0.0, 2.0])
    write_predictions(tmp_path / "shifted", compact_dataset, "test", test.run_ids, shifted)
    result = evaluate_run_dir(tmp_path / "shifted", compact_dataset, target_frame=8)
    assert result["summary"]["all"]["mean_error"] == pytest.approx(2.0, abs=1e-5)
    assert result["summary"]["all"]["worst_run"] == "run_005"
    assert result["per_run"]["run_005"]["all"]["p95"] == pytest.approx(2.0, abs=1e-5)


def test_region_breakdown(compact_dataset, tmp_path):
    """Heart and slab are reported separately when the dataset marks a slab."""
    import shutil

    import pyvista as pv

    data = tmp_path / "data"
    shutil.copytree(compact_dataset, data)
    path = data / "test" / "run_005.vtp"
    mesh = pv.read(path)
    region = np.ones(mesh.n_points, dtype=np.int32)
    region[:10] = 2
    mesh.point_data["region"] = region
    mesh.save(path)

    test = load_split(data, "test", target_frame=8)
    predicted = test.displacements.copy()
    predicted[0, :10] += np.array([1.0, 0.0, 0.0])  # error only on the slab nodes
    write_predictions(tmp_path / "run", data, "test", test.run_ids, predicted)
    summary = evaluate_run_dir(tmp_path / "run", data, target_frame=8)["summary"]
    assert summary["slab"]["mean_error"] == pytest.approx(1.0, abs=1e-5)
    assert summary["heart"]["max_error"] < 1e-5


def test_missing_predictions(compact_dataset, tmp_path):
    with pytest.raises(FileNotFoundError, match="no predictions found"):
        find_predictions(tmp_path)
    test = load_split(compact_dataset, "test", target_frame=8)
    write_predictions(tmp_path / "run", compact_dataset, "test", test.run_ids, test.displacements)
    folder = tmp_path / "run" / "predicted_vtps" / "rank0"
    (folder / "run_005").rename(folder / "run_999")
    with pytest.raises(FileNotFoundError, match="no matching dataset file"):
        evaluate_run_dir(tmp_path / "run", compact_dataset, target_frame=8)


def test_other_splits_are_kept_apart_from_test(compact_dataset, tmp_path):
    train = load_split(compact_dataset, "train", target_frame=8)
    write_predictions(tmp_path / "run", compact_dataset, "train", train.run_ids, train.displacements)
    assert (tmp_path / "run" / "predicted_vtps_train" / "rank0" / "run_000").is_dir()
    with pytest.raises(FileNotFoundError, match="no predictions"):
        evaluate_run_dir(tmp_path / "run", compact_dataset, target_frame=8)
    result = evaluate_run_dir(tmp_path / "run", compact_dataset, target_frame=8, split="train")
    assert result["split"] == "train" and result["n_runs"] == len(train.run_ids)
    assert result["summary"]["all"]["max_error"] < 1e-5
    with pytest.raises(ValueError, match="plain name"):
        find_predictions(tmp_path / "run", split="../test")
