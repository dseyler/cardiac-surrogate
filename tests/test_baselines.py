import numpy as np
import pytest
import pyvista as pv

from cardiac_surrogate.baselines.classical import (
    MeanDisplacement,
    NoMotion,
    PcaGp,
    select_pca_gp,
)
from cardiac_surrogate.baselines.fields import load_split, write_predictions
from cardiac_surrogate.conventions import PARAMETERS

pytest.importorskip("sklearn")

# The synthetic fields are noise-free, which pushes the kernel fit to its bounds.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


def smooth_fields(n_runs, n_nodes=40, seed=0):
    """Fields that depend smoothly on 5 parameters through three spatial modes."""
    rng = np.random.default_rng(seed)
    modes = np.random.default_rng(99).normal(size=(3, n_nodes, 3))
    params = rng.random((n_runs, 5))
    weights = np.column_stack(
        [np.sin(2 * params[:, 0]), params[:, 1] * params[:, 2], np.exp(-params[:, 3])]
    )
    return params, np.einsum("rk,knd->rnd", weights, modes)


def test_load_split_matches_files(compact_dataset):
    train = load_split(compact_dataset, "train", target_frame=8)
    assert train.run_ids == ["run_000", "run_001", "run_003"]
    assert train.params.shape == (3, len(PARAMETERS))
    assert train.displacements.shape == (3, len(train.points), 3)

    mesh = pv.read(compact_dataset / "train" / "run_001.vtp")
    np.testing.assert_allclose(train.points, mesh.points, atol=1e-6)
    np.testing.assert_allclose(train.displacements[1], mesh.point_data["displacement_t008"])


def test_load_split_errors(compact_dataset):
    with pytest.raises(KeyError, match="displacement_t005"):
        load_split(compact_dataset, "train", target_frame=5)
    with pytest.raises(ValueError, match="unknown split"):
        load_split(compact_dataset, "holdout", target_frame=8)


def test_no_motion_and_mean():
    params, fields = smooth_fields(6)
    assert not NoMotion().fit(params, fields).predict(params[:2]).any()
    predicted = MeanDisplacement().fit(params, fields).predict(params[:2])
    assert predicted.shape == (2, *fields.shape[1:])
    np.testing.assert_allclose(predicted[1], fields.mean(axis=0))


def test_pca_gp_learns_parameter_dependence():
    train_params, train_fields = smooth_fields(60, seed=1)
    test_params, test_fields = smooth_fields(20, seed=2)

    def error(model):
        predicted = model.fit(train_params, train_fields).predict(test_params)
        return np.linalg.norm(predicted - test_fields, axis=-1).mean()

    model = PcaGp(n_components=3)
    assert error(model) < 0.1 * error(MeanDisplacement())
    assert model.explained_variance_ > 0.999


def test_pca_gp_rejects_too_many_components():
    params, fields = smooth_fields(4)
    with pytest.raises(ValueError, match="training runs"):
        PcaGp(n_components=4).fit(params, fields)


def test_select_pca_gp_uses_validation_and_skips_oversized():
    train_params, train_fields = smooth_fields(30, seed=1)
    val_params, val_fields = smooth_fields(8, seed=3)
    model, errors = select_pca_gp(
        train_params, train_fields, val_params, val_fields, candidates=(1, 3, 100)
    )
    assert set(errors) == {1, 3}
    assert model.n_components == 3 == min(errors, key=errors.get)


def test_write_predictions_layout(compact_dataset, tmp_path):
    test = load_split(compact_dataset, "test", target_frame=8)
    write_predictions(tmp_path / "run", compact_dataset, "test", test.run_ids, test.displacements)
    out = tmp_path / "run" / "predicted_vtps" / "rank0" / "run_005" / "frame_000_pred.vtp"
    mesh = pv.read(out)
    np.testing.assert_allclose(mesh.points, test.points + test.displacements[0], atol=1e-5)
    assert mesh.n_cells == pv.read(compact_dataset / "test" / "run_005.vtp").n_cells
