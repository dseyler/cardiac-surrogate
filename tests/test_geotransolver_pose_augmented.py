"""Needs PyTorch, PhysicsNeMo and the crash recipe; skipped elsewhere (e.g. on a laptop)."""

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("physicsnemo")

_repo = Path(__file__).resolve().parents[1]
_recipe = Path(
    os.environ.get(
        "PHYSICSNEMO_CRASH_RECIPE",
        _repo / "external/physicsnemo/examples/structural_mechanics/crash",
    )
)
if not (_recipe / "rollout.py").is_file():
    pytest.skip(f"crash recipe not found at {_recipe}", allow_module_level=True)
sys.path.insert(0, str(_recipe))

from datapipe import SimSample
from rollout import GeoTransolverOneShot

from cardiac_surrogate.models.geotransolver_pose_augmented import (
    GeoTransolverPoseAugmentedOneShot,
    GeoTransolverSelfAttentionPoseAugmentedOneShot,
    random_rotation,
)
from cardiac_surrogate.models.geotransolver_self_attention import (
    GeoTransolverSelfAttentionOneShot,
)

N_NODES, N_GLOBAL = 400, 5
SMALL = {"functional_dim": 3, "global_dim": N_GLOBAL, "out_dim": 3, "geometry_dim": 3,
         "slice_num": 8, "n_layers": 2, "use_te": False, "time_input": False,
         "include_local_features": True, "num_time_steps": 2}
# Different scales per axis, as in the real data, so a rotation of normalised
# coordinates would not be a rotation of the heart.
STATS = {"node": {"pos_mean": torch.tensor([-1.0, 2.0, 0.5]),
                  "pos_std": torch.tensor([21.0, 17.0, 24.0])}}


def make_sample(seed=0):
    g = torch.Generator().manual_seed(seed)
    return SimSample(
        node_features={"coords": torch.randn(N_NODES, 3, generator=g)},
        node_target=torch.randn(N_NODES, 1, 3, generator=g),
        global_features={f"p{i}": torch.rand((), generator=g) for i in range(N_GLOBAL)},
    )


def make_model(**overrides):
    torch.manual_seed(0)
    return GeoTransolverPoseAugmentedOneShot(**{**SMALL, **overrides})


def zero_output(model):
    """Make the network predict zero displacement, so the prediction is the input pose."""
    last = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)


def test_random_rotation_is_a_rotation_within_the_limit():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        r = random_rotation(15.0, generator=g)
        assert torch.allclose(r @ r.T, torch.eye(3), atol=1e-5)
        assert torch.det(r) == pytest.approx(1.0, abs=1e-5)
        angle = torch.rad2deg(torch.acos(((torch.trace(r) - 1) / 2).clamp(-1, 1)))
        assert angle <= 15.0 + 1e-3
    assert torch.allclose(random_rotation(0.0), torch.eye(3))


def test_180_degrees_means_any_orientation_equally_likely():
    g = torch.Generator().manual_seed(0)
    rotations = torch.stack([random_rotation(180.0, generator=g) for _ in range(4000)])
    eye = torch.eye(3).expand_as(rotations)
    assert torch.allclose(rotations @ rotations.transpose(1, 2), eye, atol=1e-5)
    assert torch.allclose(torch.det(rotations), torch.ones(4000), atol=1e-5)
    # Uniform orientations: the image of any fixed vector is uniform on the sphere (mean
    # zero), and the rotation angle has mean 90 + 360 / pi^2 = 126.5 degrees. An angle
    # drawn evenly from 0 to 180 would have mean 90.
    assert rotations[:, :, 0].mean(dim=0).abs().max() < 0.05
    trace = rotations.diagonal(dim1=1, dim2=2).sum(dim=1)
    angle = torch.rad2deg(torch.acos(((trace - 1) / 2).clamp(-1, 1)))
    assert angle.mean() == pytest.approx(126.5, abs=2.0)
    assert angle.max() > 175.0


def test_evaluation_mode_is_the_recipe_model():
    sample = make_sample()
    model = make_model().eval()
    torch.manual_seed(0)
    reference = GeoTransolverOneShot(**SMALL).eval()
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.allclose(model(sample=sample, data_stats=STATS),
                              reference(sample=sample, data_stats=STATS))


def test_no_augmentation_when_both_limits_are_zero():
    sample = make_sample()
    model = make_model(max_rotation_deg=0.0, max_shift=0.0)
    with torch.no_grad():
        trained = model.train()(sample=sample, data_stats=STATS)
        evaluated = model.eval()(sample=sample, data_stats=STATS)
    assert torch.allclose(trained, evaluated, atol=1e-6)


def test_prediction_is_returned_in_the_original_pose():
    """With zero predicted displacement the output must be the input, whatever the pose."""
    sample = make_sample()
    model = make_model(max_rotation_deg=45.0, max_shift=20.0).train()
    zero_output(model)
    with torch.no_grad():
        pred = model(sample=sample, data_stats=STATS)
    assert pred.shape == sample.node_target.shape
    assert torch.allclose(pred[:, 0], sample.node_features["coords"], atol=1e-4)


def test_training_mode_changes_the_pose_and_keeps_the_sample():
    sample = make_sample()
    coords = sample.node_features["coords"].clone()
    model = make_model().train()
    with torch.no_grad():
        first = model(sample=sample, data_stats=STATS)
        second = model(sample=sample, data_stats=STATS)
    assert not torch.allclose(first, second)                    # a new pose each call
    assert torch.equal(sample.node_features["coords"], coords)  # the sample is untouched


def test_gradients_flow():
    sample = make_sample()
    model = make_model().train()
    loss = torch.nn.functional.mse_loss(model(sample=sample, data_stats=STATS), sample.node_target)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_statistics_are_required_and_limits_checked():
    with pytest.raises(ValueError, match="pos_mean"):
        make_model().train()(sample=make_sample(), data_stats={})
    with pytest.raises(ValueError, match="must not be negative"):
        make_model(max_shift=-1.0)


# ---- direction-vector node features (the surface normal) turn with the heart ----

FEATURE_STATS = {**STATS, "feature": {"feature_mean": torch.tensor([0.02, -0.01, 0.05]),
                                      "feature_std": torch.tensor([0.61, 0.52, 0.59])}}
_EPS = 1e-8


def make_sample_with_normals(seed=0):
    sample = make_sample(seed)
    g = torch.Generator().manual_seed(seed + 1)
    normals = torch.nn.functional.normalize(torch.randn(N_NODES, 3, generator=g), dim=1)
    f = FEATURE_STATS["feature"]
    features = (normals - f["feature_mean"]) / (f["feature_std"] + _EPS)
    return SimSample(node_features={**sample.node_features, "features": features},
                     node_target=sample.node_target, global_features=sample.global_features), normals


def test_static_features_are_refused_unless_declared_as_vectors():
    sample, _ = make_sample_with_normals()
    with pytest.raises(ValueError, match="rotate_vector_features"):
        make_model(functional_dim=6).train()(sample=sample, data_stats=FEATURE_STATS)
    with pytest.raises(ValueError, match="feature_mean"):
        make_model(functional_dim=6, rotate_vector_features=True).train()(
            sample=sample, data_stats=STATS)
    odd = SimSample(node_features={**sample.node_features,
                                   "features": torch.zeros(N_NODES, 4)},
                    node_target=sample.node_target, global_features=sample.global_features)
    with pytest.raises(ValueError, match="3-component"):
        make_model(functional_dim=7, rotate_vector_features=True).train()(
            sample=odd, data_stats=FEATURE_STATS)


def test_vector_features_turn_with_the_coordinates(monkeypatch):
    sample, normals = make_sample_with_normals()
    features = sample.node_features["features"].clone()
    seen = {}

    def record(self, sample, data_stats):
        seen["sample"] = sample
        return sample.node_features["coords"].unsqueeze(1)      # zero displacement

    monkeypatch.setattr(GeoTransolverOneShot, "forward", record)
    model = make_model(functional_dim=6, max_rotation_deg=180.0, max_shift=20.0,
                       rotate_vector_features=True).train()
    with torch.no_grad():
        pred = model(sample=sample, data_stats=FEATURE_STATS)

    mean, std = STATS["node"]["pos_mean"], STATS["node"]["pos_std"]
    before = sample.node_features["coords"] * std + mean
    after = seen["sample"].node_features["coords"] * std + mean
    # The rotation applied to the heart, recovered from the positions: x' - x'_0 = (x - x_0) R^T.
    rotation = torch.linalg.lstsq(before - before[0], after - after[0]).solution.T
    assert torch.allclose(rotation @ rotation.T, torch.eye(3), atol=1e-4)
    f = FEATURE_STATS["feature"]
    posed = seen["sample"].node_features["features"] * (f["feature_std"] + _EPS) + f["feature_mean"]
    assert torch.allclose(posed, normals @ rotation.T, atol=1e-4)      # turned, not shifted
    assert torch.allclose(posed.norm(dim=1), torch.ones(N_NODES), atol=1e-4)
    assert not torch.allclose(posed, normals, atol=1e-2)
    assert torch.equal(sample.node_features["features"], features)       # the sample is untouched
    assert torch.allclose(pred[:, 0], sample.node_features["coords"], atol=1e-4)


def test_vector_features_pass_unchanged_in_evaluation_mode(monkeypatch):
    sample, _ = make_sample_with_normals()
    seen = {}

    def record(self, sample, data_stats):
        seen["sample"] = sample
        return sample.node_features["coords"].unsqueeze(1)

    monkeypatch.setattr(GeoTransolverOneShot, "forward", record)
    make_model(functional_dim=6, rotate_vector_features=True).eval()(
        sample=sample, data_stats=FEATURE_STATS)
    assert seen["sample"] is sample


# ---- the same augmentation on the model without cross-attention ----

SMALL_SELF = {**SMALL, "functional_dim": 3 + N_GLOBAL, "global_dim": None}


def make_self_attention_model(**overrides):
    torch.manual_seed(0)
    return GeoTransolverSelfAttentionPoseAugmentedOneShot(**{**SMALL_SELF, **overrides})


def test_self_attention_evaluation_mode_is_the_unaugmented_model():
    sample = make_sample()
    model = make_self_attention_model().eval()
    torch.manual_seed(0)
    reference = GeoTransolverSelfAttentionOneShot(**SMALL_SELF).eval()
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.allclose(model(sample=sample, data_stats=STATS),
                              reference(sample=sample, data_stats=STATS))


def test_self_attention_prediction_is_returned_in_the_original_pose():
    sample = make_sample()
    model = make_self_attention_model(max_rotation_deg=45.0, max_shift=20.0).train()
    zero_output(model)
    with torch.no_grad():
        first = model(sample=sample, data_stats=STATS)
    assert first.shape == sample.node_target.shape
    assert torch.allclose(first[:, 0], sample.node_features["coords"], atol=1e-4)


def test_self_attention_training_mode_changes_the_pose_and_trains():
    sample = make_sample()
    model = make_self_attention_model().train()
    with torch.no_grad():
        assert not torch.allclose(model(sample=sample, data_stats=STATS),
                                  model(sample=sample, data_stats=STATS))
    loss = torch.nn.functional.mse_loss(model(sample=sample, data_stats=STATS), sample.node_target)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

