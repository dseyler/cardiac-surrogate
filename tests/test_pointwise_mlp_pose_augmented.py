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

from cardiac_surrogate.models.pointwise_mlp import PointwiseMLPOneShot
from cardiac_surrogate.models.pointwise_mlp_local import PointwiseMLPLocalOneShot
from cardiac_surrogate.models.pointwise_mlp_pose_augmented import (
    PointwiseMLPLocalPoseAugmentedOneShot,
    PointwiseMLPPoseAugmentedOneShot,
)

N_NODES, N_GLOBAL = 400, 5
SMALL = {"in_features": 3 + N_GLOBAL, "out_features": 3, "layer_size": 16, "num_layers": 2,
         "activation_fn": "silu", "skip_connections": True, "num_time_steps": 2}
STATS = {"node": {"pos_mean": torch.tensor([-1.0, 2.0, 0.5]),
                  "pos_std": torch.tensor([21.0, 17.0, 24.0])}}
PAIRS = [(PointwiseMLPPoseAugmentedOneShot, PointwiseMLPOneShot),
         (PointwiseMLPLocalPoseAugmentedOneShot, PointwiseMLPLocalOneShot)]


def make_sample(seed=0):
    g = torch.Generator().manual_seed(seed)
    return SimSample(
        node_features={"coords": torch.randn(N_NODES, 3, generator=g)},
        node_target=torch.randn(N_NODES, 1, 3, generator=g),
        global_features={f"p{i}": torch.rand((), generator=g) for i in range(N_GLOBAL)},
    )


def make(cls, **overrides):
    torch.manual_seed(0)
    return cls(**{**SMALL, **overrides})


@pytest.mark.parametrize("augmented, base", PAIRS)
def test_evaluation_mode_is_the_base_model(augmented, base):
    sample = make_sample()
    model = make(augmented, max_rotation_deg=180.0).eval()
    reference = make(base).eval()
    reference.load_state_dict(model.state_dict())
    with torch.no_grad():
        assert torch.allclose(model(sample=sample, data_stats=STATS),
                              reference(sample=sample, data_stats=STATS))


@pytest.mark.parametrize("augmented, base", PAIRS)
def test_prediction_is_returned_in_the_original_pose(augmented, base):
    """With zero predicted displacement the output must be the input, whatever the pose."""
    sample = make_sample()
    model = make(augmented, max_rotation_deg=180.0, max_shift=20.0).train()
    # The output layer of the MLP itself (the ball-query modules come after it in
    # ``modules()``, so "the last Linear" would be the wrong one).
    for parameter in model.final_layer.parameters():
        torch.nn.init.zeros_(parameter)
    with torch.no_grad():
        pred = model(sample=sample, data_stats=STATS)
    assert pred.shape == sample.node_target.shape
    assert torch.allclose(pred[:, 0], sample.node_features["coords"], atol=1e-4)


@pytest.mark.parametrize("augmented, base", PAIRS)
def test_training_mode_changes_the_pose_and_trains(augmented, base):
    sample = make_sample()
    model = make(augmented, max_rotation_deg=180.0).train()
    with torch.no_grad():
        assert not torch.allclose(model(sample=sample, data_stats=STATS),
                                  model(sample=sample, data_stats=STATS))
    loss = torch.nn.functional.mse_loss(model(sample=sample, data_stats=STATS), sample.node_target)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
