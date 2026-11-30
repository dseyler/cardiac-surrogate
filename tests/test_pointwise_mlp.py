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

N_NODES, N_GLOBAL = 50, 5


def make_sample():
    coords = torch.randn(N_NODES, 3)
    return SimSample(
        node_features={"coords": coords},
        node_target=torch.randn(N_NODES, 1, 3),
        global_features={f"p{i}": torch.rand(()) for i in range(N_GLOBAL)},
    )


def make_model(**overrides):
    kwargs = {"in_features": 3 + N_GLOBAL, "out_features": 3, "layer_size": 32, "num_layers": 3,
                  "skip_connections": True, "num_time_steps": 2}
    return PointwiseMLPOneShot(**{**kwargs, **overrides})


def test_forward_shape_and_gradients():
    sample, model = make_sample(), make_model()
    pred = model(sample=sample, data_stats={})
    assert pred.shape == sample.node_target.shape
    torch.nn.functional.mse_loss(pred, sample.node_target).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_prediction_is_coords_plus_network_output():
    sample, model = make_sample(), make_model()
    for p in model.final_layer.parameters():
        torch.nn.init.zeros_(p)
    pred = model(sample=sample, data_stats={})
    assert torch.allclose(pred[:, 0], sample.node_features["coords"])


def test_nodes_are_independent():
    sample, model = make_sample(), make_model()
    full = model(sample=sample, data_stats={})
    sample.node_features["coords"] = sample.node_features["coords"][:10]
    sample.node_target = sample.node_target[:10]
    assert torch.allclose(model(sample=sample, data_stats={}), full[:10], atol=1e-6)


def test_wrong_input_width_is_reported():
    with pytest.raises(ValueError, match="in_features"):
        make_model(in_features=4)(sample=make_sample(), data_stats={})


def test_out_features_too_small_for_frames():
    with pytest.raises(ValueError, match="too small"):
        make_model(num_time_steps=3)
