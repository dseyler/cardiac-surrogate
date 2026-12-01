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

from cardiac_surrogate.models.geotransolver_self_attention import (
    GeoTransolverSelfAttentionOneShot,
)

N_NODES, N_GLOBAL = 400, 5
SMALL = {"out_dim": 3, "geometry_dim": 3, "slice_num": 8, "n_layers": 2, "use_te": False,
         "time_input": False, "include_local_features": True, "num_time_steps": 2}
CROSS_ATTENTION = ("cross_q", "cross_k", "cross_v", "state_mixing")


def make_sample(seed=0):
    g = torch.Generator().manual_seed(seed)
    return SimSample(
        node_features={"coords": torch.randn(N_NODES, 3, generator=g)},
        node_target=torch.randn(N_NODES, 1, 3, generator=g),
        global_features={f"p{i}": torch.rand((), generator=g) for i in range(N_GLOBAL)},
    )


def make_model():
    torch.manual_seed(0)
    return GeoTransolverSelfAttentionOneShot(functional_dim=3 + N_GLOBAL, global_dim=None, **SMALL)


def cross_attention_grads(model, sample):
    model(sample=sample, data_stats={}).sum().backward()
    return {
        name: None if p.grad is None else float(p.grad.abs().sum())
        for name, p in model.named_parameters()
        if any(key in name for key in CROSS_ATTENTION)
    }


def test_forward_shape():
    sample = make_sample()
    assert make_model()(sample=sample, data_stats={}).shape == sample.node_target.shape


def test_cross_attention_is_off():
    grads = cross_attention_grads(make_model(), make_sample())
    assert grads, "expected the cross-attention weights to exist"
    assert all(g is None or g == 0 for g in grads.values())


def test_standard_model_does_use_cross_attention():
    """The same check on the recipe's model, so the test above cannot pass by accident."""
    torch.manual_seed(0)
    model = GeoTransolverOneShot(functional_dim=3, global_dim=N_GLOBAL, **SMALL)
    grads = cross_attention_grads(model, make_sample())
    assert any(g for g in grads.values())


def test_output_depends_on_parameters():
    model, sample = make_model().eval(), make_sample()
    with torch.no_grad():
        before = model(sample=sample, data_stats={})
        sample.global_features = {k: v + 0.5 for k, v in sample.global_features.items()}
        after = model(sample=sample, data_stats={})
    assert not torch.allclose(before, after)


def test_global_context_is_rejected():
    with pytest.raises(ValueError, match="global_dim must be null"):
        GeoTransolverSelfAttentionOneShot(functional_dim=8, global_dim=5, **SMALL)
