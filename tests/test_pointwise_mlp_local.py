"""Needs PyTorch, PhysicsNeMo (with Warp) and the crash recipe; skipped elsewhere."""

import itertools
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

from cardiac_surrogate.models.pointwise_mlp_local import PointwiseMLPLocalOneShot

N_GLOBAL = 5
SPACING = 0.1  # grid spacing; the default radii are 0.05 and 0.25


def grid_coords(n=6):
    """``n**3`` points on a regular grid with spacing ``SPACING``; point 0 is the origin."""
    pts = [(i * SPACING, j * SPACING, k * SPACING) for i, j, k in itertools.product(range(n), repeat=3)]
    return torch.tensor(pts, dtype=torch.float32)


def make_sample(coords=None):
    coords = grid_coords() if coords is None else coords
    return SimSample(
        node_features={"coords": coords},
        node_target=torch.randn(len(coords), 1, 3),
        # Fixed values, so that two samples differ only in their coordinates.
        global_features={f"p{i}": torch.tensor(0.1 * (i + 1)) for i in range(N_GLOBAL)},
    )


def make_model(**overrides):
    kwargs = {"in_features": 3 + N_GLOBAL, "out_features": 3, "layer_size": 32, "num_layers": 3,
              "skip_connections": True, "num_time_steps": 2}
    torch.manual_seed(0)
    return PointwiseMLPLocalOneShot(**{**kwargs, **overrides})


def index_of(coords, point):
    return int(torch.argmin((coords - torch.tensor(point)).norm(dim=1)))


def test_forward_shape_and_gradients():
    sample, model = make_sample(), make_model()
    pred = model(sample=sample, data_stats={})
    assert pred.shape == sample.node_target.shape
    torch.nn.functional.mse_loss(pred, sample.node_target).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_input_width_includes_local_features():
    model = make_model(n_hidden_local=16)
    assert model.point_in_features == 3 + N_GLOBAL
    assert model.in_features == 3 + N_GLOBAL + 16 * 2


def test_prediction_is_coords_plus_network_output():
    sample, model = make_sample(), make_model()
    for p in model.final_layer.parameters():
        torch.nn.init.zeros_(p)
    pred = model(sample=sample, data_stats={})
    assert torch.allclose(pred[:, 0], sample.node_features["coords"])


def test_only_nodes_within_the_largest_radius_matter():
    model = make_model().eval()
    coords = grid_coords()
    base = model(sample=make_sample(coords), data_stats={})[0]

    # A node well outside 0.25 of the origin, moved slightly (bounding box unchanged).
    far = coords.clone()
    far[index_of(coords, (0.4, 0.4, 0.3)), 0] += 0.01
    with torch.no_grad():
        assert torch.allclose(model(sample=make_sample(far), data_stats={})[0], base, atol=1e-6)

    # A neighbour within 0.25 of the origin, moved by the same amount.
    near = coords.clone()
    near[index_of(coords, (0.1, 0.1, 0.0)), 0] += 0.01
    with torch.no_grad():
        assert not torch.allclose(model(sample=make_sample(near), data_stats={})[0], base, atol=1e-6)


def test_wrong_input_width_is_reported():
    with pytest.raises(ValueError, match="in_features"):
        make_model(in_features=4)(sample=make_sample(), data_stats={})


def test_mismatched_radii_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        make_model(radii=[0.05, 0.25], neighbors_in_radius=[8])


def test_out_features_too_small_for_frames():
    with pytest.raises(ValueError, match="too small"):
        make_model(num_time_steps=3)
