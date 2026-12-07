"""GeoTransolver trained with random rigid poses, for the PhysicsNeMo crash recipe.

Two models: ``GeoTransolverPoseAugmentedOneShot`` is the recipe's ``GeoTransolverOneShot``
and ``GeoTransolverSelfAttentionPoseAugmentedOneShot`` is this package's
``GeoTransolverSelfAttentionOneShot`` (no cross-attention), each with one addition, active in training mode only: at
every step the input geometry is put in a random pose (a rotation about the origin of the
dataset plus a shift), the network predicts in that pose, and the prediction is moved back
to the original pose before it is returned. The recipe then compares it with the
unchanged target as usual.

Rigid motion does not change the mechanics, so the prediction for a moved heart must be
the moved prediction; training this way asks the network for exactly that, with no new
simulations. In evaluation mode each model is its base model, unchanged.

The pose is applied in physical coordinates (the normalisation statistics the recipe
passes in are used to leave and re-enter normalised coordinates), because the recipe
scales each axis differently and a rotation of normalised coordinates would distort the
heart. The loss is still the recipe's: a squared error in the normalised coordinates of
the original pose.

Must be imported from the recipe directory, as ``scripts/run_recipe.sh`` arranges.
"""

from __future__ import annotations

import math

import torch

# The recipe's own model and sample class; importable because the recipe directory is the
# working directory at run time.
from datapipe import SimSample
from rollout import GeoTransolverOneShot

from cardiac_surrogate.models.geotransolver_self_attention import (
    GeoTransolverSelfAttentionOneShot,
)


def random_rotation(max_degrees: float, device=None, generator=None) -> torch.Tensor:
    """Rotation matrix ``[3, 3]``.

    Below 180 degrees: axis uniform on the sphere, angle uniform in ``[0, max_degrees]``,
    so small rotations are as likely as large ones. At 180 degrees or more: any
    orientation, all equally likely (a uniform draw from the rotation group, made from a
    random unit quaternion). The two are different distributions: an angle drawn evenly
    up to 180 degrees would still favour orientations near the original one.
    """
    if max_degrees >= 180.0:
        w, x, y, z = torch.nn.functional.normalize(
            torch.randn(4, generator=generator), dim=0).tolist()
        rotation = torch.tensor([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        return rotation.to(device)
    axis = torch.randn(3, generator=generator)
    axis = axis / axis.norm().clamp_min(1e-12)
    angle = math.radians(max_degrees) * float(torch.rand((), generator=generator))
    x, y, z = axis.tolist()
    k = torch.tensor([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    rotation = torch.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    return rotation.to(device)


class _RandomPoseTraining:
    """Mixin for a one-shot model: random rigid pose in training mode, undone on the output.

    List it before the model class. Adds two parameters to those of the model:

    - ``max_rotation_deg``: largest rotation angle, in degrees. The axis is random.
      180 or more means any orientation, all equally likely (see ``random_rotation``).
    - ``max_shift``: largest shift along each axis, in the dataset's length unit (mm).

    Only positions are supported: no static node features (a vector feature would have to
    turn with the heart) and no extra target fields.
    """

    def __init__(self, *args, max_rotation_deg: float = 15.0, max_shift: float = 5.0, **kwargs):
        if max_rotation_deg < 0 or max_shift < 0:
            raise ValueError(
                f"max_rotation_deg ({max_rotation_deg}) and max_shift ({max_shift}) "
                "must not be negative"
            )
        super().__init__(*args, **kwargs)
        self.max_rotation_deg = float(max_rotation_deg)
        self.max_shift = float(max_shift)

    def forward(self, sample, data_stats: dict) -> torch.Tensor:
        if not self.training or (self.max_rotation_deg == 0 and self.max_shift == 0):
            return super().forward(sample, data_stats)

        coords = sample.node_features["coords"]
        if sample.node_features.get("features") is not None and \
                sample.node_features["features"].shape[-1] > 0:
            raise ValueError("pose augmentation supports coordinates only, not static features")
        if sample.node_target.shape[-1] != 3:
            raise ValueError(
                "pose augmentation supports position targets only, got "
                f"{sample.node_target.shape[-1]} values per node and frame"
            )
        try:
            mean = data_stats["node"]["pos_mean"].to(coords).reshape(1, 3)
            std = data_stats["node"]["pos_std"].to(coords).reshape(1, 3)
        except (KeyError, TypeError) as error:
            raise ValueError(
                "pose augmentation needs data_stats['node']['pos_mean'] and ['pos_std']"
            ) from error

        rotation = random_rotation(self.max_rotation_deg, device=coords.device).to(coords.dtype)
        shift = (2.0 * torch.rand(3, device=coords.device, dtype=coords.dtype) - 1.0) * self.max_shift

        # Into the random pose: x' = R x + t, in physical coordinates.
        posed = ((coords * std + mean) @ rotation.T + shift - mean) / std
        posed_sample = SimSample(
            node_features={**sample.node_features, "coords": posed},
            node_target=sample.node_target,
            global_features=sample.global_features,
        )
        pred = super().forward(posed_sample, data_stats).float()  # [N, T, 3], posed, normalised

        # Back to the original pose: x = R^T (x' - t).
        mean, std = mean.unsqueeze(1), std.unsqueeze(1)
        return (((pred * std + mean) - shift) @ rotation - mean) / std


class GeoTransolverPoseAugmentedOneShot(_RandomPoseTraining, GeoTransolverOneShot):
    """The recipe's GeoTransolver, one-shot, trained on randomly rotated and shifted hearts."""


class GeoTransolverSelfAttentionPoseAugmentedOneShot(
    _RandomPoseTraining, GeoTransolverSelfAttentionOneShot
):
    """GeoTransolver without cross-attention, trained on randomly rotated and shifted hearts.

    The parameters appended to each node's input are not touched by the pose.
    """

