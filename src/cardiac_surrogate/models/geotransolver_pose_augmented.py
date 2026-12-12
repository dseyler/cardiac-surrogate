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

_EPS = 1e-8  # the recipe's datapipe divides features by (std + EPS)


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

    - ``rotate_vector_features``: set it when the static node features are direction
      vectors (for example the surface normal): they are then turned with the heart, and
      not shifted. The features must be 3-component vectors, one after another. Without
      it a sample with static features is refused, because a feature that is not a
      direction (a scalar field, a position) needs different handling.

    No extra target fields are supported: positions only.
    """

    def __init__(self, *args, max_rotation_deg: float = 15.0, max_shift: float = 5.0,
                 rotate_vector_features: bool = False, **kwargs):
        if max_rotation_deg < 0 or max_shift < 0:
            raise ValueError(
                f"max_rotation_deg ({max_rotation_deg}) and max_shift ({max_shift}) "
                "must not be negative"
            )
        super().__init__(*args, **kwargs)
        self.max_rotation_deg = float(max_rotation_deg)
        self.max_shift = float(max_shift)
        self.rotate_vector_features = bool(rotate_vector_features)

    def forward(self, sample, data_stats: dict) -> torch.Tensor:
        if not self.training or (self.max_rotation_deg == 0 and self.max_shift == 0):
            return super().forward(sample, data_stats)

        coords = sample.node_features["coords"]
        features = sample.node_features.get("features")
        has_features = features is not None and features.shape[-1] > 0
        if has_features and not self.rotate_vector_features:
            raise ValueError(
                "pose augmentation got static node features; set rotate_vector_features "
                "if they are direction vectors that turn with the heart"
            )
        if has_features and features.shape[-1] % 3 != 0:
            raise ValueError(
                "rotate_vector_features needs 3-component vector features, got "
                f"{features.shape[-1]} values per node"
            )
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
        node_features = {**sample.node_features, "coords": posed}
        if has_features:
            # The recipe standardises every feature column; a direction is turned in
            # physical units, like the coordinates.
            try:
                f_mean = data_stats["feature"]["feature_mean"].to(features).reshape(1, -1)
                f_std = data_stats["feature"]["feature_std"].to(features).reshape(1, -1) + _EPS
            except (KeyError, TypeError) as error:
                raise ValueError(
                    "rotate_vector_features needs data_stats['feature']['feature_mean'] "
                    "and ['feature_std']"
                ) from error
            vectors = (features * f_std + f_mean).reshape(features.shape[0], -1, 3)
            node_features["features"] = (
                (vectors @ rotation.T).reshape(features.shape[0], -1) - f_mean
            ) / f_std
        posed_sample = SimSample(
            node_features=node_features,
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

