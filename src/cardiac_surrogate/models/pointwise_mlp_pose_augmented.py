"""The two per-node MLPs trained with random rigid poses, for the PhysicsNeMo crash recipe.

``PointwiseMLPPoseAugmentedOneShot`` is ``PointwiseMLPOneShot`` and
``PointwiseMLPLocalPoseAugmentedOneShot`` is ``PointwiseMLPLocalOneShot``, each with the
training-time pose augmentation of ``geotransolver_pose_augmented`` (see that module): in
training mode the heart is put in a random pose at every step and the prediction is moved
back; in evaluation mode each model is its base model, unchanged.

The plain MLP sees one node at a time, so it cannot tell which pose a heart is in. With
large rotations its task has no exact answer; it is here as a control, to show what a
model needs in order to use this augmentation. The MLP with ball-query features sees the
neighbourhood of each node, in the rotated pose.

Must be imported from the recipe directory, as ``scripts/run_recipe.sh`` arranges.
"""

from __future__ import annotations

from cardiac_surrogate.models.geotransolver_pose_augmented import _RandomPoseTraining
from cardiac_surrogate.models.pointwise_mlp import PointwiseMLPOneShot
from cardiac_surrogate.models.pointwise_mlp_local import PointwiseMLPLocalOneShot


class PointwiseMLPPoseAugmentedOneShot(_RandomPoseTraining, PointwiseMLPOneShot):
    """Per-node MLP trained on randomly rotated and shifted hearts."""


class PointwiseMLPLocalPoseAugmentedOneShot(_RandomPoseTraining, PointwiseMLPLocalOneShot):
    """Per-node MLP with ball-query features, trained on randomly rotated and shifted hearts."""
