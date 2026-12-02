"""Per-node MLP with GeoTransolver's ball-query features, for the PhysicsNeMo crash recipe.

Like ``pointwise_mlp.PointwiseMLPOneShot``, one network is applied to every node, with the
node's reference position, any static node features and the run's global parameters as
input. In addition, each node gets the local geometric features GeoTransolver computes:
for every radius, a ball query collects up to ``k`` neighbouring node positions, which a
small MLP turns into ``n_hidden_local`` features (PhysicsNeMo's
``GeometricFeatureProcessor``, the module GeoTransolver uses). The features are learned
together with the MLP.

A node therefore sees the shape of its neighbourhood within the largest radius but
nothing further away: there is no attention and no global context. Comparing this model
with the plain per-node MLP shows what local geometry adds; comparing it with
GeoTransolver shows what global information exchange adds on top.

The defaults are GeoTransolver's own (radii in normalised coordinates). Import this
module from the recipe directory, as ``scripts/run_recipe.sh`` arranges.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from physicsnemo.models.geotransolver.context_projector import GeometricFeatureProcessor
from physicsnemo.models.mlp import FullyConnected

# Helpers of the recipe's own one-shot models; importable because the recipe directory is
# the working directory at run time.
from rollout import (
    _cat_global,
    _oneshot_add_coords,
    _oneshot_init,
    _oneshot_inputs,
    _oneshot_output,
)


class PointwiseMLPLocalOneShot(FullyConnected):
    """Per-node MLP whose input includes multi-scale ball-query features of the geometry.

    Parameters are those of ``physicsnemo.models.mlp.FullyConnected`` plus:

    - ``num_time_steps``: input frame + target frames.
    - ``radii``: ball-query radii, in the normalised coordinates the model receives.
    - ``neighbors_in_radius``: maximum neighbours per radius (same length as ``radii``).
    - ``n_hidden_local``: number of features per radius.

    ``in_features`` counts the per-node inputs only (3 coordinates + width of static
    features + number of global features); the local features are added to it internally.
    """

    def __init__(
        self,
        *args,
        radii: Sequence[float] = (0.05, 0.25),
        neighbors_in_radius: Sequence[int] = (8, 32),
        n_hidden_local: int = 32,
        **kwargs,
    ):
        radii, neighbors_in_radius = list(radii), list(neighbors_in_radius)
        if len(radii) != len(neighbors_in_radius) or not radii:
            raise ValueError(
                f"radii {radii} and neighbors_in_radius {neighbors_in_radius} must be "
                "non-empty and of the same length"
            )
        self.rollout_steps = _oneshot_init(kwargs, "out_features")
        point_in_features = kwargs["in_features"]
        kwargs["in_features"] = point_in_features + n_hidden_local * len(radii)
        super().__init__(*args, **kwargs)
        self.point_in_features = point_in_features
        self.local_processors = torch.nn.ModuleList(
            GeometricFeatureProcessor(r, k, 3, n_hidden_local)
            for r, k in zip(radii, neighbors_in_radius)
        )

    def local_features(self, coords: torch.Tensor) -> torch.Tensor:
        """Ball-query features ``[N, n_hidden_local * len(radii)]`` of positions ``[N, 3]``."""
        points = coords.unsqueeze(0)
        # Same call as GeoTransolver: query and key points are both the node positions.
        return torch.cat([p(points, points) for p in self.local_processors], dim=-1)[0]

    def forward(self, sample, data_stats: dict) -> torch.Tensor:
        coords, features, n_nodes, n_steps, n_out = _oneshot_inputs(sample, self.rollout_steps)
        x = _cat_global(coords, features, sample)  # [N, point_in_features]
        if x.shape[-1] != self.point_in_features:
            raise ValueError(
                f"model.in_features={self.point_in_features} but each node has "
                f"{x.shape[-1]} inputs (3 coordinates + static features + global features)"
            )
        x = torch.cat([x, self.local_features(coords)], dim=-1)
        raw = super().forward(x)  # [N, out_features]
        return _oneshot_add_coords(_oneshot_output(raw, n_nodes, n_steps, n_out), coords)
