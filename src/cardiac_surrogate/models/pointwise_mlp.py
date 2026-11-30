"""Per-node MLP baseline for the PhysicsNeMo crash recipe.

The same small network is applied to every node independently. Its input is the node's
reference position, any static node features, and the run's global parameters; its output
is that node's displacement at each target frame. Nodes exchange no information, which is
the point of the baseline: it shows what the attention in GeoTransolver adds.

The class follows the contract of the recipe's one-shot models (see ``rollout.py`` in the
recipe), so the recipe's ``train.py`` and ``inference.py`` run it unchanged. It must be
imported from the recipe directory, as ``scripts/run_recipe.sh`` arranges.
"""

from __future__ import annotations

import torch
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


class PointwiseMLPOneShot(FullyConnected):
    """Fully connected network applied node by node, trained in one shot.

    Parameters are those of ``physicsnemo.models.mlp.FullyConnected`` plus
    ``num_time_steps`` (input frame + target frames). ``in_features`` must equal
    3 + width of static features + number of global features, and ``out_features`` must
    equal ``(num_time_steps - 1) * 3`` for position-only targets.
    """

    def __init__(self, *args, **kwargs):
        self.rollout_steps = _oneshot_init(kwargs, "out_features")
        super().__init__(*args, **kwargs)

    def forward(self, sample, data_stats: dict) -> torch.Tensor:
        coords, features, n_nodes, n_steps, n_out = _oneshot_inputs(sample, self.rollout_steps)
        x = _cat_global(coords, features, sample)  # [N, in_features]
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"model.in_features={self.in_features} but each node has {x.shape[-1]} inputs "
                "(3 coordinates + static features + global features)"
            )
        raw = super().forward(x)  # [N, out_features]
        return _oneshot_add_coords(_oneshot_output(raw, n_nodes, n_steps, n_out), coords)
