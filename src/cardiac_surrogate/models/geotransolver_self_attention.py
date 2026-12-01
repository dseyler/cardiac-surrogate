"""GeoTransolver without cross-attention, for the PhysicsNeMo crash recipe.

An ablation of the recipe's ``GeoTransolverOneShot``. Each GALE layer normally mixes
self-attention between slices with cross-attention to a context built from the geometry
and the global parameters. Here the context is withheld, so every layer uses
self-attention only.

In the standard model the global parameters reach the network only through that context.
With it gone they are appended to each node's input instead, as in the recipe's
``TransolverOneShot``. The ablation therefore changes two linked things: no
cross-attention, and parameters per node instead of as context. The multi-scale local
features, slices, depth and width are unchanged.

The cross-attention weights, mixing gates and context tokenizers still exist in the
module but receive no gradient (about 105 thousand of 7.09 million weights), so the
parameter count printed at start-up slightly overstates the trained model.

Must be imported from the recipe directory, as ``scripts/run_recipe.sh`` arranges.
"""

from __future__ import annotations

import torch
from physicsnemo.models.geotransolver import GeoTransolver

# Helpers of the recipe's own one-shot models; importable because the recipe directory is
# the working directory at run time.
from rollout import (
    _cat_global,
    _oneshot_add_coords,
    _oneshot_init,
    _oneshot_inputs,
    _oneshot_output,
)


class GeoTransolverSelfAttentionOneShot(GeoTransolver):
    """GeoTransolver with self-attention only, trained in one shot.

    Parameters are those of ``physicsnemo.models.geotransolver.GeoTransolver`` plus
    ``num_time_steps``. ``functional_dim`` must equal 3 + width of static features +
    number of global features, and ``global_dim`` must be ``None``.
    """

    def __init__(self, *args, **kwargs):
        self.rollout_steps = _oneshot_init(kwargs, "out_dim")
        if kwargs.get("global_dim") is not None:
            raise ValueError(
                "global_dim must be null: this model has no global context. The global "
                "features are appended to each node's input (count them in functional_dim)."
            )
        super().__init__(*args, **kwargs)

        # GALE layers fall back to self-attention when they are given no context. Keep the
        # local features, which the context builder also computes, and drop the context.
        build_context = self.context_builder.build_context

        def build_context_without_cross_attention(*a, **k):
            _context, local_features, geometry_latent = build_context(*a, **k)
            return None, local_features, geometry_latent

        self.context_builder.build_context = build_context_without_cross_attention

    def forward(self, sample, data_stats: dict) -> torch.Tensor:
        coords, features, n_nodes, n_steps, n_out = _oneshot_inputs(sample, self.rollout_steps)
        fx = _cat_global(coords, features, sample)  # [N, functional_dim]
        raw = (
            super()
            .forward(
                local_embedding=fx.unsqueeze(0),
                geometry=coords.unsqueeze(0),
                local_positions=coords.unsqueeze(0),
                global_embedding=None,
            )
            .squeeze(0)
        )
        return _oneshot_add_coords(_oneshot_output(raw, n_nodes, n_steps, n_out), coords)
