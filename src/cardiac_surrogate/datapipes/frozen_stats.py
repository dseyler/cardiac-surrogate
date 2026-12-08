"""Point-cloud dataset that takes its normalisation statistics from an earlier run.

The crash recipe's dataset recomputes the coordinate mean and standard deviation from
whatever training runs it is given. A model that continues training from the weights
of another run (fine-tuning) must keep that run's statistics: its weights were fitted
to inputs and outputs scaled with them. This dataset reads them from
``frozen_stats_dir`` instead of computing them; everything else is the recipe's
``CrashPointCloudDataset``. The recipe then writes them into the new run's own stats
folder as usual, so inference needs nothing special.

Importing this module needs PyTorch and the crash recipe folder on ``sys.path`` (it is
when the recipe's ``train.py`` or ``inference.py`` runs).
"""

from __future__ import annotations

import os

from datapipe import FEATURE_STATS_FILE, NODE_STATS_FILE, CrashPointCloudDataset
from physicsnemo.datapipes.gnn.utils import load_json


class FrozenStatsPointCloudDataset(CrashPointCloudDataset):
    def __init__(self, *args, frozen_stats_dir: str, **kwargs):
        # Set first: the parent's constructor already asks for the statistics.
        self._frozen_stats_dir = str(frozen_stats_dir)
        super().__init__(*args, **kwargs)

    def _frozen(self, filename: str):
        path = os.path.join(self._frozen_stats_dir, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path} not found: frozen_stats_dir must be the stats folder of the run "
                "whose weights training starts from"
            )
        return load_json(path)

    def _compute_autoreg_node_stats(self):
        return self._frozen(NODE_STATS_FILE)

    def _compute_feature_stats(self):
        stats = self._frozen(FEATURE_STATS_FILE)
        width = self.node_features_data[0].shape[1]
        if stats["feature_mean"].numel() != width:
            raise ValueError(
                f"frozen statistics are for {stats['feature_mean'].numel()} node features, "
                f"this dataset has {width}"
            )
        return stats
