"""Needs PyTorch, PhysicsNeMo and the crash recipe; skipped elsewhere (e.g. on a laptop)."""

import json
import os
import sys
from pathlib import Path

import numpy as np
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

from datapipe import CrashPointCloudDataset

from cardiac_surrogate.datapipes.frozen_stats import FrozenStatsPointCloudDataset
from cardiac_surrogate.readers.surface_vtp import Reader

MEAN, STD = [1.0, -2.0, 3.0], [10.0, 11.0, 12.0]


def build(cls, data_root, stats_dir, split="train", **extra):
    return cls(reader=Reader(frames=[0, 8]), data_dir=str(data_root / "train"), split=split,
               num_samples=2, num_steps=2, stats_dir=str(stats_dir), **extra)


@pytest.fixture
def earlier_run(compact_dataset, tmp_path, monkeypatch):
    """Stats folder of an 'earlier run': the recipe's own files with other numbers in them."""
    monkeypatch.chdir(tmp_path)
    stats = tmp_path / "earlier" / "stats"
    build(CrashPointCloudDataset, compact_dataset, stats)
    node = json.loads((stats / "node_stats.json").read_text())
    assert not np.allclose(node["pos_std"], STD)
    node["pos_mean"], node["pos_std"] = MEAN, STD
    (stats / "node_stats.json").write_text(json.dumps(node))
    return stats


def test_statistics_come_from_the_earlier_run(compact_dataset, earlier_run, tmp_path):
    own = tmp_path / "new" / "stats"
    frozen = build(FrozenStatsPointCloudDataset, compact_dataset, own,
                   frozen_stats_dir=str(earlier_run))
    plain = build(CrashPointCloudDataset, compact_dataset, tmp_path / "plain" / "stats")
    np.testing.assert_allclose(frozen.node_stats["pos_mean"], MEAN)
    np.testing.assert_allclose(frozen.node_stats["pos_std"], STD)

    # The samples are scaled with them: undoing each dataset's scaling gives the same points.
    def raw(dataset):
        return dataset.mesh_pos_seq[0] * dataset.node_stats["pos_std"] + dataset.node_stats["pos_mean"]
    assert not torch.allclose(frozen.mesh_pos_seq[0], plain.mesh_pos_seq[0])
    torch.testing.assert_close(raw(frozen), raw(plain), atol=1e-4, rtol=1e-4)

    # Written to the new run's folder, where validation and inference read them.
    saved = json.loads((own / "node_stats.json").read_text())
    np.testing.assert_allclose(saved["pos_std"], STD)
    later = build(FrozenStatsPointCloudDataset, compact_dataset, own, split="validation",
                  frozen_stats_dir="not/needed/after/training")
    np.testing.assert_allclose(later.node_stats["pos_std"], STD)


def test_missing_statistics_are_reported(compact_dataset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="frozen_stats_dir"):
        build(FrozenStatsPointCloudDataset, compact_dataset, tmp_path / "stats",
              frozen_stats_dir=str(tmp_path / "nowhere"))
