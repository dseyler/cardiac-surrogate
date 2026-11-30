import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from cardiac_surrogate.data.extract import extract_dataset
from synthetic import make_full_dataset


@pytest.fixture(scope="session")
def full_dataset(tmp_path_factory):
    return make_full_dataset(tmp_path_factory.mktemp("full"))


@pytest.fixture(scope="session")
def compact_dataset(full_dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("compact") / "dataset"
    extract_dataset(full_dataset, out, frames=[0, 4, 8])
    return out
