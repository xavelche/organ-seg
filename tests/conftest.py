import os
from pathlib import Path

import pytest

# Avoid albumentations' network version check on import.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

DATA_ROOT = Path(__file__).resolve().parents[1] / "src" / "organseg" / "data"


@pytest.fixture(scope="session")
def data_root() -> Path:
    if not (DATA_ROOT / "train-labels.csv").exists():
        pytest.skip("challenge data not available")
    return DATA_ROOT
