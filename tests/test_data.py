"""Checks on the challenge files themselves (skipped when data is absent)."""
import json

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def annotated(data_root):
    with open(data_root / "annotated_labels.json") as f:
        return json.load(f)


def test_annotation_layout(annotated):
    # A list aligned with image index: 800 labeled images list 27 organs, the rest none.
    assert len(annotated) == 2000
    assert all(len(a) == 27 for a in annotated[:800])
    assert all(len(a) == 0 for a in annotated[800:])
    assert {c for a in annotated for c in a} == set(range(1, 55))


def test_present_organs_are_listed(data_root, annotated):
    # Read a few columns only, to keep the test fast.
    idx = [0, 1, 2, 100, 500, 799]
    df = pd.read_csv(data_root / "train-labels.csv", usecols=[0, *(i + 1 for i in idx)], index_col=0)
    for i in idx:
        present = set(np.unique(df[f"{i}.png"].values)) - {0}
        assert present <= set(annotated[i])
