import numpy as np
import pandas as pd

from organseg.utils import save_csv


def test_save_csv_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    preds = {str(i): rng.integers(0, 55, size=(256, 256)).astype(np.uint8) for i in (10, 2, 0)}
    path = tmp_path / "sub.csv"
    save_csv(preds, str(path))

    # Read back exactly as the challenge does.
    df = pd.read_csv(path, index_col=0, header=0)
    assert list(df.columns) == ["0.png", "2.png", "10.png"]  # numeric order
    labels = df.T.values.reshape((-1, 256, 256))
    for k, name in enumerate(["0", "2", "10"]):
        np.testing.assert_array_equal(labels[k], preds[name])
