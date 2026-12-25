import numpy as np
import torch

from organseg.loss import IGNORE_INDEX
from organseg.predict import predict_proba, probs_to_labels, remove_small_components


class Const(torch.nn.Module):
    def __init__(self, organ):
        super().__init__()
        self.organ = organ

    def forward(self, x):
        out = torch.zeros(x.shape[0], 55, *x.shape[-2:])
        out[:, self.organ] = 5.0
        return out


def test_ensemble_averages_probabilities():
    imgs = np.zeros((3, 8, 8), np.uint8)
    p = predict_proba([Const(2), Const(7)], imgs, "cpu", weights=[3, 1], batch_size=2)
    assert p.shape == (3, 55, 8, 8)
    assert (probs_to_labels(p) == 2).all()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-2)


def test_threshold_sets_background():
    p = np.zeros((1, 55, 2, 2), np.float32)
    p[0, 4] = 0.6
    p[0, 0] = 0.4
    assert (probs_to_labels(p, 0.7) == 0).all()
    assert (probs_to_labels(p, 0.5) == 4).all()


def test_remove_small_components():
    lab = np.zeros((1, 10, 10), np.uint8)
    lab[0, :5, :5] = 3   # 25 px kept
    lab[0, 9, 9] = 3     # 1 px removed
    lab[0, 7, 0] = 8     # 1 px removed
    out = remove_small_components(lab, min_size=5)
    assert out[0, 0, 0] == 3 and out[0, 9, 9] == 0 and out[0, 7, 0] == 0
    assert IGNORE_INDEX == 255
