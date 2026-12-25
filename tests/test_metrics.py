import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from organseg.metrics import (
    DiceAccumulator,
    challenge_score,
    logits_to_labels,
    per_class_dice,
    per_image_score,
)

NUM_CLASSES = 54


def official_dice_pandas(y_true_df: pd.DataFrame, y_pred_df: pd.DataFrame) -> float:
    """Reference: the organizers' notebook metric (pixels x images DataFrames)."""
    y_true, y_pred = y_true_df.T.values, y_pred_df.T.values
    rows = []
    for i in range(y_true.shape[0]):
        dices = []
        for c in range(1, NUM_CLASSES + 1):
            p, g = y_true[i] == c, y_pred[i] == c
            if p.sum() == 0 and g.sum() == 0:
                dices.append(np.nan)
            else:
                dices.append(2 * np.sum(p * g) / (p.sum() + g.sum()))
        rows.append(dices)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return float(np.nanmean(np.nanmean(np.stack(rows), axis=0)))


def to_df(masks: np.ndarray) -> pd.DataFrame:
    """Submission layout: one column per image, one row per pixel."""
    return pd.DataFrame(masks.reshape(masks.shape[0], -1)).T


def score(pred, gt, annotated=None):
    acc = DiceAccumulator()
    acc.update_labels(pred, gt, annotated)
    return acc.compute()["dice"]


def test_perfect_prediction():
    gt = np.zeros((2, 8, 8), int)
    gt[0, :4] = 3
    gt[1, 2:5, 2:5] = 7
    assert score(gt, gt) == 1.0


def test_dice_value():
    gt = np.zeros((8, 8), int)
    pred = np.zeros((8, 8), int)
    gt[:, :4] = 1   # 32 pixels
    pred[:, 2:6] = 1  # 32 pixels, 16 overlap
    d = per_class_dice(pred, gt)
    assert d[0] == pytest.approx(0.5)
    assert np.isnan(d[1:]).all()


def test_absent_in_both_is_skipped():
    gt = np.zeros((1, 4, 4), int)
    assert np.isnan(per_class_dice(gt[0], gt[0])).all()
    assert np.isnan(score(gt, gt))


def test_false_positive_and_missed_organ_score_zero():
    gt = np.zeros((4, 4), int)
    pred = np.zeros((4, 4), int)
    pred[0, 0] = 5  # FP on organ 5
    gt[3, 3] = 9    # organ 9 missed
    d = per_class_dice(pred, gt)
    assert d[4] == 0.0 and d[8] == 0.0


def test_unannotated_organs_are_ignored():
    gt = np.zeros((4, 4), int)
    pred = np.zeros((4, 4), int)
    gt[:2] = 1
    pred[:2] = 1
    pred[3] = 2  # organ 2 predicted but not annotated: must not be penalized
    d = per_class_dice(pred, gt, annotated=[1])
    assert d[0] == 1.0 and np.isnan(d[1])
    d = per_class_dice(pred, gt, annotated=[1, 2])  # annotated and absent: FP
    assert d[1] == 0.0


def test_class_then_organ_aggregation():
    # Organ 1 is in 3 images (Dice 1), organ 2 in 1 image (Dice 0).
    # Official: mean(1, 0) = 0.5. Per-image first would give (1+1+1+0.5)/4.
    gt = np.zeros((3, 4, 4), int)
    pred = gt.copy()
    gt[:, 0] = 1
    pred[:, 0] = 1
    gt[0, 3] = 2
    acc = DiceAccumulator()
    acc.update_labels(pred, gt)
    assert acc.compute()["dice"] == pytest.approx(0.5)
    assert acc.compute()["dice_per_image"] == pytest.approx((0.5 + 1 + 1) / 3)


@pytest.mark.parametrize("seed", range(5))
def test_matches_official_notebook(seed):
    rng = np.random.default_rng(seed)
    gt = rng.integers(0, 12, size=(6, 32, 32))
    pred = np.where(rng.random(gt.shape) < 0.7, gt, rng.integers(0, 12, size=gt.shape))
    pred[0] = 0  # empty prediction
    gt[1] = 0    # empty ground truth
    expected = official_dice_pandas(to_df(gt), to_df(pred))
    assert score(pred, gt) == pytest.approx(expected)


def test_accumulator_independent_of_batching():
    rng = np.random.default_rng(0)
    gt = rng.integers(0, 6, size=(7, 16, 16))
    pred = rng.integers(0, 6, size=(7, 16, 16))
    one = DiceAccumulator()
    one.update_labels(pred, gt)
    split = DiceAccumulator()
    for i in range(0, 7, 3):
        split.update_labels(pred[i:i + 3], gt[i:i + 3])
    assert one.compute() == split.compute()


def test_logits_threshold():
    logits = torch.zeros(1, 55, 2, 2)
    logits[0, 3, 0, 0] = 10.0  # confident organ 3
    logits[0, 4, 1, 1] = 0.5   # unconfident organ 4
    labels = logits_to_labels(logits, confidence_threshold=0.5)
    assert labels[0, 0, 0] == 3
    assert labels[0, 1, 1] == 0


def test_score_helpers_on_matrix():
    d = np.array([[1.0, np.nan], [0.0, 0.5]])
    assert challenge_score(d) == pytest.approx((0.5 + 0.5) / 2)
    assert per_image_score(d) == pytest.approx((1.0 + 0.25) / 2)
