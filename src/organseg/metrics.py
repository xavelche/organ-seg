"""Evaluation metrics for partially annotated multi-organ segmentation.

Official challenge metric (organizers' notebook, `dice_pandas`):
- Dice per (image, organ) for organs 1..54, NaN when the organ is absent from
  both the prediction and the ground truth.
- Average over images for each organ (nanmean), then over organs (nanmean).
  Every organ weighs 1/54, so rare organs matter as much as frequent ones.

On our partially annotated validation set, organs not listed in
`annotated_labels.json` for an image are also set to NaN, so that unannotated
organs do not count as false positives.
"""

# Basic imports
import warnings
from contextlib import contextmanager
from typing import Iterable, List, Optional, Sequence

# External imports
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ORGANS = 54


@contextmanager
def _quiet_nan_warnings():
    """Silence 'Mean of empty slice' warnings: all-NaN organs are expected."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        yield


def per_class_dice(pred: np.ndarray, target: np.ndarray,
                   annotated: Optional[Iterable[int]] = None,
                   num_classes: int = NUM_ORGANS) -> np.ndarray:
    """Dice per organ for one image.

    Args:
        pred, target: (H, W) integer label maps.
        annotated: organs to score; the others are NaN. None scores all organs
            (fully annotated ground truth, as on the test set).

    Returns:
        (num_classes,) array, entry c-1 is the Dice of organ c (NaN if skipped).
    """
    pred = np.asarray(pred).ravel()
    target = np.asarray(target).ravel()
    classes = np.arange(1, num_classes + 1)
    p = pred[None, :] == classes[:, None]
    t = target[None, :] == classes[:, None]
    inter = (p & t).sum(1)
    denom = p.sum(1) + t.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dice = np.where(denom > 0, 2 * inter / denom, np.nan)
    if annotated is not None:
        keep = np.zeros(num_classes, dtype=bool)
        ids = [int(c) for c in annotated if 1 <= int(c) <= num_classes]
        keep[np.array(ids, dtype=int) - 1] = True
        dice[~keep] = np.nan
    return dice


def challenge_score(dices: np.ndarray) -> float:
    """Official aggregation: mean over images per organ, then mean over organs."""
    with _quiet_nan_warnings():
        return float(np.nanmean(np.nanmean(dices, axis=0)))


def per_image_score(dices: np.ndarray) -> float:
    """Alternative aggregation: mean over organs per image, then over images."""
    with _quiet_nan_warnings():
        return float(np.nanmean(np.nanmean(dices, axis=1)))


def logits_to_labels(logits: torch.Tensor, confidence_threshold: float = 0.0) -> torch.Tensor:
    """Argmax prediction, pixels below the confidence threshold set to background."""
    probs = F.softmax(logits.float(), dim=1)
    max_probs, preds = probs.max(dim=1)
    if confidence_threshold > 0:
        preds = preds.masked_fill(max_probs < confidence_threshold, 0)
    return preds


class DiceAccumulator:
    """Collects per-image, per-organ Dice over a whole dataset.

    Use this for validation: scores are aggregated over all images at the end,
    not averaged batch by batch.
    """

    def __init__(self, num_classes: int = NUM_ORGANS, confidence_threshold: float = 0.0) -> None:
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self.rows: List[np.ndarray] = []

    def update(self, logits: torch.Tensor, targets: torch.Tensor,
               annotated: Optional[Sequence[Iterable[int]]] = None) -> None:
        preds = logits_to_labels(logits, self.confidence_threshold).cpu().numpy()
        self.update_labels(preds, targets, annotated)

    def update_labels(self, preds, targets, annotated: Optional[Sequence[Iterable[int]]] = None) -> None:
        preds = preds.cpu().numpy() if isinstance(preds, torch.Tensor) else np.asarray(preds)
        targets = targets.cpu().numpy() if isinstance(targets, torch.Tensor) else np.asarray(targets)
        for b in range(len(preds)):
            ann = None if annotated is None else annotated[b]
            self.rows.append(per_class_dice(preds[b], targets[b], ann, self.num_classes))

    @property
    def dices(self) -> np.ndarray:
        return np.stack(self.rows) if self.rows else np.empty((0, self.num_classes))

    def compute(self) -> dict:
        d = self.dices
        return {"dice": challenge_score(d), "dice_per_image": per_image_score(d)}

    def per_class(self) -> np.ndarray:
        with _quiet_nan_warnings():
            return np.nanmean(self.dices, axis=0)


class DiceMultiOrgan(nn.Module):
    """Batch-level Dice, averaged per image then over the batch.

    Only a cheap progress indicator during training. Use `DiceAccumulator` for
    validation numbers that match the challenge metric.
    """

    def __init__(self, all_classes: bool = False, confidence_threshold: float = 0.0,
                 num_classes: int = NUM_ORGANS) -> None:
        super().__init__()
        self.all_classes = all_classes
        self.confidence_threshold = confidence_threshold
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                present_classes: List[List[int]]) -> torch.Tensor:
        acc = DiceAccumulator(self.num_classes, self.confidence_threshold)
        acc.update(logits, targets, None if self.all_classes else present_classes)
        return torch.tensor(per_image_score(acc.dices))


# Factory
def dice_all_organs(confidence_threshold: float = 0.0, num_classes: int = NUM_ORGANS):
    return DiceMultiOrgan(True, confidence_threshold, num_classes)


def dice_annotated_only(confidence_threshold: float = 0.0, num_classes: int = NUM_ORGANS):
    return DiceMultiOrgan(False, confidence_threshold, num_classes)


# One-liners
def dice_all_organs_fn(logits, targets, present_classes, confidence_threshold=0.0, num_classes=NUM_ORGANS):
    return dice_all_organs(confidence_threshold, num_classes)(logits, targets, present_classes)


def dice_annotated_only_fn(logits, targets, present_classes, confidence_threshold=0.0, num_classes=NUM_ORGANS):
    return dice_annotated_only(confidence_threshold, num_classes)(logits, targets, present_classes)
