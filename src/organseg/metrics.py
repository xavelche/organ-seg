"""Evaluation metrics for partially annotated multi-organ segmentation."""

# Basic imports 
from typing import List

# External imports 
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceMultiOrgan(nn.Module):
    """Multi-organ Dice with per-image averaging."""

    def __init__(self, all_classes: bool = False, confidence_threshold: float = 0.0,
                 num_classes: int = 54, eps: float = 1e-6) -> None:
        super().__init__()
        self.all_classes = all_classes
        self.confidence_threshold = confidence_threshold
        self.num_classes = num_classes
        self.eps = eps

    def _dice_binary(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Dice for binary masks. Returns NaN if both empty."""
        inter = (pred * target).sum()
        denom = pred.sum() + target.sum()
        if denom < self.eps:
            return torch.tensor(float('nan'), device=pred.device)
        return 2 * inter / (denom + self.eps)

    def _dice_image(self, pred_labels: torch.Tensor, target: torch.Tensor,
                    present_classes: List[int]) -> torch.Tensor:
        """Dice per organ in a single image."""
        classes = range(1, self.num_classes + 1) if self.all_classes else present_classes
        scores = [self._dice_binary((pred_labels == c).float(), (target == c).float())
                  for c in classes if c != 0]
        if not scores:
            return torch.tensor([float('nan')], device=pred_labels.device)
        return torch.stack(scores)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                present_classes: List[List[int]]) -> torch.Tensor:
        """Mean Dice across batch."""
        probs = F.softmax(logits, dim=1)
        max_probs, preds = probs.max(dim=1)
        if self.confidence_threshold > 0:
            preds = preds.clone()
            preds[max_probs < self.confidence_threshold] = 0

        scores = [torch.nanmean(self._dice_image(preds[b], targets[b], present_classes[b]))
                  for b in range(logits.size(0))]
        return torch.stack(scores).nanmean()


# Factory
def dice_all_organs(confidence_threshold: float = 0.0, num_classes: int = 54):
    return DiceMultiOrgan(True, confidence_threshold, num_classes)


def dice_annotated_only(confidence_threshold: float = 0.0, num_classes: int = 54):
    return DiceMultiOrgan(False, confidence_threshold, num_classes)


# One-liners
def dice_all_organs_fn(logits, targets, present_classes, confidence_threshold=0.0, num_classes=54):
    return dice_all_organs(confidence_threshold, num_classes)(logits, targets, present_classes)


def dice_annotated_only_fn(logits, targets, present_classes, confidence_threshold=0.0, num_classes=54):
    return dice_annotated_only(confidence_threshold, num_classes)(logits, targets, present_classes)