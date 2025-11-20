""""
Unified loss for partially annotated multi-organ segmentation.

Supports combinations of:
- Dice (or Tversky)
- Cross-Entropy
- Focal
"""
# Basic imports 
from typing import List

# External imports 
import torch
import torch.nn as nn
import torch.nn.functional as F


class SegCombinedLoss(nn.Module):
    """Flexible loss combining Dice/Tversky, Cross-Entropy, and Focal for partial annotations."""

    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 2.0,
        focal_weight: float = 1.0,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.5,
        tversky_beta: float = 0.5,
        smooth: float = 1.0,
        ignore_background: bool = True,
        eps: float = 1e-7,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.focal_gamma = focal_gamma
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.smooth = smooth
        self.ignore_background = ignore_background
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, present_classes: List[List[int]]) -> torch.Tensor:
        B, C, H, W = logits.shape
        device = logits.device
        probs = torch.softmax(logits, dim=1)
        losses = []

        for b in range(B):
            classes = present_classes[b]
            if not classes:
                continue

            mask = torch.zeros_like(targets[b], dtype=torch.bool)
            for cls in classes:
                mask |= (targets[b] == cls)
            if mask.sum() == 0:
                continue

            # Cross-Entropy
            ce_loss = torch.tensor(0.0, device=device)
            if self.ce_weight > 0:
                logits_flat = logits[b][:, mask].permute(1, 0)
                targets_flat = targets[b][mask]
                ce_loss = F.cross_entropy(logits_flat, targets_flat, label_smoothing=0.1)

            # Focal
            focal_loss = torch.tensor(0.0, device=device)
            if self.focal_weight > 0:
                logits_flat = logits[b][:, mask].permute(1, 0)
                targets_flat = targets[b][mask]
                pt = torch.clamp(torch.softmax(logits_flat, dim=1)[torch.arange(len(targets_flat)), targets_flat], self.eps, 1.0)
                focal_loss = ((1 - pt) ** self.focal_gamma * F.cross_entropy(logits_flat, targets_flat, reduction='none')).mean()

            # Dice / Tversky
            dice_loss = torch.tensor(0.0, device=device)
            if self.dice_weight > 0:
                dice_per_cls = []
                for cls in classes:
                    if self.ignore_background and cls == 0:
                        continue
                    mask_true = (targets[b] == cls).float()
                    if mask_true.sum() < self.eps:
                        continue
                    mask_pred = probs[b, cls]
                    inter = (mask_pred * mask_true).sum()
                    fp = (mask_pred * (1 - mask_true)).sum()
                    fn = ((1 - mask_pred) * mask_true).sum()
                    dice_per_cls.append(1 - (inter + self.smooth) / (inter + self.tversky_alpha * fn + self.tversky_beta * fp + self.smooth))
                if dice_per_cls:
                    dice_loss = torch.stack(dice_per_cls).mean()

            total = self.ce_weight * ce_loss + self.focal_weight * focal_loss + self.dice_weight * dice_loss
            losses.append(total)

        if not losses:
            raise ValueError("No annotated classes in batch. Check your data or increase batch size.")

        return torch.stack(losses).mean()