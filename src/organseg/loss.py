"""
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

IGNORE_INDEX = 255


class MarginalLoss(nn.Module):
    """Marginal CE + Dice (+ optional exclusion) for partially annotated images.

    Shi et al., "Marginal loss and exclusion loss for partially supervised
    multi-organ segmentation", MedIA 2021.

    A pixel labeled 0 is background *or* an unannotated organ, so its target is
    the merged class {background} U {unannotated organs}: probabilities of those
    classes are summed before the log. Annotated organs absent from the mask are
    therefore penalized everywhere, unannotated organs never are.

    The exclusion term pushes down the probability of each organ on pixels
    labeled as another organ (organs do not overlap).

    `annotated[b]` lists the annotated organ ids of image b. Pixels equal to
    `ignore_index` (e.g. low-confidence pseudo-labels) are skipped.
    """

    def __init__(self, ce_weight: float = 1.0, dice_weight: float = 1.0,
                 exclusion_weight: float = 0.0, smooth: float = 1.0,
                 ignore_index: int = IGNORE_INDEX) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.exclusion_weight = exclusion_weight
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                annotated: List[List[int]]) -> torch.Tensor:
        B, C = logits.shape[:2]
        logp = F.log_softmax(logits.float(), dim=1)
        targets = targets.long()
        valid = targets != self.ignore_index
        t = targets.masked_fill(~valid, 0)

        ann = torch.zeros(B, C, dtype=torch.bool, device=logits.device)
        for b, ids in enumerate(annotated):
            ids = [int(i) for i in ids if 0 < int(i) < C]
            if ids:
                ann[b, ids] = True
        has_info = ann.any(1)  # images without annotation carry no signal
        if not has_info.any():
            return logits.sum() * 0.0

        # Marginal cross-entropy
        logp_zero = logp.masked_fill(ann[:, :, None, None], float("-inf")).logsumexp(1)
        logp_t = logp.gather(1, t.unsqueeze(1)).squeeze(1)
        nll = -torch.where(t == 0, logp_zero, logp_t)
        w = (valid & has_info[:, None, None]).float()
        ce = (nll * w).sum() / w.sum().clamp(min=1)

        probs = logp.exp() * valid.unsqueeze(1)
        onehot = F.one_hot(t, C).permute(0, 3, 1, 2).float() * valid.unsqueeze(1)

        # Dice on annotated organs present in the mask (absent ones: CE handles them)
        inter = (probs * onehot).sum((2, 3))
        denom = probs.sum((2, 3)) + onehot.sum((2, 3))
        dice = 1 - (2 * inter + self.smooth) / (denom + self.smooth)
        sel = ann & (onehot.sum((2, 3)) > 0)
        dice_loss = dice[sel].mean() if sel.any() else ce.new_zeros(())

        loss = self.ce_weight * ce + self.dice_weight * dice_loss

        if self.exclusion_weight > 0:
            # e_c = pixels labeled as another organ
            organ = ((t > 0) & valid).float().unsqueeze(1)
            excl = organ - onehot
            excl[:, 0] = 0
            e_inter = (probs * excl).sum((2, 3))
            e_denom = probs.sum((2, 3)) + excl.sum((2, 3))
            # Sum over organs (probabilities sum to 1 per pixel, so it stays bounded)
            e_img = (2 * e_inter / (e_denom + self.smooth))[:, 1:].sum(1)
            has_organ = organ.sum((1, 2, 3)) > 0
            if has_organ.any():
                loss = loss + self.exclusion_weight * e_img[has_organ].mean()
        return loss


def build_loss(config: dict) -> nn.Module:
    """Loss from a training config (`loss_name`: 'combined' or 'marginal')."""
    name = config.get("loss_name", "combined")
    if name == "marginal":
        return MarginalLoss(ce_weight=config["ce_weight"], dice_weight=config["dice_weight"],
                            exclusion_weight=config.get("exclusion_weight", 0.0))
    if name == "combined":
        return SegCombinedLoss(ce_weight=config["ce_weight"], dice_weight=config["dice_weight"],
                               focal_weight=config["focal_weight"], focal_gamma=config["focal_gamma"],
                               tversky_alpha=config["tversky_alpha"], tversky_beta=config["tversky_beta"])
    raise ValueError(f"Unknown loss_name '{name}'. Use 'combined' or 'marginal'.")
