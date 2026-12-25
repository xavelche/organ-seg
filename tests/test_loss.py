import torch

from organseg.loss import SegCombinedLoss


def test_loss_finite_and_differentiable():
    torch.manual_seed(0)
    logits = torch.randn(2, 55, 16, 16, requires_grad=True)
    target = torch.zeros(2, 16, 16, dtype=torch.long)
    target[0, :8] = 3
    target[1, 4:12, 4:12] = 7
    loss = SegCombinedLoss()(logits, target, [[3, 5], [7]])
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


import torch.nn.functional as F
import pytest

from organseg.loss import IGNORE_INDEX, MarginalLoss

C = 55


def _image(organ=3):
    t = torch.zeros(1, 8, 8, dtype=torch.long)
    t[0, :4] = organ
    return t


def _logits_for(labels: torch.Tensor, strength=8.0):
    return F.one_hot(labels, C).permute(0, 3, 1, 2).float() * strength


def test_unannotated_organ_on_zero_pixel_is_not_penalized():
    t = _image()
    pred_bg = _logits_for(t)                 # background where t == 0
    pred_other = pred_bg.clone()
    pred_other[0, 0, 4:] = 0
    pred_other[0, 9, 4:] = 8.0               # organ 9 (unannotated) where t == 0
    loss = MarginalLoss(dice_weight=0)
    assert loss(pred_other, t, [[3]]) == pytest.approx(loss(pred_bg, t, [[3]]).item())


def test_annotated_absent_organ_is_penalized():
    t = _image()
    pred = _logits_for(t)
    pred_fp = pred.clone()
    pred_fp[0, 0, 4:] = 0
    pred_fp[0, 9, 4:] = 8.0
    loss = MarginalLoss(dice_weight=0)
    assert loss(pred_fp, t, [[3, 9]]) > loss(pred, t, [[3, 9]]) + 1.0


def test_fully_annotated_equals_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(2, C, 8, 8)
    t = torch.randint(0, C, (2, 8, 8))
    full = [list(range(1, C))] * 2
    ours = MarginalLoss(dice_weight=0)(logits, t, full)
    assert ours == pytest.approx(F.cross_entropy(logits, t).item(), rel=1e-5)


def test_ignore_index_pixels_do_not_count():
    torch.manual_seed(0)
    logits = torch.randn(1, C, 8, 8)
    t = _image()
    t_ign = t.clone()
    t_ign[0, 6:] = IGNORE_INDEX
    logits_changed = logits.clone()
    logits_changed[0, :, 6:] = torch.randn(C, 2, 8) * 10
    loss = MarginalLoss()
    assert loss(logits, t_ign, [[3]]) == pytest.approx(loss(logits_changed, t_ign, [[3]]).item(), rel=1e-5)


def test_exclusion_penalizes_organ_on_other_organ():
    t = _image(3)
    good = _logits_for(t)
    bad = good.clone()
    bad[0, 9, :4] = 9.0  # organ 9 predicted on organ 3 pixels
    loss = MarginalLoss(ce_weight=0, dice_weight=0, exclusion_weight=1.0)
    assert loss(bad, t, [[3]]) > loss(good, t, [[3]]) + 0.5


def test_no_annotation_gives_zero_with_grad():
    logits = torch.randn(2, C, 8, 8, requires_grad=True)
    loss = MarginalLoss()(logits, torch.zeros(2, 8, 8, dtype=torch.long), [[], []])
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None


def test_marginal_gradients_finite():
    torch.manual_seed(0)
    logits = torch.randn(2, C, 16, 16, requires_grad=True)
    t = torch.zeros(2, 16, 16, dtype=torch.long)
    t[0, :8] = 3
    loss = MarginalLoss(exclusion_weight=0.5)(logits, t, [[3, 5], [7]])
    loss.backward()
    assert torch.isfinite(logits.grad).all()
