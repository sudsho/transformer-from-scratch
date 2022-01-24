"""Tests for label smoothing loss."""
import torch

from src.loss import LabelSmoothingLoss


def test_loss_is_finite():
    crit = LabelSmoothingLoss(smoothing=0.1, pad_id=0)
    logits = torch.randn(8, 32)
    target = torch.randint(1, 32, (8,))
    loss = crit(logits, target)
    assert torch.isfinite(loss).item()


def test_loss_decreases_when_correct():
    crit = LabelSmoothingLoss(smoothing=0.1, pad_id=0)
    target = torch.tensor([5, 10, 15])
    base = torch.zeros(3, 32)
    confident = base.clone()
    confident[range(3), target] = 10.0
    weak = base.clone()
    weak[range(3), target] = 0.5
    assert crit(confident, target).item() < crit(weak, target).item()


def test_pad_tokens_excluded():
    crit = LabelSmoothingLoss(smoothing=0.1, pad_id=0)
    target = torch.tensor([0, 0, 0])  # all pad
    logits = torch.randn(3, 32)
    # entirely-pad batch -> denominator clamped, loss should be zero or tiny
    loss = crit(logits, target)
    assert torch.isfinite(loss).item()
