"""Noam scheduler sanity checks."""
import torch

from src.scheduler import NoamSchedule


def _opt():
    p = [torch.zeros(1, requires_grad=True)]
    return torch.optim.Adam(p, lr=0.0)


def test_noam_warmup_then_decay():
    sch = NoamSchedule(_opt(), d_model=128, warmup=400, factor=1.0)
    rates = []
    for _ in range(2000):
        sch.step()
        rates.append(sch.get_last_lr())
    # rises to a peak then decreases
    peak = max(range(len(rates)), key=lambda i: rates[i])
    assert 350 <= peak <= 450
    assert rates[-1] < rates[peak]
    assert rates[0] < rates[peak]


def test_noam_zero_step_safe():
    sch = NoamSchedule(_opt(), d_model=64, warmup=10)
    # rate(0) shouldn't raise
    r = sch.rate(0)
    assert r >= 0.0
