"""Noam learning rate schedule (Vaswani et al. eq. 3 in section 5.3)."""
from __future__ import annotations


class NoamSchedule:
    """lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)."""

    def __init__(self, optimizer, d_model: int, warmup: int, factor: float = 1.0):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup = warmup
        self.factor = factor
        self._step = 0
        self._rate = 0.0

    def step(self) -> None:
        self._step += 1
        rate = self.rate(self._step)
        for g in self.optimizer.param_groups:
            g["lr"] = rate
        self._rate = rate

    def rate(self, step: int) -> float:
        # avoid divide-by-zero on first step
        step = max(step, 1)
        return self.factor * (
            self.d_model ** -0.5 * min(step ** -0.5, step * self.warmup ** -1.5)
        )

    def get_last_lr(self) -> float:
        return self._rate
