"""Label-smoothed KL loss as in Vaswani et al. (epsilon = 0.1)."""
from __future__ import annotations

import torch
import torch.nn as nn


class LabelSmoothingLoss(nn.Module):
    """KL divergence vs. smoothed one-hot targets, ignoring pad tokens."""

    def __init__(self, smoothing: float = 0.1, pad_id: int = 0):
        super().__init__()
        assert 0.0 <= smoothing < 1.0
        self.smoothing = smoothing
        self.pad_id = pad_id
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: (B*T, V); target: (B*T,)
        V = logits.size(-1)
        log_probs = torch.log_softmax(logits, dim=-1)

        # build smoothed distribution. (V - 2) accounts for pad and the gold token.
        with torch.no_grad():
            true = torch.full_like(log_probs, self.smoothing / max(V - 2, 1))
            true.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
            true[:, self.pad_id] = 0.0
            mask = (target == self.pad_id)
            if mask.any():
                true[mask] = 0.0

        # mean over non-pad tokens
        n_tokens = (target != self.pad_id).sum().clamp(min=1).float()
        loss = -(true * log_probs).sum() / n_tokens
        return loss
