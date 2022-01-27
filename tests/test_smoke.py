"""End-to-end smoke test on a tiny toy dataset.

Trains a 1-layer Transformer for a handful of steps on a memorized pair list and
checks the loss decreases. Catches glaring breakage (mask wrong direction,
wrong reshape, dtype mismatch, etc.) without needing real Multi30k data.
"""
import torch

from src.data import BOS_ID, EOS_ID, PAD_ID, Pair, collate
from src.loss import LabelSmoothingLoss
from src.model import Transformer


def test_model_loss_decreases_on_overfit():
    torch.manual_seed(0)
    vocab = 32
    pairs = [Pair(src=[5, 6, 7, 8], tgt=[BOS_ID, 10, 11, 12, EOS_ID]),
             Pair(src=[5, 7, 9, 11], tgt=[BOS_ID, 13, 14, 15, EOS_ID])]
    src, tgt = collate(pairs)

    model = Transformer(src_vocab=vocab, tgt_vocab=vocab, d_model=16, n_heads=4,
                       n_layers=1, d_ff=32, dropout=0.0, max_len=16, pad_id=PAD_ID)
    crit = LabelSmoothingLoss(smoothing=0.1, pad_id=PAD_ID)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses = []
    for _ in range(80):
        logits = model(src, tgt[:, :-1])
        B, T, V = logits.shape
        loss = crit(logits.reshape(B * T, V), tgt[:, 1:].reshape(B * T))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.85
