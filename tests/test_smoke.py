"""End-to-end smoke test on a tiny toy dataset.

Trains a 1-layer Transformer for a handful of steps on a memorized pair list and
checks the loss decreases. Catches glaring breakage (mask wrong direction,
wrong reshape, dtype mismatch, etc.) without needing real Multi30k data.
"""
import torch

from src.data import BOS_ID, EOS_ID, PAD_ID, Pair, collate
from src.loss import LabelSmoothingLoss
from src.model import Transformer
from src.translate import greedy_decode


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


def test_greedy_decode_learns_copy_mapping():
    """Tiny end-to-end: encoder-decoder learns a synthetic copy+offset map and
    greedy decode reproduces it on a training example. No data/downloads/GPU."""
    torch.manual_seed(0)
    vocab, offset = 32, 12
    seqs = [[5, 7, 9, 11], [6, 8, 10, 4], [4, 9, 6, 11]]
    pairs = [Pair(src=s, tgt=[BOS_ID] + [t + offset for t in s] + [EOS_ID]) for s in seqs]
    src, tgt = collate(pairs)

    model = Transformer(src_vocab=vocab, tgt_vocab=vocab, d_model=32, n_heads=2,
                        n_layers=2, d_ff=64, dropout=0.0, max_len=16, pad_id=PAD_ID)
    crit = LabelSmoothingLoss(smoothing=0.1, pad_id=PAD_ID)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, betas=(0.9, 0.98), eps=1e-9)

    model.train()
    for _ in range(250):
        logits = model(src, tgt[:, :-1])
        B, T, V = logits.shape
        loss = crit(logits.reshape(B * T, V), tgt[:, 1:].reshape(B * T))
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    example = seqs[0]
    expected = [BOS_ID] + [t + offset for t in example] + [EOS_ID]
    pred = greedy_decode(model, example, max_len=len(expected) + 2, device="cpu")
    assert pred[: len(expected)] == expected
