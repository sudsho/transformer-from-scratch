"""Offline tiny-CPU smoke for the from-scratch Transformer.

Proves the encoder-decoder actually learns a seq2seq mapping without any
download, GPU, key, sentencepiece, or Multi30k data. It:

  1. generates a deterministic SYNTHETIC copy-with-offset translation task
     (tgt token = src token + OFFSET), which forces the decoder to read the
     encoder memory through cross-attention rather than copy positions;
  2. builds a tiny Transformer (small d_model, 2 layers, 2 heads) on CPU;
  3. trains a few steps and checks the loss drops sharply;
  4. greedy-decodes a HELD-OUT example and checks it learned the mapping;
  5. asserts multi-head-attention and positional-encoding output shapes.

Run:  python scripts/smoke.py   (or `make smoke`)
Exit code is 0 only when every check passes.
"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from src.data import BOS_ID, EOS_ID, PAD_ID, Pair, collate
from src.loss import LabelSmoothingLoss
from src.model import (
    MultiHeadAttention,
    PositionalEncoding,
    Transformer,
    make_pad_mask,
    make_tgt_mask,
)
from src.translate import greedy_decode

# ---- toy task definition ----
VOCAB = 40           # 0-3 reserved specials, real symbols in [4, 4+SYMBOLS)
SYMBOLS = 16
OFFSET = SYMBOLS     # tgt symbol = src symbol + OFFSET (a trivial "translation")
SEQ_LEN = 6
N_TRAIN = 256
D_MODEL = 32
N_HEADS = 2
N_LAYERS = 2
D_FF = 64
STEPS = 400
LR = 2e-3
SEED = 0


def make_pairs(n: int, rng: random.Random) -> list[Pair]:
    """Deterministic src/tgt pairs. src symbols in [4, 4+SYMBOLS);
    tgt = src + OFFSET, wrapped in BOS/EOS. No files, no downloads."""
    pairs = []
    for _ in range(n):
        src = [rng.randrange(4, 4 + SYMBOLS) for _ in range(SEQ_LEN)]
        tgt = [BOS_ID] + [s + OFFSET for s in src] + [EOS_ID]
        pairs.append(Pair(src=src, tgt=tgt))
    return pairs


def expected_target(src: list[int]) -> list[int]:
    return [BOS_ID] + [s + OFFSET for s in src] + [EOS_ID]


def main() -> int:
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    print("== transformer-from-scratch : offline tiny-CPU smoke ==")
    print(f"device=cpu  torch={torch.__version__}")
    print(
        f"task=copy+offset  vocab={VOCAB} seq_len={SEQ_LEN} "
        f"d_model={D_MODEL} heads={N_HEADS} layers={N_LAYERS}"
    )

    # ---- 1. synthetic data (held-out example kept out of training) ----
    train_pairs = make_pairs(N_TRAIN, rng)
    held_src = [7, 4, 19, 12, 5, 15]
    held_tgt = expected_target(held_src)
    src, tgt = collate(train_pairs)

    # ---- 2. tiny model ----
    model = Transformer(
        src_vocab=VOCAB, tgt_vocab=VOCAB, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, d_ff=D_FF, dropout=0.0, max_len=32, pad_id=PAD_ID,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    crit = LabelSmoothingLoss(smoothing=0.1, pad_id=PAD_ID)
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)

    print(f"params={n_params:,}")

    # ---- 3. train a few steps ----
    model.train()
    losses = []
    for step in range(STEPS):
        logits = model(src, tgt[:, :-1])
        B, T, V = logits.shape
        loss = crit(logits.reshape(B * T, V), tgt[:, 1:].reshape(B * T))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if step % 50 == 0 or step == STEPS - 1:
            print(f"  step {step:4d}  loss {loss.item():.4f}")

    first, last = losses[0], losses[-1]
    print(f"loss: {first:.4f} -> {last:.4f}  ({100*(1-last/first):.1f}% drop)")

    # ---- 4. greedy decode the held-out example ----
    model.eval()
    pred = greedy_decode(model, held_src, max_len=SEQ_LEN + 4, device="cpu")
    # compare only the meaningful prefix (BOS + symbols + EOS)
    pred_core = pred[: len(held_tgt)]
    n_match = sum(int(a == b) for a, b in zip(pred_core, held_tgt))
    acc = n_match / len(held_tgt)
    print(f"held-out src : {held_src}")
    print(f"expected tgt : {held_tgt}")
    print(f"decoded tgt  : {pred_core}")
    print(f"token match  : {n_match}/{len(held_tgt)} ({acc:.0%})")

    # ---- 5. shape assertions (MHA + positional encoding) ----
    mha = MultiHeadAttention(d_model=D_MODEL, n_heads=N_HEADS)
    x = torch.randn(2, SEQ_LEN, D_MODEL)
    mha_out = mha(x, x, x)
    assert mha_out.shape == (2, SEQ_LEN, D_MODEL), mha_out.shape
    assert mha.last_attn.shape == (2, N_HEADS, SEQ_LEN, SEQ_LEN), mha.last_attn.shape

    pe = PositionalEncoding(d_model=D_MODEL, max_len=64)
    pe_out = pe(torch.zeros(3, SEQ_LEN, D_MODEL))
    assert pe_out.shape == (3, SEQ_LEN, D_MODEL), pe_out.shape

    # masks broadcast to the expected 4D shape
    assert make_pad_mask(src, PAD_ID).shape == (src.size(0), 1, 1, src.size(1))
    assert make_tgt_mask(tgt, PAD_ID).shape == (tgt.size(0), 1, tgt.size(1), tgt.size(1))
    print(
        f"shapes OK: mha_out={tuple(mha_out.shape)} "
        f"attn={tuple(mha.last_attn.shape)} pe={tuple(pe_out.shape)}"
    )

    # ---- verdict ----
    ok_loss = last < first * 0.25
    ok_learned = acc >= 0.85
    print("-" * 48)
    print(f"[{'PASS' if ok_loss else 'FAIL'}] loss dropped > 75%")
    print(f"[{'PASS' if ok_learned else 'FAIL'}] learned toy mapping (>= 85% tokens)")
    print("[PASS] MHA + positional-encoding + mask shapes")
    if ok_loss and ok_learned:
        print("SMOKE OK")
        return 0
    print("SMOKE FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
