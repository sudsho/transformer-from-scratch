"""Tests for the data pipeline (collate + dataset)."""
import torch

from src.data import BOS_ID, EOS_ID, PAD_ID, Pair, TranslationDataset, collate


def test_translation_dataset_adds_bos_eos():
    pairs = [Pair(src=[10, 11, 12], tgt=[20, 21])]
    ds = TranslationDataset(pairs, max_len=10)
    out = ds[0]
    assert out.tgt[0] == BOS_ID
    assert out.tgt[-1] == EOS_ID


def test_collate_pads_to_max_len():
    batch = [Pair(src=[1, 2], tgt=[BOS_ID, 4, EOS_ID]),
             Pair(src=[1, 2, 3, 4], tgt=[BOS_ID, 5, 6, 7, EOS_ID])]
    src, tgt = collate(batch)
    assert src.shape == (2, 4)
    assert tgt.shape == (2, 5)
    assert src[0, -1].item() == PAD_ID
    assert tgt[0, -1].item() == PAD_ID
    assert (src.dtype == torch.long) and (tgt.dtype == torch.long)


def test_max_len_truncation():
    pairs = [Pair(src=list(range(50)), tgt=list(range(50)))]
    ds = TranslationDataset(pairs, max_len=10)
    out = ds[0]
    assert len(out.src) <= 10
    assert len(out.tgt) <= 10
