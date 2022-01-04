"""Data loading for Multi30k de->en.

Uses HuggingFace `datasets` to pull Multi30k. Tokenization happens via the SentencePiece
model trained in `tokenizer.py`. Pads sequences inside the collate fn so we can use
variable lengths efficiently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset


PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


@dataclass
class Pair:
    src: List[int]
    tgt: List[int]


class TranslationDataset(Dataset):
    def __init__(self, pairs: List[Pair], max_len: int = 256):
        self.pairs = pairs
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Pair:
        p = self.pairs[idx]
        src = p.src[: self.max_len]
        tgt = [BOS_ID] + p.tgt[: self.max_len - 2] + [EOS_ID]
        return Pair(src=src, tgt=tgt)


def _pad(seqs: List[List[int]], pad_id: int = PAD_ID) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate(batch: List[Pair]) -> Tuple[torch.Tensor, torch.Tensor]:
    src = _pad([b.src for b in batch])
    tgt = _pad([b.tgt for b in batch])
    return src, tgt


def load_multi30k(data_dir: str, split: str, sp) -> List[Pair]:
    """Load a split. Reads .de and .en files; falls back to HF datasets if missing."""
    import os

    de_path = os.path.join(data_dir, f"{split}.de")
    en_path = os.path.join(data_dir, f"{split}.en")
    if os.path.isfile(de_path) and os.path.isfile(en_path):
        with open(de_path, "r", encoding="utf-8") as f:
            de = [line.strip() for line in f if line.strip()]
        with open(en_path, "r", encoding="utf-8") as f:
            en = [line.strip() for line in f if line.strip()]
    else:
        # fall back to HF datasets
        from datasets import load_dataset

        ds = load_dataset("multi30k", split=split if split != "val" else "validation")
        de = [ex["de"] for ex in ds]
        en = [ex["en"] for ex in ds]

    pairs = []
    for s, t in zip(de, en):
        src_ids = sp.encode(s, out_type=int)
        tgt_ids = sp.encode(t, out_type=int)
        pairs.append(Pair(src=src_ids, tgt=tgt_ids))
    return pairs


def make_loader(pairs: List[Pair], batch_size: int, shuffle: bool, num_workers: int = 0) -> DataLoader:
    ds = TranslationDataset(pairs)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, collate_fn=collate)
