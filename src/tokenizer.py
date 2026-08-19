"""SentencePiece tokenizer wrapper.

Train a joint BPE model on Multi30k train split. Joint vocab keeps embedding
sharing simple between encoder/decoder.

`sentencepiece` is imported lazily so the rest of the package (model, offline
smoke, most tests) works even when it is not installed. For a fully offline
path that needs no downloads or native deps, use `CharTokenizer` below.
"""
from __future__ import annotations

import argparse
import os
from typing import List


SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

# Shared special-token ids (must match src.data).
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


class CharTokenizer:
    """Deterministic character-level tokenizer, no native deps or downloads.

    Offline fallback for SentencePiece. Reserves ids 0-3 for the pad/bos/eos/unk
    specials so it is drop-in compatible with the data pipeline and model.
    Exposes the same `encode(text, out_type=int)` / `decode(ids)` /
    `get_piece_size()` surface used across the codebase.
    """

    def __init__(self, chars: str = ""):
        base = sorted(set(chars))
        self._itos = list(SPECIALS) + base
        self._stoi = {c: i for i, c in enumerate(self._itos)}

    @classmethod
    def from_texts(cls, texts: List[str]) -> "CharTokenizer":
        return cls("".join(texts))

    def encode(self, text: str, out_type=int) -> List[int]:
        ids = [self._stoi.get(c, UNK_ID) for c in text]
        return ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i in (PAD_ID, BOS_ID, EOS_ID):
                continue
            out.append(self._itos[i] if 0 <= i < len(self._itos) else "")
        return "".join(out)

    def get_piece_size(self) -> int:
        return len(self._itos)


def train_spm(data_files: List[str], out_prefix: str, vocab_size: int = 8000) -> None:
    """Train SentencePiece on the concatenation of `data_files`."""
    import sentencepiece as spm

    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    inp = ",".join(data_files)
    spm.SentencePieceTrainer.train(
        input=inp,
        model_prefix=out_prefix,
        vocab_size=vocab_size,
        model_type="bpe",
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        pad_piece="<pad>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        unk_piece="<unk>",
        character_coverage=1.0,
    )


def load_spm(model_path: str):
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor()
    sp.load(model_path)
    return sp


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/multi30k", help="dir with train.de / train.en")
    p.add_argument("--out", default="artifacts/spm", help="output prefix")
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--train", action="store_true")
    args = p.parse_args()

    if args.train:
        files = [os.path.join(args.data, "train.de"), os.path.join(args.data, "train.en")]
        train_spm(files, args.out, vocab_size=args.vocab_size)
        print(f"trained spm at {args.out}.model")
    else:
        sp = load_spm(args.out + ".model")
        print(f"loaded spm vocab size = {sp.get_piece_size()}")


if __name__ == "__main__":
    main()
