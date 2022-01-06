"""SentencePiece tokenizer wrapper.

Train a joint BPE model on Multi30k train split. Joint vocab keeps embedding
sharing simple between encoder/decoder.
"""
from __future__ import annotations

import argparse
import os
from typing import List

import sentencepiece as spm


SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


def train_spm(data_files: List[str], out_prefix: str, vocab_size: int = 8000) -> None:
    """Train SentencePiece on the concatenation of `data_files`."""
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


def load_spm(model_path: str) -> spm.SentencePieceProcessor:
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
