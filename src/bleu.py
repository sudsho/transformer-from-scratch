"""Compute BLEU on a split using sacrebleu."""
from __future__ import annotations

import argparse
import os
from typing import List

import sacrebleu
import torch
from tqdm import tqdm

from src.tokenizer import load_spm
from src.translate import load_model, translate


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def evaluate_bleu(model_path: str, spm_path: str, data_dir: str, split: str = "test",
                  beam: int = 4, device: str = "cpu", limit: int = -1) -> float:
    model, _ = load_model(model_path, device)
    sp = load_spm(spm_path)
    src_path = os.path.join(data_dir, f"{split}.de")
    ref_path = os.path.join(data_dir, f"{split}.en")
    src_lines = read_lines(src_path)
    ref_lines = read_lines(ref_path)
    if limit > 0:
        src_lines = src_lines[:limit]
        ref_lines = ref_lines[:limit]
    hyps = []
    for s in tqdm(src_lines, desc=f"decode {split}"):
        hyps.append(translate(model, sp, s, beam=beam, device=device))
    bleu = sacrebleu.corpus_bleu(hyps, [ref_lines])
    print(bleu)
    return bleu.score


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/best.pt")
    p.add_argument("--spm", default="artifacts/spm.model")
    p.add_argument("--data", default="data/multi30k")
    p.add_argument("--split", default="test")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=-1)
    args = p.parse_args()
    score = evaluate_bleu(args.model, args.spm, args.data, args.split, args.beam,
                          args.device, args.limit)
    print(f"BLEU = {score:.2f}")


if __name__ == "__main__":
    main()
