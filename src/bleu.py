"""Compute BLEU on a split.

Uses `sacrebleu` when available (the reference metric for the documented
Multi30k results). Falls back to a small pure-python corpus BLEU so the offline
smoke can score without the extra dependency. `sacrebleu` is imported lazily.
"""
from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from typing import List

from tqdm import tqdm

from src.tokenizer import load_spm
from src.translate import load_model, translate


def _ngram_counts(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def simple_corpus_bleu(hyps: List[str], refs: List[str], max_n: int = 4) -> float:
    """Pure-python corpus BLEU (0-100), no dependencies.

    Standard BLEU: clipped n-gram precision (n=1..4) with the brevity penalty.
    A dependency-free fallback for offline use; `sacrebleu` remains the metric
    of record for the published Multi30k numbers.
    """
    clipped = [0] * max_n
    total = [0] * max_n
    hyp_len = 0
    ref_len = 0
    for hyp, ref in zip(hyps, refs):
        h = hyp.split()
        r = ref.split()
        hyp_len += len(h)
        ref_len += len(r)
        for n in range(1, max_n + 1):
            h_counts = _ngram_counts(h, n)
            r_counts = _ngram_counts(r, n)
            overlap = h_counts & r_counts
            clipped[n - 1] += sum(overlap.values())
            total[n - 1] += max(len(h) - n + 1, 0)
    precisions = []
    for c, t in zip(clipped, total):
        precisions.append((c / t) if t > 0 else 0.0)
    if min(precisions) > 0:
        log_p = sum(math.log(p) for p in precisions) / max_n
        geo_mean = math.exp(log_p)
    else:
        geo_mean = 0.0
    if hyp_len == 0:
        bp = 0.0
    elif hyp_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / hyp_len)
    return 100.0 * bp * geo_mean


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
    try:
        import sacrebleu

        bleu = sacrebleu.corpus_bleu(hyps, [ref_lines])
        print(bleu)
        return bleu.score
    except ImportError:
        score = simple_corpus_bleu(hyps, ref_lines)
        print(f"(sacrebleu not installed; pure-python BLEU) BLEU = {score:.2f}")
        return score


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
