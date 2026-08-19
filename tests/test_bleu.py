"""BLEU tests.

The pure-python fallback (`simple_corpus_bleu`) runs everywhere with no extra
deps. The sacrebleu checks are skipped automatically when sacrebleu is absent.
"""
import pytest

from src.bleu import simple_corpus_bleu


def test_simple_bleu_perfect_score():
    hyps = ["a b c d e", "f g h i j"]
    refs = ["a b c d e", "f g h i j"]
    assert simple_corpus_bleu(hyps, refs) > 99.0


def test_simple_bleu_in_range():
    hyps = ["the cat sat on the mat", "dogs are noisy"]
    refs = ["the cat sat on the mat", "dogs are loud"]
    score = simple_corpus_bleu(hyps, refs)
    assert 0.0 <= score <= 100.0


def test_simple_bleu_zero_on_no_overlap():
    hyps = ["x y z"]
    refs = ["a b c"]
    assert simple_corpus_bleu(hyps, refs) == 0.0


def test_sacrebleu_corpus_score():
    sacrebleu = pytest.importorskip("sacrebleu")
    refs = [["the cat sat on the mat", "dogs are loud"]]
    hyps = ["the cat sat on the mat", "dogs are noisy"]
    bleu = sacrebleu.corpus_bleu(hyps, refs)
    assert 0.0 <= bleu.score <= 100.0


def test_sacrebleu_perfect_score():
    sacrebleu = pytest.importorskip("sacrebleu")
    refs = [["a b c d e", "f g h i j"]]
    hyps = ["a b c d e", "f g h i j"]
    bleu = sacrebleu.corpus_bleu(hyps, refs)
    assert bleu.score > 99.0
