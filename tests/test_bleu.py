"""Smoke test for the bleu wrapper (uses sacrebleu directly to verify pieces)."""
import sacrebleu


def test_sacrebleu_corpus_score():
    refs = [["the cat sat on the mat", "dogs are loud"]]
    hyps = ["the cat sat on the mat", "dogs are noisy"]
    bleu = sacrebleu.corpus_bleu(hyps, refs)
    assert 0.0 <= bleu.score <= 100.0


def test_sacrebleu_perfect_score():
    refs = [["a b c d e", "f g h i j"]]
    hyps = ["a b c d e", "f g h i j"]
    bleu = sacrebleu.corpus_bleu(hyps, refs)
    assert bleu.score > 99.0
