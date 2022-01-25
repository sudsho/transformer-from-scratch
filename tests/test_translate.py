"""Greedy + beam decode unit tests using a tiny untrained model."""
import pytest
import torch

from src.data import BOS_ID, EOS_ID, PAD_ID
from src.model import Transformer
from src.translate import beam_search, detokenize, greedy_decode


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _toy_model(vocab=20):
    return Transformer(src_vocab=vocab, tgt_vocab=vocab, d_model=16, n_heads=4,
                       n_layers=1, d_ff=32, dropout=0.0, max_len=32, pad_id=PAD_ID).eval()


def test_greedy_decode_runs_and_starts_with_bos():
    model = _toy_model()
    out = greedy_decode(model, src_ids=[5, 6, 7], max_len=10)
    assert out[0] == BOS_ID
    assert len(out) <= 10


def test_greedy_decode_stops_at_eos():
    model = _toy_model()
    out = greedy_decode(model, src_ids=[5, 6, 7], max_len=20)
    if EOS_ID in out:
        assert out[-1] == EOS_ID


def test_beam_returns_one_sequence():
    model = _toy_model()
    out = beam_search(model, src_ids=[5, 6, 7], beam_size=3, max_len=10)
    assert isinstance(out, list)
    assert out[0] == BOS_ID


class _FakeSP:
    def encode(self, s, out_type=int):
        return [ord(c) % 17 + 4 for c in s]
    def decode(self, ids):
        return "".join(chr((i - 4) % 17 + ord("a")) for i in ids)


def test_detokenize_strips_specials():
    sp = _FakeSP()
    text = detokenize(sp, [BOS_ID, 5, 6, EOS_ID, PAD_ID])
    # specials should be removed before decode
    assert "<bos>" not in text
    assert "<eos>" not in text
