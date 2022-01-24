"""Forward-pass and masking sanity tests for the full Transformer."""
import pytest
import torch

from src.model import (
    DecoderLayer,
    EncoderLayer,
    PositionalEncoding,
    Transformer,
    make_causal_mask,
    make_pad_mask,
    make_tgt_mask,
)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_positional_encoding_shape():
    pe = PositionalEncoding(d_model=16, max_len=20)
    x = torch.zeros(3, 12, 16)
    out = pe(x)
    assert out.shape == x.shape


def test_encoder_layer_forward():
    enc = EncoderLayer(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    x = torch.randn(2, 9, 16)
    out = enc(x)
    assert out.shape == x.shape


def test_decoder_layer_forward():
    dec = DecoderLayer(d_model=16, n_heads=4, d_ff=32, dropout=0.0)
    x = torch.randn(2, 5, 16)
    mem = torch.randn(2, 9, 16)
    out = dec(x, mem)
    assert out.shape == x.shape


def test_make_pad_mask():
    seq = torch.tensor([[1, 2, 0, 0], [3, 4, 5, 0]])
    m = make_pad_mask(seq, pad_id=0)
    assert m.shape == (2, 1, 1, 4)
    assert m[0, 0, 0].tolist() == [True, True, False, False]


def test_make_causal_mask_lower_triangular():
    m = make_causal_mask(4, device="cpu")
    assert m.shape == (1, 1, 4, 4)
    expected = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool
    )
    assert m.squeeze().equal(expected)


def test_tgt_mask_combines_pad_and_causal():
    tgt = torch.tensor([[1, 2, 0]])
    m = make_tgt_mask(tgt, pad_id=0)
    assert m.shape == (1, 1, 3, 3)
    # third position is padded -> column should be all False everywhere
    assert m[0, 0, :, 2].any().item() is False


def test_full_transformer_forward():
    model = Transformer(src_vocab=20, tgt_vocab=20, d_model=16, n_heads=4,
                        n_layers=2, d_ff=32, dropout=0.0, max_len=32, pad_id=0)
    src = torch.randint(1, 20, (2, 7))
    tgt = torch.randint(1, 20, (2, 5))
    out = model(src, tgt)
    assert out.shape == (2, 5, 20)


def test_weight_tying_when_shared():
    model = Transformer(src_vocab=20, tgt_vocab=20, d_model=16, n_heads=4,
                        n_layers=1, d_ff=32, share_embeddings=True, pad_id=0)
    assert model.generator.weight.data_ptr() == model.tgt_embed.weight.data_ptr()
