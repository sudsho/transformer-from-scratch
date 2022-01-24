"""Tests for MultiHeadAttention shapes + masking."""
import pytest
import torch

from src.model import MultiHeadAttention, scaled_dot_product_attention


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def test_mha_shape():
    mha = MultiHeadAttention(d_model=32, n_heads=4)
    x = torch.randn(2, 7, 32)
    out = mha(x, x, x)
    assert out.shape == (2, 7, 32)


def test_mha_records_attn():
    mha = MultiHeadAttention(d_model=16, n_heads=4)
    x = torch.randn(1, 5, 16)
    _ = mha(x, x, x)
    assert mha.last_attn is not None
    assert mha.last_attn.shape == (1, 4, 5, 5)


def test_scaled_dot_product_softmax_sums_to_one():
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 4)
    out, attn = scaled_dot_product_attention(q, k, v)
    assert out.shape == (1, 2, 3, 4)
    s = attn.sum(dim=-1)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-5)


def test_attention_with_mask():
    # mask out the last key from the first query in batch 0
    q = torch.randn(1, 1, 1, 4)
    k = torch.randn(1, 1, 3, 4)
    v = torch.randn(1, 1, 3, 4)
    mask = torch.tensor([[[[1, 1, 0]]]], dtype=torch.bool)
    _, attn = scaled_dot_product_attention(q, k, v, mask=mask)
    assert attn[..., -1].max().item() < 1e-6


def test_attention_long_sequence():
    # paranoia: don't blow up with longer sequences
    mha = MultiHeadAttention(d_model=64, n_heads=8)
    x = torch.randn(2, 128, 64)
    out = mha(x, x, x)
    assert out.shape == (2, 128, 64)


def test_dropout_off_in_eval():
    mha = MultiHeadAttention(d_model=16, n_heads=2, dropout=0.5)
    mha.eval()
    x = torch.randn(1, 4, 16)
    a = mha(x, x, x)
    b = mha(x, x, x)
    assert torch.allclose(a, b)
