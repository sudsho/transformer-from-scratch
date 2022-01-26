"""Tests for the small utils module."""
import os
import tempfile

import torch
import torch.nn as nn

from src.utils import count_params, ensure_dir, load_config, set_seed


def test_load_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: 1\nb: [1,2,3]\n")
    cfg = load_config(str(p))
    assert cfg["a"] == 1
    assert cfg["b"] == [1, 2, 3]


def test_set_seed_is_deterministic():
    set_seed(0)
    a = torch.randn(3)
    set_seed(0)
    b = torch.randn(3)
    assert torch.allclose(a, b)


def test_count_params_matches_manual():
    m = nn.Linear(4, 5)  # 4*5 + 5 = 25
    assert count_params(m) == 25


def test_ensure_dir_creates_path():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x", "y", "z")
        ensure_dir(p)
        assert os.path.isdir(p)
