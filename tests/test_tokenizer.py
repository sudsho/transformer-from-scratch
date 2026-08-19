"""Tokenizer trainer wiring tests.

We don't actually train a sentencepiece model here (slow + needs real data),
but make sure the wrapper script's argparse runs and load_spm refuses bad paths.
"""
import os
import subprocess
import sys

import pytest

from src.tokenizer import BOS_ID, EOS_ID, CharTokenizer, load_spm


def test_load_spm_missing_file_raises(tmp_path):
    with pytest.raises(Exception):
        load_spm(str(tmp_path / "does_not_exist.model"))


def test_char_tokenizer_roundtrip():
    tok = CharTokenizer.from_texts(["ein mann", "a man"])
    ids = tok.encode("a man")
    assert tok.decode(ids) == "a man"
    # specials are stripped on decode
    assert tok.decode([BOS_ID] + ids + [EOS_ID]) == "a man"
    # ids never collide with reserved specials
    assert min(ids) >= 4
    assert tok.get_piece_size() > 4


def test_cli_help_runs():
    # smoke check
    out = subprocess.run(
        [sys.executable, "-m", "src.tokenizer", "--help"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        capture_output=True, text=True, timeout=30,
    )
    assert out.returncode == 0
    assert "vocab-size" in out.stdout.lower() or "vocab-size" in out.stderr.lower()
