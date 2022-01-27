"""Tokenizer trainer wiring tests.

We don't actually train a sentencepiece model here (slow + needs real data),
but make sure the wrapper script's argparse runs and load_spm refuses bad paths.
"""
import os
import subprocess
import sys

import pytest

from src.tokenizer import load_spm


def test_load_spm_missing_file_raises(tmp_path):
    with pytest.raises(Exception):
        load_spm(str(tmp_path / "does_not_exist.model"))


def test_cli_help_runs():
    # smoke check
    out = subprocess.run(
        [sys.executable, "-m", "src.tokenizer", "--help"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        capture_output=True, text=True, timeout=30,
    )
    assert out.returncode == 0
    assert "vocab-size" in out.stdout.lower() or "vocab-size" in out.stderr.lower()
