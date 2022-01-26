"""FastAPI integration tests using TestClient."""
import os

import pytest
import torch
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.api.main import app
from src.data import PAD_ID
from src.model import Transformer


class _StubSP:
    def encode(self, s, out_type=int):
        return [ord(c) % 17 + 4 for c in s][:32]
    def decode(self, ids):
        return "stub:" + "".join(chr((i - 4) % 17 + ord("a")) for i in ids)


@pytest.fixture
def client(tmp_path, monkeypatch):
    # plug a tiny model + stub sp into the api state
    model = Transformer(src_vocab=64, tgt_vocab=64, d_model=16, n_heads=4,
                       n_layers=1, d_ff=32, dropout=0.0, max_len=32, pad_id=PAD_ID).eval()
    api_main._state["model"] = model
    api_main._state["sp"] = _StubSP()
    api_main._state["cfg"] = {}
    api_main._state["device"] = "cpu"
    api_main._state["model_path"] = "artifacts/test.pt"
    return TestClient(app)


def test_healthz_ready(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["ready"] is True


def test_translate_returns_string(client):
    r = client.post("/translate", json={"text": "hallo welt", "beam": 1})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["src"] == "hallo welt"
    assert isinstance(body["tgt"], str)
    assert body["beam"] == 1


def test_translate_validates_input(client):
    r = client.post("/translate", json={"text": "", "beam": 1})
    assert r.status_code == 422

    r = client.post("/translate", json={"text": "hi", "beam": 99})
    assert r.status_code == 422


def test_503_when_no_model():
    api_main._state["model"] = None
    c = TestClient(app)
    r = c.post("/translate", json={"text": "x", "beam": 1})
    assert r.status_code == 503
