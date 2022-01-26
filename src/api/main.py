"""FastAPI server: POST /translate."""
from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.tokenizer import load_spm
from src.translate import load_model, translate as translate_fn


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    beam: int = Field(4, ge=1, le=12)


class TranslateResponse(BaseModel):
    src: str
    tgt: str
    beam: int
    model: str


_state = {"model": None, "sp": None, "cfg": None, "model_path": None}


def _load() -> None:
    model_path = os.environ.get("MODEL_PATH", "artifacts/best.pt")
    spm_path = os.environ.get("SPM_PATH", "artifacts/spm.model")
    if not os.path.isfile(model_path) or not os.path.isfile(spm_path):
        # leave state empty; /healthz will report unready
        return
    device = os.environ.get("DEVICE", "cpu")
    model, cfg = load_model(model_path, device)
    sp = load_spm(spm_path)
    _state["model"] = model
    _state["sp"] = sp
    _state["cfg"] = cfg
    _state["device"] = device
    _state["model_path"] = model_path


app = FastAPI(title="transformer-from-scratch", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    _load()


@app.get("/healthz")
def healthz():
    ready = _state["model"] is not None
    return {"status": "ok" if ready else "not_ready", "ready": ready}


@app.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    out = translate_fn(_state["model"], _state["sp"], req.text, beam=req.beam,
                      device=_state.get("device", "cpu"))
    return TranslateResponse(src=req.text, tgt=out, beam=req.beam,
                             model=os.path.basename(_state["model_path"] or ""))
