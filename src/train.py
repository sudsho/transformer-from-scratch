"""Training loop for the encoder-decoder Transformer.

- Adam with Noam warmup schedule
- label smoothing 0.1
- gradient clipping
- MLflow logging
- saves best checkpoint by val loss
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Dict

import mlflow
import torch
import torch.nn as nn
from tqdm import tqdm

from src.data import PAD_ID, load_multi30k, make_loader
from src.loss import LabelSmoothingLoss
from src.model import Transformer
from src.scheduler import NoamSchedule
from src.tokenizer import load_spm
from src.utils import count_params, ensure_dir, load_config, set_seed


def step_batch(model: nn.Module, src: torch.Tensor, tgt: torch.Tensor, criterion, device):
    src = src.to(device, non_blocking=True)
    tgt = tgt.to(device, non_blocking=True)
    # teacher forcing: feed tgt[:, :-1], predict tgt[:, 1:]
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]
    logits = model(src, tgt_in)
    B, T, V = logits.shape
    loss = criterion(logits.reshape(B * T, V), tgt_out.reshape(B * T))
    return loss


def num_tokens(tgt: torch.Tensor, pad_id: int = PAD_ID) -> int:
    return int((tgt != pad_id).sum().item())


def evaluate(model, loader, criterion, device) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for src, tgt in loader:
            loss = step_batch(model, src, tgt, criterion, device)
            total += loss.item()
            n += 1
    model.train()
    return total / max(n, 1)


def train(cfg: Dict) -> None:
    set_seed(cfg["train"]["seed"])
    device = cfg["train"]["device"] if torch.cuda.is_available() else "cpu"

    sp = load_spm(cfg["data"]["spm_model"])
    vocab = sp.get_piece_size()

    train_pairs = load_multi30k(cfg["data"]["data_dir"], "train", sp)
    val_pairs = load_multi30k(cfg["data"]["data_dir"], "val", sp)

    train_loader = make_loader(
        train_pairs, cfg["train"]["batch_size"], shuffle=True,
        num_workers=cfg["train"]["num_workers"],
    )
    val_loader = make_loader(
        val_pairs, cfg["train"]["batch_size"], shuffle=False,
        num_workers=cfg["train"]["num_workers"],
    )

    m = cfg["model"]
    model = Transformer(
        src_vocab=vocab,
        tgt_vocab=vocab,
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        d_ff=m["d_ff"],
        dropout=m["dropout"],
        max_len=m["max_len"],
        share_embeddings=m["share_embeddings"],
        pad_id=PAD_ID,
    ).to(device)

    criterion = LabelSmoothingLoss(smoothing=cfg["train"]["label_smoothing"], pad_id=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamSchedule(optimizer, d_model=m["d_model"], warmup=cfg["train"]["warmup"],
                             factor=cfg["train"]["lr"])

    ensure_dir(cfg["train"]["out_dir"])

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    with mlflow.start_run():
        mlflow.log_params({
            **{f"model.{k}": v for k, v in m.items()},
            **{f"train.{k}": v for k, v in cfg["train"].items()},
            "vocab_size": vocab,
            "n_params": count_params(model),
        })
        print(f"params: {count_params(model):,}")

        best_val = float("inf")
        for epoch in range(cfg["train"]["epochs"]):
            t0 = time.time()
            running = 0.0
            for step, (src, tgt) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}")):
                loss = step_batch(model, src, tgt, criterion, device)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
                scheduler.step()
                optimizer.step()
                running += loss.item()
                if step % cfg["train"]["log_every"] == 0:
                    mlflow.log_metric("train_loss", loss.item(),
                                      step=epoch * len(train_loader) + step)
                    mlflow.log_metric("lr", scheduler.get_last_lr(),
                                      step=epoch * len(train_loader) + step)

            val_loss = evaluate(model, val_loader, criterion, device)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("epoch_time_sec", time.time() - t0, step=epoch)
            print(f"epoch {epoch}: train {running/len(train_loader):.4f}  val {val_loss:.4f}")

            if val_loss < best_val:
                best_val = val_loss
                ckpt = {
                    "model": model.state_dict(),
                    "config": cfg,
                    "vocab_size": vocab,
                    "epoch": epoch,
                }
                path = os.path.join(cfg["train"]["out_dir"], "best.pt")
                torch.save(ckpt, path)
                mlflow.log_metric("best_val_loss", best_val, step=epoch)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    cfg = load_config(args.config)
    train(cfg)


if __name__ == "__main__":
    main()
