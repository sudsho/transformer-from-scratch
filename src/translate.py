"""Inference: greedy and beam search decoding."""
from __future__ import annotations

import argparse
from typing import List

import torch

from src.data import BOS_ID, EOS_ID, PAD_ID
from src.model import Transformer, make_pad_mask, make_tgt_mask
from src.tokenizer import load_spm
from src.utils import load_config


def load_model(path: str, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["config"]
    m = cfg["model"]
    model = Transformer(
        src_vocab=ckpt["vocab_size"],
        tgt_vocab=ckpt["vocab_size"],
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        d_ff=m["d_ff"],
        dropout=0.0,
        max_len=m["max_len"],
        share_embeddings=m["share_embeddings"],
        pad_id=PAD_ID,
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


def _pe_capacity(model) -> int:
    """Max sequence length the model's positional encoding supports."""
    return int(model.pe.pe.size(1))


@torch.no_grad()
def greedy_decode(model, src_ids: List[int], max_len: int = 128, device: str = "cpu") -> List[int]:
    max_len = min(max_len, _pe_capacity(model))
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = make_pad_mask(src, PAD_ID)
    memory = model.encode(src, src_mask)

    ys = torch.tensor([[BOS_ID]], dtype=torch.long, device=device)
    for _ in range(max_len - 1):
        tgt_mask = make_tgt_mask(ys, PAD_ID)
        out = model.decode(ys, memory, tgt_mask, src_mask)
        logits = model.generator(out[:, -1])
        nxt = int(logits.argmax(dim=-1).item())
        ys = torch.cat([ys, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
        if nxt == EOS_ID:
            break
    return ys.squeeze(0).tolist()


@torch.no_grad()
def beam_search(
    model,
    src_ids: List[int],
    beam_size: int = 4,
    max_len: int = 128,
    length_penalty: float = 0.6,
    device: str = "cpu",
) -> List[int]:
    max_len = min(max_len, _pe_capacity(model))
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = make_pad_mask(src, PAD_ID)
    memory = model.encode(src, src_mask)
    # tile memory for beam
    memory_b = memory.expand(beam_size, -1, -1).contiguous()
    src_mask_b = src_mask.expand(beam_size, -1, -1, -1).contiguous()

    # (k, T)
    ys = torch.full((beam_size, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.zeros(beam_size, device=device)
    finished = []

    for t in range(max_len - 1):
        tgt_mask = make_tgt_mask(ys, PAD_ID)
        cur_k = ys.size(0)
        out = model.decode(ys, memory_b[:cur_k], tgt_mask, src_mask_b[:cur_k])
        logits = model.generator(out[:, -1])
        log_probs = torch.log_softmax(logits, dim=-1)  # (k, V)
        V = log_probs.size(-1)
        if t == 0:
            # only one effective hypothesis at start
            top_lp, top_id = log_probs[0].topk(min(beam_size, V))
            scores = top_lp
            ys = torch.cat([ys[:1].repeat(top_id.size(0), 1), top_id.unsqueeze(1)], dim=1)
        else:
            cand = scores.unsqueeze(1) + log_probs   # (k, V)
            flat = cand.reshape(-1)
            top_k = min(beam_size, flat.size(0))
            top_lp, top_idx = flat.topk(top_k)
            beam_id = torch.div(top_idx, V, rounding_mode="floor")
            tok_id = top_idx % V
            ys = torch.cat([ys[beam_id], tok_id.unsqueeze(1)], dim=1)
            scores = top_lp

        # extract finished beams
        keep_mask = ys[:, -1] != EOS_ID
        for i in range(ys.size(0)):
            if ys[i, -1].item() == EOS_ID:
                lp = ((5 + ys.size(1)) ** length_penalty) / ((5 + 1) ** length_penalty)
                finished.append((scores[i].item() / lp, ys[i].tolist()))
        if keep_mask.sum().item() == 0:
            break
        ys = ys[keep_mask]
        scores = scores[keep_mask]

    if not finished:
        finished.append((scores[0].item(), ys[0].tolist()))
    finished.sort(key=lambda x: x[0], reverse=True)
    return finished[0][1]


def detokenize(sp, ids: List[int]) -> str:
    # strip specials before decoding
    out = [i for i in ids if i not in (BOS_ID, EOS_ID, PAD_ID)]
    return sp.decode(out)


def translate(model, sp, text: str, beam: int = 1, device: str = "cpu",
              max_len: int = 128) -> str:
    """Top-level translation helper.

    `beam <= 1` => greedy. otherwise beam search with the given size.
    """
    src_ids = sp.encode(text, out_type=int)
    if not src_ids:
        return ""
    if beam <= 1:
        ids = greedy_decode(model, src_ids, max_len=max_len, device=device)
    else:
        ids = beam_search(model, src_ids, beam_size=beam, max_len=max_len, device=device)
    return detokenize(sp, ids)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/best.pt")
    p.add_argument("--spm", default="artifacts/spm.model")
    p.add_argument("--src", required=True)
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    model, _ = load_model(args.model, args.device)
    sp = load_spm(args.spm)
    print(translate(model, sp, args.src, beam=args.beam, device=args.device))


if __name__ == "__main__":
    main()
