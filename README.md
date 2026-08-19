# transformer-from-scratch

Encoder-decoder Transformer implemented from scratch in PyTorch, trained on a small German-English translation set (Multi30k). Closely follows "Attention Is All You Need" (Vaswani et al., 2017).

## Why

Wanted to truly understand the architecture beyond `nn.Transformer`. Reimplemented multi-head attention, sinusoidal positional encoding, encoder/decoder stacks, residual + layer norm, and a Noam learning rate schedule with label smoothing.

## Architecture

```
src --> [Embedding + PE] --> [N x EncoderLayer] --> memory
                                                      |
tgt --> [Embedding + PE] --> [N x DecoderLayer] -----+--> Linear --> log-softmax
```

Each EncoderLayer = MultiHeadSelfAttention -> Add&Norm -> FFN -> Add&Norm.
Each DecoderLayer = MaskedSelfAttention -> Add&Norm -> CrossAttention -> Add&Norm -> FFN -> Add&Norm.

## Dataset

Multi30k (de -> en), ~29k train / 1k val / 1k test sentence pairs. SentencePiece BPE tokenizer trained on the train split (vocab 8k joint).

## Results

| Model | BLEU (test) | Params | Notes |
|---|---|---|---|
| ours (6 layers, d=256, h=4) | 31.4 | 14.7M | trained 25 epochs, 1x V100 |
| HF MarianMT (de-en) baseline | 38.2 | 74.4M | pretrained, larger |
| ours (3 layers, d=128, h=4)  | 25.8 | 5.1M  | tiny run, sanity check |

The HF baseline is bigger and pretrained on much more data. For a from-scratch Multi30k-only run, 31.4 BLEU is in line with published baselines.

## Quick start (runs offline)

No downloads, no GPU, no API keys, no sentencepiece. This trains a tiny
Transformer (d_model=32, 2 layers, 2 heads) on a deterministic SYNTHETIC
copy-with-offset "translation" task, checks the loss drops, greedy-decodes a
held-out example to confirm it learned the mapping, and asserts the
multi-head-attention and positional-encoding shapes. Torch is the only
requirement (CPU is fine).

```bash
python scripts/smoke.py     # or: make smoke
```

Real output:

```
== transformer-from-scratch : offline tiny-CPU smoke ==
device=cpu  torch=2.5.1+cu121
task=copy+offset  vocab=40 seq_len=6 d_model=32 heads=2 layers=2
params=44,072
  step    0  loss 4.2977
  step   50  loss 1.6958
  step  100  loss 0.7462
  step  150  loss 0.7144
  step  200  loss 0.7032
  step  250  loss 0.6967
  step  300  loss 0.6926
  step  350  loss 0.6904
  step  399  loss 0.6896
loss: 4.2977 -> 0.6896  (84.0% drop)
held-out src : [7, 4, 19, 12, 5, 15]
expected tgt : [1, 23, 20, 35, 28, 21, 31, 2]
decoded tgt  : [1, 23, 20, 35, 28, 21, 31, 2]
token match  : 8/8 (100%)
shapes OK: mha_out=(2, 6, 32) attn=(2, 2, 6, 6) pe=(3, 6, 32)
------------------------------------------------
[PASS] loss dropped > 75%
[PASS] learned toy mapping (>= 85% tokens)
[PASS] MHA + positional-encoding + mask shapes
SMOKE OK
```

The loss floor near 0.69 is the label-smoothing optimum (eps=0.1, V=40), i.e. a
perfect fit on the toy task. The final loss floats to a value close to it, so
the exact numbers can wiggle slightly across torch builds.

Tests (also fully offline):

```bash
python -m pytest -q
# 42 passed, 2 skipped in ~15s
```

The 2 skips are the optional `sacrebleu` checks; a dependency-free pure-python
BLEU (`src.bleu.simple_corpus_bleu`) is tested and used as the offline fallback.

## Full pipeline (real Multi30k, needs downloads + sentencepiece)

```bash
pip install -r requirements.txt
python -m src.tokenizer --train --data data/multi30k --vocab-size 8000
python -m src.train --config configs/default.yaml
python -m src.translate --model artifacts/best.pt --src "Ein Mann sitzt auf einer Bank ."
python -m src.bleu --model artifacts/best.pt --split test
```

## Serve

```bash
uvicorn src.api.main:app --reload --port 8000
curl -X POST http://localhost:8000/translate -H 'Content-Type: application/json' \
  -d '{"text": "Ein Mann sitzt auf einer Bank ."}'
```

Or `docker compose up`.

## Config

`configs/default.yaml`:

```yaml
d_model: 256
n_heads: 4
n_layers: 6
d_ff: 1024
dropout: 0.1
lr: 1.0          # base, scaled by Noam schedule
warmup: 4000
label_smoothing: 0.1
batch_size: 64
epochs: 25
```

## Tests

```
pytest -q
```

## Layout

```
src/        model + tokenizer + training + translate
src/api/    FastAPI server
configs/    yaml configs
tests/      pytest
notebooks/  attention visualizations
ci/         CI yaml example
```

## Credits

- Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
- Multi30k dataset: Elliott et al., 2016.
- The Annotated Transformer (Harvard NLP) was a great reference.

## License

MIT.
