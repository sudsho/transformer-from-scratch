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

## Quick start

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
