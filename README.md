# Yoda Transformer

A tiny character-level GPT (PyTorch) trained to translate English into Yoda-speak.

## Usage

```bash
pip install torch
python train.py                       # trains and saves model.pt
python generate.py "I could approve the budget."
# -> The budget, approve I could.
```

## Files

- `model.py` – decoder-only transformer (`BabyGPT`)
- `config.py` – hyperparameters
- `tokenizer.py` – character-level encode/decode
- `train.py` – training loop
- `generate.py` – inference
- `data/yoda_pairs.txt` – `english => yoda` training pairs
