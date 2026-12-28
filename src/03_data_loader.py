"""
03 — Data loader: feeding the model bite-size pieces
====================================================
The model never sees the whole book at once. Training works like this:

  1. Take the entire text, turn it into one long list of token numbers.
  2. Split it: first 90% = TRAINING set, last 10% = VALIDATION set.
     The validation set is never trained on — it is the honest exam
     that tells us whether the model is actually learning or just
     memorising the training text.
  3. Each step, grab a random BATCH of short sequences (see get_batch).

get_batch — the x / y shifted-by-one trick
------------------------------------------
Language modelling is "predict the next token". So from one chunk of
text we make TWO sequences:

  x: the input, e.g.  tokens [10, 20, 30, 40]
  y: the target, the SAME tokens shifted one step left: [20, 30, 40, 50]

At position 0 the model sees token 10 and must predict 20.
At position 1 it sees 10, 20 and must predict 30. And so on.
One chunk of text therefore gives us block_size training examples
for free — that is why this works so well.

  block_size: length of each sequence (the context window).
  batch_size: how many random sequences per step.
"""

import pathlib

import torch

# --- load the tokenizer step by file path (names starting with a digit
# --- cannot be imported normally in Python) ---
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "step01_tokenizer", pathlib.Path(__file__).parent / "01_tokenizer.py"
)
_tokenizer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tokenizer)


def load_data(data_path, train_frac=0.9, tokenizer=None):
    """Read text, encode it, split 90/10 into train and validation tensors.

    Without a tokenizer it builds the character one from the text itself."""
    text = pathlib.Path(data_path).read_text(encoding="utf-8")
    if tokenizer is None:
        tokenizer = _tokenizer.CharTokenizer(_tokenizer.build_vocab(text)[0])
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n_train = int(train_frac * len(data))
    return data[:n_train], data[n_train:]


def get_batch(data, block_size, batch_size, device="cpu"):
    """Pull a random batch of (x, y) pairs from one long token tensor.

    x: [batch, block_size]     — the input tokens
    y: [batch, block_size]     — the same tokens, shifted one step left
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    # Tiny demo.
    data_path = pathlib.Path(__file__).parent.parent / "data" / "input.txt"
    if data_path.exists():
        train_data, val_data = load_data(data_path)
        print(f"train tokens: {len(train_data):,} | val tokens: {len(val_data):,}")
    else:
        text = "hello world, this is a tiny demo dataset for the data loader."
        _, stoi, itos = _tokenizer.build_vocab(text)
        data = torch.tensor(_tokenizer.encode(text, stoi), dtype=torch.long)
        train_data, val_data = data, data
        print("No data/input.txt found — demoing on a small built-in string.")

    x, y = get_batch(train_data, block_size=8, batch_size=2)
    print("\nx shape:", tuple(x.shape), " y shape:", tuple(y.shape))
    print("x[0]:", x[0].tolist())
    print("y[0]:", y[0].tolist())
    print("Notice: y is x shifted one step left — same tokens, one position earlier.")
    print("The model reads x and is graded on predicting y.")
