"""
01 — Tokenizer: turning text into numbers
================================================
A neural network cannot read letters. It only understands numbers.
A tokenizer is the translator between the two worlds:

    text  --encode-->  numbers (tokens)  --model-->  numbers  --decode-->  text

Here we use the simplest possible tokenizer: CHARACTER level.
Every unique character gets its own number.

    "hello" -> [104, 101, 108, 108, 111]  (if h=104, e=101, ...)

Two dictionaries do all the work:
  stoi: string-to-int, e.g. {'h': 104, 'e': 101, ...}
  itos: int-to-string, the reverse, e.g. {104: 'h', 101: 'e', ...}

Char vs BPE — why characters here, and when to switch
------------------------------------------------------
* CHAR (this file): one token per character. Tiny vocabulary
  (Tiny Shakespeare has only 65 unique characters), dead simple,
  nothing to learn. Downside: a 256-character context window only
  holds 256 characters — about 50 words. The model must spell every
  word letter by letter.
* BPE (Byte Pair Encoding, what real models use): the tokenizer LEARNS
  the most common chunks of text ("ing", " the", "tion") and makes them
  single tokens. Same 256-token window then holds ~1000 characters (big vocabulary).
  Vocabulary grows to tens of thousands, and you need a training step
  for the tokenizer itself.

Rule of thumb: learn with char first (this project), switch to BPE
when your text gets big or your vocabulary would pass a few thousand
unique characters — or when you want longer effective context.
"""

import pathlib


def build_vocab(text):
    """Collect every unique character, sort them, number them from 0."""
    chars = sorted(set(text))          # the vocabulary, in a fixed order
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


def encode(text, stoi):
    """Text -> list of integers."""
    return [stoi[ch] for ch in text]


def decode(tokens, itos):
    """List of integers -> text."""
    return "".join(itos[t] for t in tokens)


class CharTokenizer:
    """The two dictionaries plus encode/decode, in one object.

    BPETokenizer in step 12 has the same methods, so training, generating
    and fine-tuning do not care which of the two they were given.
    """

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = dict(enumerate(self.chars))

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return encode(text, self.stoi)

    def decode(self, tokens):
        return decode(tokens, self.itos)

    def unknown(self, text):
        """Characters in `text` that this tokenizer has no number for."""
        return sorted(set(text) - set(self.stoi))

    def to_dict(self):
        return {"type": "char", "chars": self.chars}


def load_vocab(data_path):
    """Read a text file and build its vocabulary. Returns (text, chars, stoi, itos)."""
    text = pathlib.Path(data_path).read_text(encoding="utf-8")
    chars, stoi, itos = build_vocab(text)
    return text, chars, stoi, itos


if __name__ == "__main__":
    # Tiny demo: runs on its own, no other file needed.
    # Tries the real dataset first, falls back to a small sample string.
    data_path = pathlib.Path(__file__).parent.parent / "data" / "input.txt"
    if data_path.exists():
        text = data_path.read_text(encoding="utf-8")
    else:
        text = "To be, or not to be, that is the question.\n"

    chars, stoi, itos = build_vocab(text)
    vocab_size = len(chars)

    print(f"total characters : {len(text):,}")
    print(f"unique characters: {vocab_size}  <- this is the vocab size")
    print(f"vocabulary       : {chars}")

    sample = "To be, or not to be"
    if set(sample) - set(chars):       # your own data may lack some letters
        sample = text[:20]
    tokens = encode(sample, stoi)
    print(f"\nencode({sample!r}) -> {tokens}")
    print(f"decode({tokens}) -> {decode(tokens, itos)!r}")
    print("\nRound trip works: decode(encode(x)) == x")
