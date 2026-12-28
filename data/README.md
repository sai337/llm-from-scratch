# Data — how to swap the text tomorrow

`input.txt` is Tiny Shakespeare: public-domain Shakespeare text,
1,115,394 characters, 65 unique characters. It is small on purpose —
a beginner can train on it on a laptop CPU (`--night`) and see real learning.

## Replace it with your own text

1. Save your text as a plain `.txt` file (UTF-8 encoding).
   Any text works: your notes, a novel, code, chat logs.
2. Put it here as `data/input.txt` (or point `data_path` in
   `config.yaml` at your file instead).
3. Re-run the tokenizer check so you know your new vocabulary size:

```bash
python src/01_tokenizer.py
```

It prints the number of characters and unique characters. That unique
count becomes `vocab_size` — the model rebuilds it automatically from
whatever file you give it, so there is nothing else to change.

## Tips

- More text is usually better than clever text. A few hundred thousand
  characters is a good starting point; a few thousand is enough to see
  the training loop work, but the output will be gibberish.
- Keep it plain text. Strip out HTML, JSON wrappers, or binary data.
- If your text uses many different characters (for example, lots of
  accents or emoji), the vocabulary grows. That is fine — but if it
  grows into the thousands, read the char-vs-BPE notes in
  `src/01_tokenizer.py`: that is the moment to switch tokenizers.
