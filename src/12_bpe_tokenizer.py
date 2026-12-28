"""
12 — BPE tokenizer: the tokenizer learns its own vocabulary
================================================================
WHAT
----
BPE = Byte Pair Encoding. Instead of one token per character (see
01_tokenizer.py), the tokenizer LEARNS the most common chunks of
text and makes each chunk a single token.

    char level: "understanding" -> 13 tokens: u n d e r s t a n d i n g
    BPE level : "understanding" ->  3 tokens: "under" "stand" "ing"

The training algorithm is almost embarrassingly simple, and that is
the point — it is three steps, repeated:

    1. Start with single characters: every word is a list of letters.
    2. Count every adjacent pair of symbols, across the whole text.
    3. Merge the most frequent pair into one new symbol.
    Repeat 2-3 until the vocabulary is big enough.

That is all BPE is. No neural network, no gradients, just counting
and merging. It is a data-preparation step, like building a lookup
table — the same kind of step as sorting a vocabulary in
01_tokenizer.py, only this time the vocabulary is *learned*.

WHY
---
A 256-token context window holds only 256 characters at char level
— about 50 words. With BPE each token carries a chunk: a 1,000-token
vocabulary trained here fits about 640 to 690 characters in the same window,
and the far bigger vocabularies of real models fit roughly 1,000.
The price is a bigger embedding table and lm_head. Real models (GPT-2, Llama, Gemma) all use BPE or a cousin
of it, with vocabularies in the tens of thousands.

There is a second, quieter reason: frequent words become cheap.
" the", " and", "ing", "tion" each become one token, so the model
spends its 256 positions on *meaning* instead of on spelling out
" t-h-e" letter by letter, every single time.

HOW DEEP
--------
Understand these four things and you understand BPE:

  * A "merge" is just a pair of symbols glued together, remembered
    in order. The order matters: merges are applied earliest first.
  * Merges only happen INSIDE one pre-token (a word with its leading
    space, e.g. " the"). They never cross a word boundary — that is
    how the tokenizer knows where words end, and it is exactly how
    real tokenizers work (they pre-split text, then merge within
    each piece).
  * The vocabulary is: special tokens + every unique character +
    every merged chunk, in the order they were created.
  * Encoding replays the merges: start from characters, apply the
    merges in the order they were learned, earliest first.

WHERE TO STOP
-------------
Do not train BPE on a tiny file and expect magic. A merge is only
meaningful if the pair repeats many times. On a few hundred words
you will learn merges like "th" and then noise. Tiny Shakespeare
(~1.1 MB) is just big enough for a few hundred honest merges.
Stop merging when the most frequent remaining pair occurs only
once — gluing two symbols that appear together once teaches
nothing, it just memorises one spot in the text.

EXAMPLE — a toy corpus, worked by hand
---------------------------------------
Corpus: "low lower lowest" (three words).

Start (characters):
    low   -> l o w
    lower -> l o w e r
    lowest-> l o w e s t

Count adjacent pairs:
    (l, o) appears 3 times, (o, w) appears 3 times,
    (w, e) appears 2 times, the rest appear once.
Tie between (l, o) and (o, w): this trainer picks the
lexicographically smaller pair, so (l, o) wins.
Merge 1: "l" + "o" -> "lo"
    low -> lo w,  lower -> lo w e r,  lowest -> lo w e s t
Merge 2: ("lo", "w") appears 3 times -> "low"
    low -> low,  lower -> low e r,  lowest -> low e s t
Words after the first keep their leading space (" lower"), so next:
Merge 3: (" ", "low") and ("low", "e") both appear 2 times; the space
sorts first, so -> " low"
Merge 4: (" low", "e") appears 2 times -> " lowe"
    " lower" -> " lowe" r,   " lowest" -> " lowe" s t
Every remaining pair appears once, so the trainer stops here.
" lower" is now two tokens and " lowest" is three.

CI/CD analogy: BPE training is like building a shared library of
reusable parts. First you notice the same snippet ("ing") pasted
everywhere in the codebase; you extract it into one helper and
call it everywhere. Each merge is one extraction. The model
(training) then builds on top of those helpers instead of
re-typing the snippet every time.

WHAT CHANGES DOWNSTREAM (read this before you switch)
------------------------------------------------------
* vocab_size changes: 65 (char) -> 200, 1,000, 32,000 (BPE).
  The embedding table is vocab_size x n_embd and the lm_head is
  n_embd x vocab_size, so both grow with the vocabulary. That is
  the only shape change — attention, feed-forward, loss and the
  training loop do not care what a token is.
* Old checkpoints will NOT fit a BPE model. A char checkpoint has
  a 65-row embedding table; a BPE model needs a 1,000-row one.
  Loading it would be like restoring a database backup into a
  schema with different columns. You must retrain from scratch.
* A token now covers more text, so block_size=256 means more
  characters per window — and max_iters / learning rate may need
  a small re-tune, because each step now sees more text.
* Training and generation MUST use the same saved vocabulary file
  (data/bpe_vocab.json). If they disagree, token 412 means "ing"
  in one and " the" in the other, and the output is garbage.

HOW TO USE BPE IN THIS PROJECT
------------------------------
  1. Train and save the tokenizer (on the same data/input.txt):
         python src/12_bpe_tokenizer.py --vocab-size 1000
  2. In config.yaml set:
         vocab_type: bpe
  3. Train from scratch, as usual:
         python train_gpt.py --night

The checkpoint stores the tokenizer, so generating and fine-tuning need no
extra setting. Do not compare BPE loss with character loss: a BPE model
guesses bigger pieces from a bigger menu, so its number is naturally higher
(random guessing over 1,000 tokens is ln(1000) = 6.91, not 4.17).

Run this file on its own:
    python src/12_bpe_tokenizer.py                  # demo: vocab 200
    python src/12_bpe_tokenizer.py --vocab-size 1000 --output data/bpe_vocab.json
    python src/12_bpe_tokenizer.py --help
"""

import argparse
import collections
import json
import pathlib
import re
import time

# --- Pre-tokenization ---------------------------------------------------
# Split text into pieces, and merges never cross a piece boundary.
#   "\s*\w+"  a word with its leading spaces attached: " the", "\n\nTo"
#   "\s+"     a run of whitespace on its own (e.g. before punctuation)
#   "[^\s\w]" one other character (punctuation, symbols)
# Joining the pieces back together reproduces the original text
# exactly — that is what makes decode(encode(x)) == x possible.
PRETOKEN_RE = re.compile(r"\s*\w+|\s+|[^\s\w]")

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
UNK_TEXT = "\ufffd"  # what <unk> decodes to: the replacement character


def pretokenize(text):
    """Split text into pre-tokens. Lossless: "".join(pieces) == text."""
    return PRETOKEN_RE.findall(text)


class BPETokenizer:
    """A BPE tokenizer: a vocabulary + an ordered list of merges."""

    def __init__(self, vocab, merges, special_tokens=None, merge_counts=None):
        self.vocab = dict(vocab)                    # token string -> id
        self.id_to_token = {i: t for t, i in vocab.items()}
        self.merges = [tuple(m) for m in merges]    # ordered [(a, b), ...]
        self.merge_rank = {m: i for i, m in enumerate(self.merges)}
        self.special_tokens = list(special_tokens or [])
        self.merge_counts = list(merge_counts or [])
        self.unk_id = self.vocab.get("<unk>")

    def __len__(self):
        return len(self.vocab)

    # --- encoding / decoding -------------------------------------------
    def encode(self, text):
        """Text -> list of token ids. Applies merges earliest-first
        inside each pre-token. Unknown characters become <unk>."""
        ids, seen = [], {}
        for piece in pretokenize(text):
            if piece in seen:     # same word as before: reuse the answer
                ids.extend(seen[piece])
                continue
            tokens = list(piece)  # start from single characters
            # Repeatedly merge the earliest-learned pair present.
            while len(tokens) >= 2:
                best_rank, best_pos = None, None
                for i in range(len(tokens) - 1):
                    rank = self.merge_rank.get((tokens[i], tokens[i + 1]))
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank, best_pos = rank, i
                if best_rank is None:
                    break  # no learned merge applies to this piece
                a, b = tokens[best_pos], tokens[best_pos + 1]
                tokens = tokens[:best_pos] + [a + b] + tokens[best_pos + 2:]
            seen[piece] = [self.vocab.get(tok, self.unk_id) for tok in tokens]
            ids.extend(seen[piece])
        return ids

    def encode_tokens(self, text):
        """Text -> list of token *strings* (readable, for teaching)."""
        return [self.id_to_token[i] for i in self.encode(text)]

    def decode(self, ids):
        """Token ids -> text. Special tokens <pad>/<bos>/<eos> are
        control tokens, not text, so they decode to nothing."""
        out = []
        for i in ids:
            tok = self.id_to_token.get(i, "<unk>")
            if tok in ("<pad>", "<bos>", "<eos>"):
                continue
            out.append(UNK_TEXT if tok == "<unk>" else tok)
        return "".join(out)

    def unknown(self, text):
        """Characters in `text` that this tokenizer would turn into <unk>."""
        return sorted(set(text) - set(self.vocab))

    # --- saving / loading ------------------------------------------------
    def to_dict(self):
        return {
            "type": "bpe",
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
            "special_tokens": self.special_tokens,
            "vocab_size": len(self.vocab),
        }

    def save(self, path):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1),
                        encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data):
        return cls(data["vocab"], data["merges"],
                   data.get("special_tokens", []))


def train_bpe(text, vocab_size=1000, special_tokens=None, verbose=True):
    """Learn a BPE vocabulary from text. Returns a BPETokenizer.

    vocab_size counts EVERYTHING: special tokens + unique characters
    + merged chunks. So the number of merges learned is
    vocab_size - len(special_tokens) - len(unique characters).
    """
    specials = list(special_tokens if special_tokens is not None
                    else SPECIAL_TOKENS)
    chars = sorted(set(text))  # the starting symbols, one per character
    vocab = {tok: i for i, tok in enumerate(specials + chars)}
    merges, merge_counts = [], []

    # Count how often each pre-token occurs, then work on unique
    # pre-tokens only — 1.1M characters become ~tens of thousands
    # of unique pieces, which is what makes this fast in pure Python.
    words = {}
    for piece, freq in collections.Counter(pretokenize(text)).items():
        words[tuple(piece)] = freq

    num_merges = max(0, vocab_size - len(vocab))
    if verbose:
        print(f"unique characters : {len(chars)}")
        print(f"special tokens    : {specials}")
        print(f"unique pre-tokens : {len(words):,}")
        print(f"merges to learn   : {num_merges}")

    for step in range(num_merges):
        # Count every adjacent pair, weighted by how often its
        # pre-token occurs in the text.
        pair_counts = collections.Counter()
        for word, freq in words.items():
            for a, b in zip(word, word[1:]):
                pair_counts[(a, b)] += freq
        if not pair_counts:
            break
        # Most frequent pair wins; ties break to the
        # lexicographically smaller pair so training is deterministic.
        (best, count) = min(pair_counts.items(),
                            key=lambda kv: (-kv[1], kv[0]))
        if count < 2:
            # The most common pair in the whole text occurs once.
            # Merging it would memorise one spot, not learn a pattern.
            if verbose:
                print(f"stopping early at merge {step}: best pair "
                      f"occurs only once")
            break
        new_token = best[0] + best[1]
        merges.append(best)
        merge_counts.append(count)
        # Two different merges can build the same text ("a"+"bc", "ab"+"c").
        # Keep the first id: reusing len(vocab) would give two tokens one id.
        vocab.setdefault(new_token, len(vocab))
        # Apply this merge everywhere it occurs.
        new_words = {}
        for word, freq in words.items():
            merged, j = [], 0
            while j < len(word):
                if (j < len(word) - 1
                        and (word[j], word[j + 1]) == best):
                    merged.append(new_token)
                    j += 2
                else:
                    merged.append(word[j])
                    j += 1
            merged = tuple(merged)
            new_words[merged] = new_words.get(merged, 0) + freq
        words = new_words
        if verbose and (step + 1) % 25 == 0:
            print(f"  merge {step + 1:>4}/{num_merges}: "
                  f"{best[0]!r} + {best[1]!r} -> {new_token!r} "
                  f"(occurred {count:,} times)")

    if verbose:
        print(f"merges learned    : {len(merges)}")
        print(f"final vocab size  : {len(vocab)}")
    return BPETokenizer(vocab, merges, specials, merge_counts)


def main():
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer from scratch (pure Python).")
    parser.add_argument("--data", default=None,
                        help="text file to train on (default: data/input.txt)")
    parser.add_argument("--vocab-size", type=int, default=200,
                        help="total vocabulary size incl. specials + "
                             "characters (default: 200 for the demo)")
    parser.add_argument("--output", default=None,
                        help="where to save the vocab JSON "
                             "(default: data/bpe_vocab.json)")
    parser.add_argument("--test", default="To be, or not to be, that is the question.",
                        help="sentence to encode/decode in the demo")
    args = parser.parse_args()

    root = pathlib.Path(__file__).parent.parent
    data_path = pathlib.Path(args.data) if args.data else root / "data" / "input.txt"
    out_path = pathlib.Path(args.output) if args.output else root / "data" / "bpe_vocab.json"

    if data_path.exists():
        text = data_path.read_text(encoding="utf-8")
    else:
        text = ("To be, or not to be, that is the question.\n" * 200)
        print("No data/input.txt found — demoing on a repeated sample string.")

    print(f"training text: {len(text):,} characters from {data_path}")
    t0 = time.time()
    bpe = train_bpe(text, vocab_size=args.vocab_size)
    print(f"training took {time.time() - t0:.1f}s")

    # --- the first merges: what did it actually learn? ---
    print("\nFirst 5 merges learned:")
    for i, (a, b) in enumerate(bpe.merges[:5]):
        count = bpe.merge_counts[i] if i < len(bpe.merge_counts) else "?"
        print(f"  {i + 1}. {a!r} + {b!r} -> {a + b!r}   (occurred {count:,} times)")

    # --- char vs BPE on the same sentence ---
    test = args.test
    if bpe.unknown(test):          # your own data may lack some letters
        test = text[:40]
    char_vocab = sorted(set(text))
    char_ids = [char_vocab.index(ch) for ch in test]
    bpe_ids = bpe.encode(test)
    print(f"\nTest sentence: {test!r}")
    print(f"char tokens ({len(char_ids)}): {char_ids}")
    print(f"BPE tokens  ({len(bpe_ids)}): {bpe.encode_tokens(test)}")
    print(f"BPE ids     ({len(bpe_ids)}): {bpe_ids}")
    print(f"-> BPE uses {len(char_ids) - len(bpe_ids)} fewer tokens "
          f"({len(char_ids)} -> {len(bpe_ids)}) for the same sentence.")

    # --- round trip: nothing may be lost ---
    roundtrip = bpe.decode(bpe_ids)
    print(f"\ndecode(encode(sentence)) -> {roundtrip!r}")
    print(f"Round trip exact: {roundtrip == test}")
    assert roundtrip == test, "round trip failed!"

    sample = text[:500]
    assert bpe.decode(bpe.encode(sample)) == sample, \
        "round trip failed on a 500-char slice of the training text!"
    print("Round trip exact on a 500-char slice of Tiny Shakespeare too.")

    # --- save ---
    bpe.save(out_path)
    size = out_path.stat().st_size
    print(f"\nSaved vocab JSON to {out_path} ({size:,} bytes, "
          f"{len(bpe)} tokens, {len(bpe.merges)} merges)")
    print("Use it: set `vocab_type: bpe` in config.yaml, then train.")


if __name__ == "__main__":
    main()
