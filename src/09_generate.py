"""
09 — Generating text: sampling from the model
==============================================
Training taught the model P(next token | previous tokens). Generating
is just rolling that dice over and over:

  1. Feed the model your starting text ("seed").
  2. It returns probabilities for the next token.
  3. Pick one token (see sampling below), append it, repeat.

Two knobs control HOW the pick is made:

  * Temperature: divides the logits before softmax.
      - temperature < 1 (e.g. 0.7): sharpens the probabilities.
        The favourite token wins more often -> safer, more repetitive.
      - temperature = 1: the model's raw probabilities.
      - temperature > 1 (e.g. 1.5): flattens the probabilities.
        Rare tokens show up more -> wilder, more creative, more errors.
      - temperature -> 0: always the single best token (greedy).
        Deterministic, and usually boring loops.
  * Top-k: only consider the k most likely tokens, set the rest to
    -infinity before sampling. top_k=10 means "pick from the 10 best".
    This cuts off the long tail of weird tokens that temperature alone
    would sometimes let through. Combine both: temperature shapes the
    odds, top-k removes the silly options.

The context window still applies: at each step we feed only the last
block_size tokens, because the position table only has that many rows.

Run it:
    python src/09_generate.py                     # demo, untrained model
    python src/09_generate.py --prompt "ROMEO:"   # your trained checkpoint
"""

import argparse
import pathlib

import torch
import torch.nn.functional as F

import importlib.util


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).parent / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_step07 = _load("step07_model", "07_model.py")
GPTLanguageModel = _step07.GPTLanguageModel


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """Keep predicting the next token and appending it.

    idx: [batch, time] starting tokens. Returns the extended sequence.
    """
    model.eval()
    for _ in range(max_new_tokens):
        # Only the last block_size tokens fit in the context window.
        idx_cond = idx[:, -model.block_size:]
        logits = model(idx_cond)              # [batch, time, vocab]
        logits = logits[:, -1, :]             # last position only
        if temperature <= 0:                  # greedy: always the best token
            idx = torch.cat([idx, logits.argmax(-1, keepdim=True)], dim=1)
            continue
        logits = logits / temperature
        if top_k:                             # None or 0 = no filtering
            # Keep only the top_k scores; ban everything else.
            cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)  # roll the dice
        idx = torch.cat([idx, next_token], dim=1)
    model.train()
    return idx


def demo():
    # Tiny demo: an UNTRAINED model, so the output is random characters.
    # That is expected — generation only sounds good after real training.
    torch.manual_seed(0)
    model = GPTLanguageModel(vocab_size=65, block_size=16,
                             n_embd=32, n_head=4, n_layer=1, dropout=0.0)
    start = torch.zeros((1, 1), dtype=torch.long)   # start from token 0
    out = generate(model, start, max_new_tokens=50, temperature=1.0, top_k=10)
    print("untrained model, 50 sampled tokens:", out[0].tolist())
    print("Random-looking output is CORRECT here — the model has learned")
    print("nothing yet. After training, these same dice rolls produce")
    print("Shakespeare-like text. Try temperature 0.7 vs 1.5 after training")
    print("and compare: safer vs wilder.")


def main():
    ap = argparse.ArgumentParser(description="Write text with a trained checkpoint.")
    ap.add_argument("--prompt", help="starting text; leave out for the untrained demo")
    ap.add_argument("--checkpoint", default=str(
        pathlib.Path(__file__).parent.parent / "checkpoints" / "model.pt"))
    ap.add_argument("--max_new_tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40, help="0 = no filtering")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    if a.prompt is None:
        return demo()
    if not pathlib.Path(a.checkpoint).exists():
        raise SystemExit(f"No checkpoint at {a.checkpoint}. Run train_gpt.py first.")
    step08 = _load("step08_train", "08_train.py")
    device = step08.pick_device()
    model, tokenizer, _ = step08.load_model(a.checkpoint, device)
    unknown = tokenizer.unknown(a.prompt)
    if unknown or not a.prompt:
        raise SystemExit(f"Prompt is empty or has characters this model never saw: {unknown}")
    torch.manual_seed(a.seed)
    idx = torch.tensor([tokenizer.encode(a.prompt)], device=device)
    out = generate(model, idx, a.max_new_tokens, a.temperature, a.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
