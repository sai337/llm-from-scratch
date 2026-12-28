"""
02 — Embeddings: giving every token a meaning-vector
====================================================
A token is just an integer, e.g. 104 for 'h'. An integer has no meaning
a network can work with — is 104 close to 105? Nobody knows.

An embedding fixes that. Every token gets a VECTOR of numbers, e.g.
64 or 384 numbers long, that represents what that token means.
Tokens that behave alike end up with similar vectors.

How it works — a lookup, not a calculation
-------------------------------------------
An embedding is just a TABLE (a matrix) with one row per token:

    token_embedding_table, shape [vocab_size, n_embd]
        row 0  -> vector for token 0
        row 1  -> vector for token 1
        ...

Looking up a token means pulling out its row. No maths happens here,
just indexing — like looking up a word in a dictionary. In PyTorch:

    table = nn.Embedding(vocab_size, n_embd)
    vector = table(token_id)          # returns row `token_id`

Positional embeddings — "WHERE am I?"
--------------------------------------
Attention (step 04) looks at all positions at once, so on its own it
has no idea about word order. "dog bites man" and "man bites dog"
would look the same. So we add a second table:

    position_embedding_table, shape [block_size, n_embd]

Position 0 gets row 0, position 1 gets row 1, and so on. The model
adds token vector + position vector, so each token now knows BOTH
what it is and where it sits.

Why embeddings CHANGE every learning loop
------------------------------------------
Both tables start as RANDOM numbers — the model knows nothing yet.
But they are WEIGHTS (parameters) of the model, exactly like every
other weight. Each training step:

  1. forward pass uses the current vectors,
  2. the loss says how wrong the predictions were,
  3. backprop computes how each number in each vector should move,
  4. the optimizer nudges every vector a tiny amount.

So the vectors are not fixed facts — they are learned. After training,
tokens that appear in similar places (say 'king' and 'queen') end up
with similar vectors, because the training kept pushing them together.
That learned similarity IS the model's understanding, in its simplest form.
"""

import torch
import torch.nn as nn


def build_embeddings(vocab_size, n_embd, block_size):
    """Create the two lookup tables, randomly initialised."""
    token_emb = nn.Embedding(vocab_size, n_embd)     # [vocab_size, n_embd]
    pos_emb = nn.Embedding(block_size, n_embd)       # [block_size, n_embd]
    return token_emb, pos_emb


def embed_tokens(token_emb, pos_emb, idx):
    """idx: [batch, time] token ids -> [batch, time, n_embd] vectors.

    Adds what-each-token-is (token table) to where-it-sits (position table).
    """
    batch, time = idx.shape
    tok = token_emb(idx)                              # [batch, time, n_embd]
    pos = pos_emb(torch.arange(time, device=idx.device))              # [time, n_embd]
    return tok + pos                                  # broadcast over batch


if __name__ == "__main__":
    # Tiny demo: 65 tokens (Tiny Shakespeare vocab), 8-dim vectors, 4 positions.
    torch.manual_seed(0)
    vocab_size, n_embd, block_size = 65, 8, 4
    token_emb, pos_emb = build_embeddings(vocab_size, n_embd, block_size)

    print("token table shape   :", tuple(token_emb.weight.shape), " [vocab, n_embd]")
    print("position table shape:", tuple(pos_emb.weight.shape), " [block_size, n_embd]")
    print("first row of token table (token 0, random start):")
    print(token_emb.weight[0])

    idx = torch.tensor([[10, 20, 30, 40]])           # 1 sequence, 4 tokens
    x = embed_tokens(token_emb, pos_emb, idx)
    print("\nembedded sequence shape:", tuple(x.shape), " [batch, time, n_embd]")

    # Proof that embeddings LEARN: one tiny optimizer step moves the vectors.
    before = token_emb.weight[10].clone()
    loss = x.sum()                                    # fake loss, just for demo
    loss.backward()
    with torch.no_grad():                             # plain gradient step
        token_emb.weight -= 0.01 * token_emb.weight.grad
    print("\nvector for token 10 changed after one step:",
          not torch.equal(before, token_emb.weight[10]))
    print("That is the whole secret: random start, small nudges, meaning emerges.")
