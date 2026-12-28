"""
04 — Attention: letting tokens talk to each other (single head)
===============================================================
One token on its own knows very little. "bank" — river bank or money
bank? The meaning comes from the OTHER tokens around it.

Attention is the mechanism that lets each token look at the tokens
before it and borrow information from them. One attention HEAD does
this in five plain steps:

  1. Make three versions of every token vector:
       Q (Query)  — "what am I looking for?"
       K (Key)    — "what do I contain?"
       V (Value)  — "what do I pass on if I get picked?"
     Each is a small learned linear layer (a matrix multiply).

  2. Scores: for each position, dot its Query with every Key.
     High dot product = "these two tokens are related".
     scores = Q @ K^T

  3. Scale: divide by sqrt(head_size). Without this, the dot products
     grow huge as vectors get longer, softmax becomes razor-sharp,
     and learning stalls. Scaling keeps the numbers in a healthy range.

  4. Causal mask: a token may only look BACKWARD, never forward.
     Otherwise it could cheat by peeking at the answer it must predict.
     We use a lower-triangular mask: positions after the current one
     are set to -infinity BEFORE the softmax, so they get weight 0.

              t=0  t=1  t=2  t=3
       t=0  [  1    0    0    0  ]
       t=1  [  1    1    0    0  ]
       t=2  [  1    1    1    0  ]
       t=3  [  1    1    1    1  ]

  5. Softmax turns scores into weights (they sum to 1), then the
     output is the weighted sum of the Values:
         out = weights @ V
     Each token becomes a blend of the tokens it paid attention to.

That blend is the output:
[batch, time, n_embd] -> [batch, time, head_size].
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleHeadAttention(nn.Module):
    """One attention head."""

    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        super().__init__()
        self.head_size = head_size
        # One linear layer each for Q, K, V. bias=False keeps it minimal.
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # The causal mask, stored once, never trained (register_buffer).
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch, time, _ = x.shape
        k = self.key(x)     # [batch, time, head_size]
        q = self.query(x)   # [batch, time, head_size]
        v = self.value(x)   # [batch, time, head_size]

        # 1) scores: how much does each query like each key?
        #    (B, T, H) @ (B, H, T) -> (B, T, T): scores[b, t, s] =
        #    how much token t attends to token s.
        scores = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(self.head_size))

        # 2) causal mask: forbid looking into the future.
        scores = scores.masked_fill(self.tril[:time, :time] == 0, float("-inf"))

        # 3) weights: softmax -> rows sum to 1.
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # 4) output: weighted sum of the Values.
        return weights @ v   # [batch, time, head_size]


if __name__ == "__main__":
    # Tiny demo: 2 sequences, 4 tokens, 8-dim vectors, head size 8.
    torch.manual_seed(0)
    head = SingleHeadAttention(n_embd=8, head_size=8, block_size=4)
    x = torch.randn(2, 4, 8)
    out = head(x)
    print("input shape :", tuple(x.shape), " [batch, time, n_embd]")
    print("output shape:", tuple(out.shape), " [batch, time, head_size]")
    print("Same shape in and out — attention rewrites each token")
    print("as a blend of the tokens before it, without changing the size.")
