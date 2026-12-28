"""
06 — The Block: one transformer layer
======================================
A Block is the repeating unit of the transformer. Stack 6 of them and
you have a 6-layer GPT; stack 96 and you have something like GPT-3.

One Block, in order — picture it as a sandwich:

        x  (input vectors, [batch, time, n_embd])
        │
        ├─► LayerNorm ──► Multi-Head Attention ──┐
        │                                        │  (+ residual)
        ├────────────────────────────────────────┘
        │   "let the tokens talk, then add the
        │    conversation back to the original"
        │
        ├─► LayerNorm ──► Feed-Forward ──────────┐
        │                                        │  (+ residual)
        ├────────────────────────────────────────┘
        │   "think about each token on its own,
        │    then add the thinking back"
        ▼
        x  (output vectors, same shape)

The pieces:
  * Residual connections (the "+ x" shortcuts): the Block only has to
    learn the CHANGE to make, not rebuild the vector from scratch.
    Without them, gradients fade as the network gets deeper and
    deep models simply stop learning. Think of it as "keep what you
    had, add what you learned".
  * LayerNorm: re-centres each vector (mean 0, variance 1) before it
    enters attention or the feed-forward. Keeps numbers in a sane range
    so training stays stable. (We normalise BEFORE each sub-layer —
    "pre-norm" — which trains more reliably than the original post-norm.)
  * Feed-Forward: a tiny two-layer MLP applied to EACH token position
    independently (no talking to neighbours — that was attention's job).
    It expands 4x (n_embd -> 4*n_embd), applies ReLU (negative numbers
    become 0, positives pass through — the network's "decision"), then
    projects back down to n_embd. This is where most of the model's
    "knowledge" lives: the wide middle layer is a big memory of patterns.
  * Dropout: randomly zeroes some numbers during training so the model
    cannot lean on any single neuron — it has to spread the knowledge.
"""

import pathlib

import torch
import torch.nn as nn

# Load the previous step by file path (names starting with a digit
# cannot be imported normally in Python).
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "step05_multihead", pathlib.Path(__file__).parent / "05_multihead_and_kv.py"
)
_step05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step05)
MultiHeadAttention = _step05.MultiHeadAttention


class FeedForward(nn.Module):
    """Think about one token on its own: expand 4x, ReLU, shrink back."""

    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # expand: room to hold patterns
            nn.ReLU(),                       # non-linearity: the "decision"
            nn.Linear(4 * n_embd, n_embd),   # project back down
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One transformer layer: attention + feed-forward, each with a residual."""

    def __init__(self, n_embd, n_head, block_size, dropout=0.0, n_kv_heads=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout, n_kv_heads)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # communication, then keep the original
        x = x + self.ffwd(self.ln2(x))   # thinking, then keep the original
        return x


if __name__ == "__main__":
    # Tiny demo: one Block, 2 sequences of 4 tokens, 12-dim vectors, 3 heads.
    torch.manual_seed(0)
    block = Block(n_embd=12, n_head=3, block_size=4)
    x = torch.randn(2, 4, 12)
    out = block(x)
    print("input shape :", tuple(x.shape))
    print("output shape:", tuple(out.shape))
    print("Same shape in and out — that is why Blocks can be stacked")
    print("like LEGO bricks, as many as you like.")
