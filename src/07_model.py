"""
07 — The full GPT model: stacking Blocks into a language model
===============================================================
Everything so far snaps together here:

    token ids [batch, time]
        │
        ▼
    token embeddings + position embeddings     (step 02)
        │
        ▼
    Block 1  ──►  Block 2  ──►  ...  ──►  Block N   (step 06)
        │
        ▼
    final LayerNorm
        │
        ▼
    lm_head: Linear(n_embd -> vocab_size)   ("language modelling head")
        │
        ▼
    logits [batch, time, vocab_size]
        -- one score per vocabulary character, per position.
           The highest score is the model's favourite next character.

The lm_head is just a linear layer: it turns the final 384-number
vector at each position into 65 scores, one per character in the
vocabulary. Softmax turns those scores into probabilities.

Why a final LayerNorm? After N Blocks the vectors can drift to large
values. One last normalisation steadies them before the lm_head reads
them — cheap insurance for stable training.

Parameter count: the function below adds up every weight in the model.
Roughly, this tiny GPT (vocab 65, n_embd 384, 6 layers) has ~10M
parameters — big enough to write recognisable Shakespeare-like text.
Training it wants a GPU; on a CPU use the `night` profile in config.yaml.
"""

import pathlib

import torch
import torch.nn as nn

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "step06_block", pathlib.Path(__file__).parent / "06_block.py"
)
_step06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step06)
Block = _step06.Block


class GPTLanguageModel(nn.Module):
    """A small GPT: embeddings -> N Blocks -> final norm -> lm_head."""

    def __init__(self, vocab_size, block_size, n_embd=384, n_head=6,
                 n_layer=6, dropout=0.2, n_kv_heads=None):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout, n_kv_heads)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        """idx: [batch, time] token ids.
        Returns logits [batch, time, vocab_size].
        The loss is computed in 08_train.py — here we only produce logits,
        so this file stays about the MODEL, not the training.
        """
        batch, time = idx.shape
        tok_emb = self.token_embedding_table(idx)                       # [B, T, C]
        pos_emb = self.position_embedding_table(torch.arange(time, device=idx.device))  # [T, C]
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                       # [B, T, V]
        return logits

    def use_fused_attention(self, on=True):
        """Switch every Block between hand-written and fused attention."""
        for block in self.blocks:
            block.attn.fused = bool(on)
        return self

    def count_parameters(self):
        """How many trainable numbers does this model have?"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Tiny demo: vocab 65, block 8, n_embd 32, 2 layers — runs in a blink.
    torch.manual_seed(0)
    model = GPTLanguageModel(vocab_size=65, block_size=8,
                             n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    idx = torch.randint(0, 65, (2, 8))       # 2 fake sequences of 8 tokens
    logits = model(idx)
    print("parameters:", f"{model.count_parameters():,}")
    print("input shape :", tuple(idx.shape), " [batch, time]")
    print("logits shape:", tuple(logits.shape), " [batch, time, vocab_size]")
    print("At each position, 65 scores — one per character.")
    print("Softmax them and you have 'what comes next?' probabilities.")
