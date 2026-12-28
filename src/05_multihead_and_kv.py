"""
05 — Multi-head attention, and KV heads (MHA vs GQA vs MQA)
=============================================================
One attention head learns ONE kind of relationship — maybe "subject
follows verb", maybe "this pronoun refers to that noun". But language
has many kinds of relationships at once.

Multi-head attention runs several heads IN PARALLEL, each with its own
Q/K/V weights, then glues their outputs together:

  1. Split: the n_embd-wide vector is divided across n_head heads.
     head_dim = n_embd // n_head      e.g. 384 / 6 = 64
     Each head works on its own 64-number slice.
  2. Each head does single-head attention (step 04) on its slice.
  3. Concat: glue the head outputs back together -> n_embd wide again.
  4. Project: one final linear layer mixes the heads' answers.

Why several small heads instead of one big one? Each head can
specialise. Empirically, different heads learn different jobs —
one tracks the previous word, one tracks names, one tracks grammar.
Together they see more than any single head could.

KV heads — MHA vs GQA vs MQA
-----------------------------
When the model GENERATES text, it must remember the K and V of every
past token (the "KV cache"), because each new token attends to all
previous ones. That cache is the big memory cost at inference time.

  * MHA (Multi-Head Attention): every Q head has its own K and V head.
    n_kv_heads = n_head. Most expressive, biggest cache.
  * GQA (Grouped-Query Attention): several Q heads SHARE one K/V head.
    e.g. 6 Q heads, 2 KV heads -> each KV head serves a group of 3 Q heads.
    Nearly as good, much smaller cache. This is what Llama and Gemma use.
  * MQA (Multi-Query Attention): ALL Q heads share ONE K/V head.
    n_kv_heads = 1. Smallest cache, fastest, slightly weaker.

Set it in config.yaml as `n_kv_heads`. It must divide n_head evenly
(e.g. n_head 6 with n_kv_heads 2 -> group size 3).

KV-cache size (whole model, one sequence) — the formula to remember:
    bytes = 2 x n_kv_heads x head_dim x n_layers x seq_len x bytes_per_number
    (the "2" is because we store BOTH K and V; bytes_per_number is 2
    for fp16/bf16, 4 for fp32)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Multi-head attention with grouped KV heads (MHA / GQA / MQA)."""

    def __init__(self, n_embd, n_head, block_size, dropout=0.0, n_kv_heads=None):
        super().__init__()
        self.n_head = n_head
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_head
        assert n_head % self.n_kv_heads == 0, "n_head must divide evenly by n_kv_heads"
        assert n_embd % n_head == 0, "n_embd must divide evenly by n_head"
        self.group_size = n_head // self.n_kv_heads   # Q heads per KV head
        self.head_dim = n_embd // n_head              # e.g. 384 // 6 = 64

        # One projection per role. Note K and V are SMALLER when GQA/MQA:
        # they only need n_kv_heads * head_dim numbers, not n_head * head_dim.
        self.query = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.key = nn.Linear(n_embd, self.n_kv_heads * self.head_dim, bias=False)
        self.value = nn.Linear(n_embd, self.n_kv_heads * self.head_dim, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)         # mix heads back together
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.fused = False   # True = one ready-made kernel (see step 13)

    def _repeat_kv(self, x):
        """Repeat each KV head `group_size` times so it lines up with Q heads.

        x: [batch, n_kv_heads, time, head_dim]
        -> [batch, n_head, time, head_dim]
        """
        if self.group_size == 1:
            return x
        batch, _, time, dim = x.shape
        x = x[:, :, None, :, :].expand(batch, self.n_kv_heads, self.group_size, time, dim)
        return x.reshape(batch, self.n_head, time, dim)

    def forward(self, x):
        batch, time, _ = x.shape
        q = self.query(x).view(batch, time, self.n_head, self.head_dim).transpose(1, 2)
        k = self.key(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch, time, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k = self._repeat_kv(k)   # share each KV head across its group of Q heads
        v = self._repeat_kv(v)

        if self.fused:
            # Same maths as below, but PyTorch picks one ready-made kernel that
            # need not keep the [time, time] matrices for backward. (On a CPU
            # with dropout > 0 it falls back to the long way: no saving.)
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout.p if self.training else 0.0)
            out = out.transpose(1, 2).reshape(batch, time, self.n_head * self.head_dim)
            return self.proj(out)

        scores = q @ k.transpose(-2, -1) * (1.0 / math.sqrt(self.head_dim))
        scores = scores.masked_fill(self.tril[:time, :time] == 0, float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        out = weights @ v                              # [batch, n_head, time, head_dim]
        out = out.transpose(1, 2).reshape(batch, time, self.n_head * self.head_dim)
        return self.proj(out)                          # [batch, time, n_embd]


def kv_cache_bytes(n_kv_heads, head_dim, n_layers, seq_len, bytes_per_number=2):
    """Memory for one sequence's KV cache, in bytes. The '2' = K and V."""
    return 2 * n_kv_heads * head_dim * n_layers * seq_len * bytes_per_number


if __name__ == "__main__":
    # Tiny demo: n_embd 24, 6 heads -> head_dim 4. Compare MHA vs GQA vs MQA.
    torch.manual_seed(0)
    x = torch.randn(2, 5, 24)
    for kv_heads, name in [(6, "MHA"), (2, "GQA"), (1, "MQA")]:
        attn = MultiHeadAttention(n_embd=24, n_head=6, block_size=5, n_kv_heads=kv_heads)
        out = attn(x)
        cache = kv_cache_bytes(kv_heads, 4, n_layers=2, seq_len=256)
        print(f"{name}: n_kv_heads={kv_heads}, out shape {tuple(out.shape)}, "
              f"KV cache (2 layers, 256 tokens, fp16) = {cache:,} bytes")
    print("\nSame output shape, smaller cache — that is the whole GQA/MQA trade.")
