# Progress

The one place that says where we are. Kiro updates it at the end of every step, in the same commit as the work.

**Now:** A0
**Blocked by:** nothing

Status words: `todo`, `doing`, `done`, `redo` (the review found a problem).
A step is `done` only when it ran, the result is written here, and the owner answered the question in `LEARNING-LOG.md`.

## Stage A: run it and understand it

| ID | Step | Expected | Status | Measured | Date |
|---|---|---|---|---|---|
| A0 | Look at the data | 1,115,394 characters | todo | | |
| A1 | Tokenizer | 65 characters; "To be" = 32, 53, 1, 40, 43 | todo | | |
| A2 | Embeddings | Demo tables [65, 8] and [4, 8] | todo | | |
| A3 | Data loader | 1,003,854 train / 111,540 validation characters | todo | | |
| A4 | Attention | MHA, GQA and MQA give the same output shape | todo | | |
| A5 | Block and model | Demo model 29,761 parameters | todo | | |
| A6 | Smoke test, `--tiny` | Best validation loss 3.32 | todo | | |
| A7 | Evening run, `--night` | Best validation loss 1.63 | todo | | |
| A8 | Generate text | Shakespeare-style lines | todo | | |

## Stage B: GPU kernels

| ID | Step | Expected | Status | Measured | Date |
|---|---|---|---|---|---|
| B1 | Visual, then guide sections 1 to 3 | Can explain thread, warp, SM | todo | | |
| B2 | Run `src/13` | Six PASS lines | todo | | |
| B3 | Write kernel 1: residual | FAIL becomes PASS | todo | | |
| B4 | Write kernel 2: layernorm | FAIL becomes PASS | todo | | |
| B5 | Write kernel 3: embedding | FAIL becomes PASS | todo | | |

## Stage C: experiments (predict first, then run `--night`)

Compare with the normal `--night` result, 1.63.

| ID | Change | My prediction | Status | Measured | Date |
|---|---|---|---|---|---|
| C1 | `n_kv_heads: 2` | | todo | | |
| C2 | `learning_rate: 0.01` | | todo | | |
| C3 | `learning_rate: 0.0001` | | todo | | |
| C4 | `dropout: 0.2` | | todo | | |
| C5 | `block_size: 32` | | todo | | |
| C6 | BPE, 1,000 tokens | | todo | | |

## Stage D: build what is missing

| ID | Build | Proof it works | Status | Measured | Date |
|---|---|---|---|---|---|
| D1 | Automated tests | All pass, and each one fails when its code is broken on purpose | todo | | |
| D2 | Resume training | Step number and best validation loss carry on | todo | | |
| D3 | KV cache in generation | Same text as without it at temperature 0, and faster | todo | | |
| D4 | `src/13` on an NVIDIA GPU | First line says `device: cuda:0`, six PASS lines | todo | | |
