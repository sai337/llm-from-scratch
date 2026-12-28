# Video Reference — "Let's build GPT: from scratch, in code, spelled out"

## The video

- **Title:** Let's build GPT: from scratch, in code, spelled out
- **Channel:** Andrej Karpathy
- **Published:** January 17, 2023
- **Length:** 1:56:39
- **Link:** https://www.youtube.com/watch?v=kCc8FmEb1nY

This is the video this project is built on. The code in `src/` reproduces its method in a reorganised, template form — one file per pipeline stage, driven by `config.yaml` — so the same pipeline can be reused on different data. The explanation in `README.md` is written from scratch in plain language; it paraphrases the method and does not reproduce the video's transcript.

## Why there is no video file in this project

There is deliberately **no downloaded copy of the video** in this repository, for three plain reasons:

1. **The video is copyrighted.** It belongs to Andrej Karpathy. Downloading and redistributing it would be copying someone else's work without permission.
2. **It is ~2 hours long.** A video file is a heavy, unwieldy thing to store in a code template. It does not belong in a repository.
3. **The link is the canonical source.** YouTube is where the video lives, where it is updated, and where the author gets credit. The link above is the source of truth — if the video ever changes, the link still points at the current version.

Everything you need from the video is either in this project's code (the method, re-implemented) or in `README.md` (the explanation, paraphrased). Watch the video to learn; use this project to build.

## Chapter list (30 chapters)

| # | Timestamp | Chapter |
|---|-----------|---------|
| 1 | 0:00 | intro: ChatGPT, Transformers, nanoGPT, Shakespeare |
| 2 | 7:52 | reading and exploring the data |
| 3 | 9:28 | tokenization, train/val split |
| 4 | 14:27 | data loader: batches of chunks of data |
| 5 | 22:11 | simplest baseline: bigram language model, loss, generation |
| 6 | 34:53 | training the bigram model |
| 7 | 38:00 | port our code to a script |
| 8 | 42:13 | version 1: averaging past context with for loops |
| 9 | 47:11 | the trick: matrix multiply as weighted aggregation |
| 10 | 51:54 | version 2: using matrix multiply |
| 11 | 54:42 | version 3: adding softmax |
| 12 | 58:26 | minor code cleanup |
| 13 | 1:00:18 | positional encoding |
| 14 | 1:02:00 | the crux: version 4, self-attention |
| 15 | 1:11:38 | note 1: attention as communication |
| 16 | 1:12:46 | note 2: attention has no notion of space |
| 17 | 1:13:40 | note 3: no communication across the batch dimension |
| 18 | 1:14:14 | note 4: encoder blocks vs decoder blocks |
| 19 | 1:15:39 | note 5: attention vs self-attention vs cross-attention |
| 20 | 1:16:56 | note 6: scaled attention, why divide by sqrt(head_size) |
| 21 | 1:19:11 | inserting one self-attention block into the network |
| 22 | 1:21:59 | multi-headed self-attention |
| 23 | 1:24:25 | feedforward layers of the transformer block |
| 24 | 1:26:48 | residual connections |
| 25 | 1:32:51 | layernorm |
| 26 | 1:37:49 | scaling up the model, adding dropout |
| 27 | 1:42:39 | encoder vs decoder vs both |
| 28 | 1:46:22 | quick walkthrough of nanoGPT |
| 29 | 1:48:53 | back to ChatGPT: pretraining vs finetuning, RLHF |
| 30 | 1:54:32 | conclusions |

Titles checked against the video description and lightly shortened.

## How the chapters map to this project

| Video chapters | Project files |
|---|---|
| 2–3 (data, tokenization) | `data/input.txt`, `src/01_tokenizer.py` |
| 4 (data loader) | `src/03_data_loader.py` |
| 5–7 (bigram baseline, loss, training loop) | `src/08_train.py`; the bigram is what you get without attention |
| 8–12, 14–20 (attention, step by step) | `src/04_attention.py` |
| 13 (positional encoding) | `src/02_embeddings.py` |
| 21–22 (one head, then many) | `src/05_multihead_and_kv.py` |
| 23–25 (feed-forward, residual, layernorm) | `src/06_block.py` |
| 26 (scaling up, dropout) | `src/07_model.py`, `config.yaml` |
| 28 (nanoGPT walkthrough) | `train_gpt.py` |
| 29 (pretraining vs finetuning, RLHF) | `src/10_finetune.py` covers finetuning only |
| Not in this video | KV heads (GQA/MQA), BPE training, GPU kernels: `src/05`, `src/12`, `src/13` |

## Suggested watch order

- **Tonight, if you only have 20 minutes:** 1:02:00 to 1:19:11 (chapters 14–20). It is the heart of the whole video. Keep `src/04_attention.py` open beside it.
- **First full pass:** chapters 1–26, in order.
- **Second pass:** chapters 28–29, after your first `--night` run.
