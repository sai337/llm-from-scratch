# Context for Review — LLM From Scratch Template

> This document is written so it can be shared as-is with Claude or ChatGPT to review the work in this project. It contains only project-relevant context. No personal, family, immigration, financial, or compensation details are included.

## Who I am (professionally)

I am Sai, a Senior AI/ML Architect based in Denver. Before moving into AI/ML architecture, I spent about 8 years as a DevOps engineer. I built CI/CD pipelines end to end: git clone → build (Maven) → unit tests → quality checks (SonarQube) → Docker image build → push to Artifactory → vulnerability scan → deploy if the gates pass.

## How I learn

- From absolute zero, in plain everyday language. No assumed knowledge.
- Granular: every concept explained as WHAT / WHY / HOW DEEP / WHERE TO STOP / EXAMPLE.
- One rung at a time — confirm each step clicks before stacking the next.
- I want the same granular, stage-by-stage treatment for the LLM build that I used for CI/CD: one tool or stage at each step, nothing skipped.

## What I have already done

- **November 23, 2026 starter:** embeddings and attention, in a small script (`tiny_attention.py`). That is my current working knowledge: I understand what an embedding is and what attention does at a basic level.
- **December 27, 2026:** I worked through a chapter-by-chapter guide (30 chapters) of Andrej Karpathy's video "Let's build GPT: from scratch, in code, spelled out" (published January 17, 2023, 1:56:39, https://www.youtube.com/watch?v=kCc8FmEb1nY), plus a one-page cheat sheet. That guide paraphrased the video; it did not reproduce the transcript.

## What this project is

A reusable template project for building, troubleshooting, and training a small language model from scratch, including training loss and finetuning. The structure:

- `config.yaml` — default Karpathy tiny GPT (block 256, batch 64, n_embd 384, n_head 6, n_layer 6, dropout 0.2, lr 3e-4, max_iters 5000); a tiny smoke config (n_layer 2, n_embd 64, 20 steps).
- `data/input.txt` — Tiny Shakespeare, ~1 MB, 1,115,394 characters, 65 unique characters, plain text, character-level tokenization.
- `src/01_tokenizer.py` through `src/14_kernel_exercises.py` (11 = maths by hand, 12 = BPE, 13–14 = GPU kernels), plus `train_gpt.py` with `--tiny` and `--night`.
- `requirements.txt` — torch and numpy, CPU works (`warp-lang` is optional, for 13–14).
- Docs: `README.md` (full guide), `VIDEO.md` (video reference), `TROUBLESHOOTING.md`, `RUNBOOK.md`, `GPU-CORES-AND-KERNELS.md`, and this file.

The core claim the project is built on: essentially all decoder-only LLMs share the same pipeline template — tokenizer → embeddings → transformer blocks (attention + feed-forward + layernorm + residual) → lm_head → loss → optimizer loop → checkpoint → generate/eval → finetune → serve. What changes is the data, the tokenizer/vocabulary, the size config, and the training settings — the same way a CI/CD pipeline stays the same while the git URL, app code, and image name change. The README maps each LLM stage to a CI/CD stage and also states where the analogy breaks (training is not deterministic, loss is a signal not a pass/fail gate, data quality changes the model itself).

## My goal

To be able to explain, build, troubleshoot, and train any LLM from scratch — and to reuse this template tomorrow by changing only the data (and the size config): same pipeline, different source.

## What I want reviewed

Please review the work in this project and tell me, honestly and specifically:

1. **Correctness** — Are the explanations in `README.md` accurate? In particular: the embedding explanation (how embeddings are stored, why they change every training step), the attention / multi-head / KV-head section (MHA vs GQA vs MQA, the KV-cache formula `2 × KV_heads × head_dim × bytes`, `head_dim = n_embd // n_head`, 384/6 = 64), the cross-entropy loss worked example (including the ln(65) ≈ 4.17 random-guessing baseline), and the CI/CD analogy table. Flag anything wrong, misleading, or oversimplified in a way that would hurt a beginner.
2. **Completeness** — Is anything essential to "build, troubleshoot, and train an LLM from scratch" missing from the docs or the planned file structure? What would a beginner hit that is not covered?
3. **The template claim** — Is the claim "same pipeline, change only data and size config" actually true for decoder-only LLMs at the level this template operates? Where does it overreach?
4. **The troubleshooting guide** — Are the symptoms, causes, and fixes in `TROUBLESHOOTING.md` right, and is anything common missing?
5. **Beginner-friendliness** — Where does the explanation assume knowledge a true beginner would not have? Where is the language unnecessarily technical? Point at specific passages.
6. **The runbook** — Is the run order in `RUNBOOK.md` complete and in the right order? Is the "change data tomorrow" checklist sufficient, or is a step missing?

Please be direct: correct what is wrong, do not soften it, and give concrete fixes rather than general praise. If a section is good, say so briefly and move on.

## Constraints on the work being reviewed

- The docs paraphrase the Karpathy video's method; they do not reproduce its transcript and do not paste Karpathy's files verbatim. No video file is included (the video is copyrighted; the YouTube link is the canonical source).
- The intended audience is one person learning from zero, not a production team. Simplicity and correctness for learning matter more than production completeness.
