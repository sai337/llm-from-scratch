---
inclusion: always
---

# LLM From Scratch: how to work on this project

## What this is

A small GPT built from scratch in PyTorch, one file per stage, for one person learning how LLMs work. It trains on Tiny Shakespeare, one character at a time. `src/13` and `src/14` teach GPU kernels with NVIDIA Warp.

**The goal is that the owner understands it, not that the code gets finished.** A correct change the owner cannot explain is a failed step.

## The owner

Comes from DevOps and architecture. Explain from first principles, in plain words, one idea at a time. Compare with CI/CD when it truly fits, and say where the comparison breaks.

## The working loop (follow it for every step)

1. **Before:** say in 2 or 3 sentences what you will do, why, and what result you expect. Name the file and function to have open.
2. **Do one step only.** One stage or one small change. Aim for under 60 changed lines. Never bundle two ideas in one change.
3. **Run it** and show the real output. Never state a number you did not just measure. If it differs from the table below, say so and find out why before going on.
4. **Review card:** end with exactly this, then **stop and wait**:
   - **What changed:** file and lines, or "nothing, we only ran it"
   - **Read this:** the 5 to 20 lines that matter most
   - **Why it works:** plain words, one small example with real numbers or shapes
   - **Break it:** one small edit that makes it fail, and the symptom to expect
   - **Your question:** one question an interviewer or architect would ask
5. **After the owner answers:** say plainly what was right and what was missing. If the core idea is wrong, explain it another way and ask again. Then add one entry to `LEARNING-LOG.md`, using the template inside it and the owner's own words.
6. **Save the progress:** update the step's row and the "Now" line in `PROGRESS.md`, then commit and push (rules below).
7. Go to the next step only when the owner says so.

## Starting a session

1. `git pull --ff-only`
2. Read `REVIEW-NOTES.md`. Fix `open` items first, one at a time, using the same working loop. Mark them `fixed`, never `closed`.
3. Read `PROGRESS.md` and continue from "Now". Tell the owner in two lines where we are.

If a session ends in the middle of a step, set its status to `doing`, write what is left under "Blocked by", and push. Unpushed work cannot be reviewed.

## Git rules

- **This repo is public. Anyone can read every commit, forever, even after a later commit deletes the text.**
- The owner has approved committing and pushing to `main` of this repo after each finished step. Anything else (new branches, other repos) needs a yes first.
- Before the first push, `git config core.hooksPath` must say `.githooks` and `~/.private-words` must exist. If not, stop and ask the owner to set them up. Never print that file, copy it into the repo, or skip the check with `--no-verify`.
- One commit per step, starting with its ID: `A1: tokenizer check, 65 characters`. Fixes from the review: `Fix review 3: ...`.
- Before the first commit, run `git config user.name` and `git config user.email`. They must be the owner's personal GitHub identity, never a work address. If not, stop and ask.
- No co-author lines and no mention of AI tools in commit messages.
- Before each push, read `git status` and the diff. No models, keys, passwords, company names, colleagues' names, internal data, or paths that show the computer's user name. If the owner's answer in `LEARNING-LOG.md` mentions work, replace it with "a company" and show them the new wording.
- Never force push, and never rewrite pushed history. If a push is rejected, pull first; if that conflicts, stop and ask.

## Never do these

- **Do not write the answers in `src/14_kernel_exercises.py`,** and do not quote the solutions at the end of `GPU-CORES-AND-KERNELS.md`. Its three FAIL lines are correct until the owner writes the kernels. Give one hint at a time.
- **Do not run plain `python train_gpt.py` on a CPU.** It takes about 13 hours and ran out of memory on an 8 GB machine. Use `--tiny` or `--night`.
- Do not swap the hand-written attention, training loop or tokenizer for a library, and do not shorten the teaching comments. They are long on purpose.
- Do not add dependencies beyond `torch`, `numpy` and the optional `warp-lang` without asking.
- Do not use paid cloud or GPU time without asking.
- Do not put company names, internal data, endpoints, keys or passwords anywhere in this project.
- Do not write a result in `PROGRESS.md` that was not measured on this machine in this step. The "Expected" column is not a result.

## Plan

The step IDs (A0 to D4) and their status are in `PROGRESS.md`.

**Stage A: run it and understand it.** Follow `RUNBOOK.md` steps 0 to 6 (A0 to A6), 7a (A7) and 8 (A8), one step per review card.

**Stage B: GPU kernels.** Open `visuals/gpu-kernel-visual.html`, read `GPU-CORES-AND-KERNELS.md`, run `src/13`, then coach the owner through `src/14`.

**Stage C: experiments.** Before each run, ask the owner to predict the result. Change one setting, run `--night`, compare, then change it back before committing.

- C1 to C5: change the value under `night:` as listed in `PROGRESS.md`
- C6, BPE: run `python src/12_bpe_tokenizer.py --vocab-size 1000`, set `vocab_type: bpe`

**Stage D: build what is missing.** Agree a short design before writing code.

1. Automated tests for the checks in this file: tensor shapes, no peeking at future tokens, fused attention equals manual, checkpoint save and load
2. Resume training from a checkpoint. It must also restore the step number and the best validation loss.
3. KV cache in `src/09_generate.py`. With temperature 0 it must give exactly the same text as the version without a cache.
4. Run `src/13` on a real NVIDIA GPU. This has never been done.

## Commands and expected results

Run from the project root. Use `python3` if `python` is not found.

| Command | Expected |
|---|---|
| `pip install -r requirements.txt` | torch and numpy |
| `python src/01_tokenizer.py` to `src/12_bpe_tokenizer.py` | Each runs alone and prints a small demo |
| `python train_gpt.py --tiny` | Train loss 4.26 to 3.28, best validation loss 3.32, seconds |
| `python train_gpt.py --night` | 816,705 parameters, best validation loss 1.63, about 4 minutes on 2 CPU cores |
| `--night` with `n_kv_heads: 2` | 751,169 parameters, best validation loss 1.64 |
| `--night` with BPE, 1,000 tokens | Best validation loss 4.04 near step 2,250, then it gets worse (overfitting) |
| `python src/09_generate.py --prompt "ROMEO:"` | Shakespeare-style lines with some invented words |
| `pip install warp-lang`, then `python src/13_gpu_kernels.py` | Six PASS lines |

These were measured on a CPU. Another PyTorch version or a GPU can shift the losses slightly. For the training runs, treat a gap above 0.05 as something to explain.

**Never run yet:** Apple GPU (training picks it automatically on Apple Silicon), NVIDIA GPU, and the full 10.8M-parameter model. Its 1.48 target is not confirmed here.

After changing anything in `src/01` to `src/10` or `train_gpt.py`, run the changed file, `--tiny`, and `src/13`.

## Things that look wrong but are not

- Files load each other with `importlib` because Python cannot import names that start with a digit.
- The "step 0" loss is printed after the first update. An untouched model scores about 4.35. Pure guessing is ln(65) = 4.17.
- BPE loss is higher than character loss because it guesses among 1,000 pieces, not 65. Never compare the two directly.
- `fused_attention: 1` saves no memory on a CPU when dropout is above 0.
- `warp` means two things: 32 GPU threads that step together, and NVIDIA's Python package.
- `lm_head` is not tied to the embedding table here. GPT-2 does tie them.

## Easy to damage

- Every training run overwrites `checkpoints/model.pt`. Copy it first if it matters.
- `src/12_bpe_tokenizer.py` overwrites `data/bpe_vocab.json`.
- `config.yaml` is read by a tiny hand-written parser: `key: value` lines and one level of nesting only. No lists or quotes.
- Keep a copy of `data/input.txt` before replacing it. For fine-tuning, use `--data` and leave that file alone.
- If a fact in the docs changes, search for it in every `.md` file, docstring and file in `visuals/`. The same numbers appear in several places.

## Where to look

Read only what the current step needs.

| Need | File |
|---|---|
| Where we are | `PROGRESS.md` |
| What the review found | `REVIEW-NOTES.md` |
| Order of steps and expected output | `RUNBOOK.md` |
| Something failed | `TROUBLESHOOTING.md` |
| Full explanations | `README.md`, `LAYERS-AND-PYTORCH-DEEP-DIVE.md` |
| GPU cores and kernels | `GPU-CORES-AND-KERNELS.md` |
| Matching part of the Karpathy video | `VIDEO.md` |
| All settings | `config.yaml` |
| What was already fixed | `CHANGES.md` |
