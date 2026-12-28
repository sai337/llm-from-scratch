# Runbook — LLM From Scratch Template

The exact order to run this project, what you should see at each step, and the checklist for training on different data tomorrow.

## Before you start

- Python 3.10 or newer.
- `pip install -r requirements.txt` (torch and numpy; CPU works, GPU is used automatically if available).
- You are in the project root, `llm-from-scratch/`.

---

## Run order

### Step 0 — Look at the data

```bash
head -c 500 data/input.txt
wc -c data/input.txt
```

**Expected:** The first 500 characters of Shakespeare. File size about 1,115,394 bytes (~1 MB). If the file is empty or missing, nothing downstream will work — fix this first.

### Step 1 — Tokenizer check

```bash
python src/01_tokenizer.py
```

**Expected output:**
- Vocabulary size: **65** unique characters.
- The list of characters (letters, punctuation, spaces, newlines).
- A round-trip test: encode a short string (e.g. `"To be, or not to be"`), decode it back, and confirm you get the exact same string.

**If this fails:** the data file is unreadable or empty. See `TROUBLESHOOTING.md`, "tokenizer mismatch."

### Step 2 — Embeddings check

```bash
python src/02_embeddings.py
```

**Expected output:**
- Demo-sized tables: token **[65, 8]**, position **[4, 8]**. (In the real model: [65, 384] and [256, 384].)
- The first row is random: values mostly between -2 and 2, no pattern.

### Step 3 — Data loader check

```bash
python src/03_data_loader.py
```

**Expected output:**
- One printed batch: input chunk and target chunk side by side.
- The target is the input shifted left by exactly one character.
- Demo shapes: input `(2, 8)`, target `(2, 8)`. (Real training: `[64, 256]`.)
- Train/val split: 1,003,854 / 111,540 characters.

**If the target is not shifted by one, stop here.** Everything downstream trains on the wrong task. See `TROUBLESHOOTING.md`, the two "loss" rows about targets.

### Step 4 — Attention check

```bash
python src/04_attention.py
python src/05_multihead_and_kv.py
```

**Expected output:**
- A single attention head runs on a small test input and produces an output of the same shape as its input.
- Multi-head demo: MHA, GQA and MQA give the same output shape, with a smaller KV cache each time.

### Step 5 — Block and model check

```bash
python src/06_block.py
python src/07_model.py
```

**Expected output:**
- One transformer block runs and preserves the input shape.
- The demo model prints 29,761 parameters. (Default config: 10,788,929.)
- Logits of shape `(2, 8, 65)` — batch, block, vocabulary.

### Step 6 — Smoke test: train for 20 steps

```bash
python train_gpt.py --tiny
```

**Expected output:**
- Uses the tiny config (n_layer 2, n_embd 64, 20 steps).
- Loss goes from about **4.26** to about **3.28**. (Pure guessing is 4.17. An untouched model scores 4.28–4.40, because random weights guess unevenly. The "step 0" line is printed after one update, so it is already a little lower.)
- Finishes in under a minute on CPU.
- Saves a checkpoint to `checkpoints/model.pt`.

**If this fails, do not run the full training.** Fix it here, where each run costs seconds. See `TROUBLESHOOTING.md`.

### Step 7a — One-evening training on a CPU

```bash
python train_gpt.py --night
```

**Measured on a 2-core CPU:** 816,705 parameters, 3,000 steps, 4 min 17 s. Validation loss 3.90 → 2.20 (step 250) → 1.85 (step 1,000) → **1.63** (end).

### Step 7b — Full training: 5,000 steps (use a GPU)

```bash
python train_gpt.py
```

**Expected output:**
- Train and validation loss printed every 500 steps (`eval_interval`).
- Training loss falls steadily: ~4.2 → ~3 → ~2 → ~1.5.
- Final validation loss around **1.48**.
- Best checkpoint saved to `checkpoints/model.pt` (the checkpoint from the best validation loss, not necessarily the last step).
- Time: use a GPU. On a 2-core CPU one step took 9.3 seconds, so 5,000 steps is about 13 hours before evaluation, and it was killed for lack of memory on an 8 GB machine. `batch_size: 32` fits (4 GB, 3.7 s per step) but is still 5+ hours.

**What to watch while it runs:** the first two printed lines tell you almost everything. Loss dropping fast = healthy. Loss flat at ~4.2 = structural bug, stop and check step 3. Loss NaN = learning rate or data problem, stop immediately.

### Step 7c — See what the GPU does (optional, no GPU needed)

```bash
pip install warp-lang
python src/13_gpu_kernels.py
python src/13_gpu_kernels.py --profile
python src/14_kernel_exercises.py
```

**Expected:** six PASS lines from step 13. Step 14 says FAIL three times until you write the kernels. Guide: `GPU-CORES-AND-KERNELS.md`.

### Step 8 — Generate text

```bash
python src/09_generate.py --prompt "ROMEO:" --max_new_tokens 500
```

**Expected output:**
- ~500 characters of Shakespeare-like text: recognisable words, sentence shapes, characters speaking in turns. Invented words and imperfect grammar are normal — the model learned the pattern, not the text.
- If the output is one repeated character, see `TROUBLESHOOTING.md`, "generation repeats one character."

### Step 9 — Finetune (optional)

```bash
python src/10_finetune.py --checkpoint checkpoints/model.pt --data my_text.txt --lr 1e-4 --max_iters 500
```

**Expected output:**
- Loads the saved model, trains for 500 steps at the lower learning rate.
- Characters the model never saw stop the run with a list. Clean the text, or add `--drop_unknown`.
- Loss starts well below 4.17 when the new text resembles the old, then falls further.
- Saves a new checkpoint, e.g. `checkpoints/model_finetuned.pt`.

---

## The "change data tomorrow" checklist

Use this every time you point the template at new data. Same pipeline, different source.

- [ ] **1. Replace the data.** Overwrite `data/input.txt` with your own plain text (UTF-8, `.txt`). Keep a copy of the old file if you want to go back.
- [ ] **2. Re-run the tokenizer check.** `python src/01_tokenizer.py`. Write down the new vocabulary size — it will almost certainly not be 65. Check the character list for surprises (tabs, unusual punctuation, non-English characters).
- [ ] **3. Update `config.yaml` if needed.** The vocabulary size is picked up automatically from the data, but check `block_size` still makes sense: if your text has very long lines or structure, a larger block (512) may help; if it is short fragments, a smaller one (128) may be enough. Change the size settings (`n_layer`, `n_embd`) only if you want a bigger or smaller model.
- [ ] **4. Re-run the smoke test.** (First copy `checkpoints/model.pt` somewhere safe: every run overwrites it.) `python train_gpt.py --tiny`. Confirm loss falls from its new starting point (ln of the new vocabulary size — e.g. ln(80) ≈ 4.38 for 80 characters). If the tiny run works, the pipeline works on your data.
- [ ] **5. Train.** `python train_gpt.py --night` on a CPU, `python train_gpt.py` on a GPU.
- [ ] **6. Eval.** Check the final validation loss and compare it with the previous run. A higher loss on a new dataset does not mean a worse model — different data has a different difficulty. Compare against the random baseline for the new vocabulary (ln of vocab size), not against the Shakespeare number.
- [ ] **7. Generate.** `python src/09_generate.py --prompt "..."` with a prompt from your new data. Read the output. Does it sound like your data? If yes, the swap worked.
- [ ] **8. Save the checkpoint with a clear name.** `checkpoints/model_<data>_<date>.pt` — e.g. `checkpoints/model_notes_2026-12-27.pt`. A checkpoint without a name for its data is a checkpoint you cannot identify later.

## One-line version

```
replace data/input.txt → tokenizer check → --tiny smoke test → train → eval → generate → name the checkpoint
```
