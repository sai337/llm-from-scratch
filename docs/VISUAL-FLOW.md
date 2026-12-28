# Visual flow — the whole LLM, on one page

Open `../visuals/llm-end-to-end-flow.svg` in any browser. It is a real,
rendered diagram, not just text: 10 boxes, top to bottom, with the
CI/CD equivalent of each stage in the right-hand lane, a red dashed
arrow for backprop (gradients flow backwards), and a green dashed
arrow for generation (feed the output back in).

The same diagram, as Mermaid, so you can copy it into any notes tool:

```mermaid
flowchart TD
    A["1. TEXT — Tiny Shakespeare<br/>1,115,394 chars, ~1 MB"] --> B["2. TOKENIZER<br/>stoi / itos, 65 chars, 1 char = 1 token"]
    B --> C["3. EMBEDDINGS<br/>Token 65x384 + Position 256x384"]
    C --> D["4. TRANSFORMER BLOCK × 6<br/>Norm → Attention (6 heads x 64) → Add → Norm → Feed-Forward → Add"]
    D --> E["5. FINAL LAYERNORM + lm_head<br/>384 → 65 logits"]
    E --> F["6. SOFTMAX / CROSS-ENTROPY LOSS<br/>start ~4.35 → target ~1.48"]
    F --> P["7. BACKPROPAGATION<br/>chain rule: dL/dW for every weight"]
    P -.->|"gradients flow backwards"| D
    P -.-> C
    P --> G["8. ADAMW OPTIMIZER<br/>W = W − lr × grad, lr 3e-4, 5,000 steps"]
    G --> H["9. CHECKPOINT<br/>checkpoints/model.pt, ~10M params"]
    H --> I["10. GENERATE<br/>sample next token, feed it back in"]
    I -.-> B
```

## Walkthrough — one box at a time

**1. Text.** The raw material. Tiny Shakespeare, `data/input.txt`,
1,115,394 characters, about 1 MB, plain text. CI/CD: `git clone` —
fetch the source. If you change the data tomorrow, you change this
box only, and everything downstream re-runs on the new text.

**2. Tokenizer.** `stoi` / `itos`, in `src/01_tokenizer.py`. Every
unique character gets a number; 65 characters here, so the vocabulary
is 65. Text goes in, numbers come out. CI/CD: Maven build — turn
source into something the machine can work with. No learning happens
here; it is a lookup table. Change the data and the vocabulary
rebuilds itself — but the embedding table changes size, so you must
retrain from scratch.

**3. Embeddings.** Two tables, added together. Token embedding,
65 × 384: token 10 looks up row 10, a list of 384 numbers.
Position embedding, 256 × 384: position 5 looks up row 5, so the
model knows order — without it, "cat sat" and "sat cat" would look
the same. CI/CD: compile / link — numbers become vectors that carry
meaning. This is the first learned thing in the pipeline, and the
vectors change a little on every learning loop.

**4. Transformer Block × 6.** The same block, stacked 6 times.
Inside one block, in order: multi-head attention (6 heads of 64,
tokens look at earlier tokens), with a layernorm BEFORE it and a residual add after it (pre-norm),
then feed-forward (384 → 1536 → 384, ReLU in the middle, the per-token
thinking), again with layernorm before and residual after. CI/CD: the build steps, in order.
Each copy of the block has its own weights, so block 1 learns
different patterns from block 6 — early blocks learn local letter
patterns, later blocks learn longer relationships. That is emergent,
not assigned: there is no separate "reasoning layer".

**5. Final LayerNorm + lm_head.** One more layernorm, then a linear
layer — a matmul — from 384 numbers to 65 scores (logits), one per
possible next character. CI/CD: package the output.

**6. Softmax / cross-entropy loss.** Softmax turns the 65 scores into
probabilities that add up to 1. The loss is −log(probability of the
true next token): 90% confident and right gives 0.11; 1% confident
gives 4.6. Pure guessing scores ln(65) = 4.17; this model starts near 4.35; the full model aims for about 1.48.
CI/CD: unit tests — run it on text it never trained on and measure
how wrong it is. Worked by hand in `src/11_maths_from_scratch.py`.

**7. Backprop — the red dashed arrow.** The loss does not just say
"wrong". The chain rule works backwards through every layer and
tells each weight exactly how much it contributed to the error.
That is `loss.backward()` in PyTorch, and it is worked out by hand
with real numbers in `src/11_maths_from_scratch.py` (one layer,
loss 0.64 → 0.0256 in a single update). CI/CD: a failed test that
tells you *which line* broke, not just that the build failed.

**8. AdamW optimizer.** Plain version: `W = W − lr × grad`. AdamW also
adapts the step per weight and adds weight decay; learning rate 3e-4,
weight decay 0.01, gradient clipping at 1.0. One step per batch.
CI/CD: apply the fix — update every weight by the amount backprop
said to.

**9. Checkpoint.** Save the weights to `checkpoints/model.pt`.
That file *is* the built artifact: ~10 million numbers, frozen at
a moment in time. CI/CD: Docker build + Artifactory — a versioned
artifact you can pull back.

**10. Generate.** Load the checkpoint, give it a starting character,
sample the next token from the probabilities, write it down, feed
it back in, repeat. That is the green dashed arrow looping back to
the top. CI/CD: deploy — inference serving. Generation is the model
running in production.

## Is this sequence like a CI/CD pipeline?

Yes — same stages in the same order every time, each stage has one
job and one tool, and the output of one stage is the input of the
next, exactly like git clone → Maven build → tests → SonarQube →
Docker → Artifactory → scan → deploy.

Where it differs, and this matters when you troubleshoot:

1. **Training is iterative.** The loop runs 5,000 times; a CI/CD
   pipeline runs once per commit. One step = one batch: forward →
   loss → backprop → update. Repeat.
2. **Loss is a signal, not a pass/fail gate.** A unit test passes
   or fails. Loss falls gradually — 4.35, then 3.2, then 2.1, then
   1.5. There is no green/red moment; you judge "good enough" by
   watching the trend and reading the generated text.
3. **Data changes the model itself, not just the artifact.** In
   CI/CD, bad source makes a bad build but the build process is
   unchanged. In LLM training, bad data makes a bad model — the
   weights themselves absorb the data's flaws. Data is not an input
   to the pipeline; it is half the product.

Also in the pipeline, for completeness: finetuning is a hotfix /
patch release (`src/10_finetune.py`), and a safety eval is a
vulnerability scan (not built in this project).

## How to use this diagram

- **Before you run anything:** trace the forward arrows with your
  finger, top to bottom, and say each stage's one job out loud.
- **While you watch the Karpathy video:** the video's chapters map
  onto this diagram — chapters 2–4 are boxes 1–2, chapters 5–7 are
  boxes 3 and 6–8 (on a simpler model), and chapters 8–26 are boxes
  3–5. Chapter 28 (nanoGPT) shows it all together.
- **When something breaks:** find the box where the numbers look
  wrong (loss not falling? look at box 6 and 7; shapes mismatching?
  look at box 4, the matmul shapes), then open the matching
  `src/NN_*.py` file for that stage.
