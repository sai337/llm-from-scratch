# Build an LLM From Scratch — A Reusable Template

## The short answer, up front

**Yes. Essentially every decoder-only LLM — GPT-2, GPT-3, Llama, Gemma, the model in the Karpathy video — is built from the same pipeline template.**

The template is:

```
tokenizer → embeddings → transformer blocks
(attention + feed-forward + layernorm + residual)
→ lm_head → loss → optimizer loop → checkpoint
→ generate / eval → finetune → serve
```

What changes from one model to the next is **not the pipeline**. It is:

1. **The data** (Shakespeare today, your own text tomorrow)
2. **The tokenizer / vocabulary** (which characters or word-pieces the model knows)
3. **The size config** — `n_layer`, `n_head`, `n_embd`, `block_size`
4. **The training settings** — learning rate, number of steps, batch size

That is exactly like the CI/CD pipeline you already know. Same stages, different inputs: different git URL, different app code, different image name. The pipeline itself does not change.

This project is that template. Change only `config.yaml` and `data/input.txt` tomorrow, and the same pipeline trains a different model.

---

## Who this is for

You come from DevOps and have built CI/CD pipelines:

```
git clone → build (Maven) → unit tests → quality checks (SonarQube)
→ Docker image build → push to Artifactory → vulnerability scan
→ deploy if the gates pass
```

This guide explains the LLM build at that same granular, stage-by-stage level — one tool or stage at each step. No step is skipped, no step is assumed.

**Your starting point:** you already did the Nov 23 starter — embeddings and attention, in `tiny_attention.py`. You have also worked through the Karpathy "Let's build GPT" guide (30 chapters, Jan 17 2023, 1:56:39 — see `VIDEO.md`). This project is the next step: **build it, troubleshoot it, and train it yourself, end to end.**

**Your goal:** be able to explain, build, troubleshoot, and train any LLM from scratch — and reuse this template by swapping the data and the size.

**How to read this guide:** every major component gets the same five boxes:

- **WHAT** — what this thing is, in one plain sentence
- **WHY** — why it exists, what breaks without it
- **HOW DEEP** — how far you need to go to use it
- **WHERE TO STOP** — the line you do not need to cross yet
- **EXAMPLE** — a concrete, real-time example

Read one component, make sure it clicks, then move to the next. Do not stack a new rung on a shaky one.

---

## The one example that runs through everything

A language model does one job, over and over: **cover the next letter and guess it.**

Take the sentence:

```
To be, or not to be
```

Cover the last letter. The model sees `To be, or not to b` and must guess `e`. Then it sees `To be, or not to be` and guesses the next character, and so on. Every part of this project exists to make that one guess better.

That is the whole game. Training is just millions of rounds of "cover the next letter, guess, check how wrong you were, adjust." Generation is the same game played forward: guess one letter, write it down, guess the next.

Keep that image in your head for the entire guide. Every component below answers one question: *how does this help guess the next letter?*

---

## The CI/CD analogy — the full mapping

| # | CI/CD stage | LLM stage | What it does, in plain words |
|---|-------------|-----------|------------------------------|
| 1 | `git clone` — fetch the source code | **Download the data** | Fetch the raw text the model will learn from. Here: Tiny Shakespeare, `data/input.txt`, about 1 MB, 1,115,394 characters, 65 unique characters. |
| 2 | `build` (Maven) — turn source into something runnable | **Tokenize** | Turn text into integers. Computers only do arithmetic, so every character becomes a number. |
| 3 | Compile / link dependencies | **Embeddings** | Turn each integer into a list of numbers (a vector) that carries meaning. This is the model's first "understanding" of each character. |
| 4 | Build steps, in order | **Transformer blocks** | The repeated processing stages. Each block refines the vectors: attention looks at context, feed-forward thinks, layernorm steadies, residual keeps the original. Stack 6 of them. |
| 5 | Package the output | **`lm_head`** | Turn the final vectors back into a prediction: a score for every possible next character. |
| 6 | Unit tests | **Validation loss** | Run the model on text it has never trained on and measure how wrong it is. Like a test suite: it tells you whether the model actually learned or just memorised. |
| 7 | Quality gate (SonarQube) | **Eval / perplexity** | A quality score for the whole model. Perplexity is just loss translated into "how surprised is the model, on average." Lower is better. |
| 8 | Docker image build | **Checkpoint** | Save the model's weights to a file (`checkpoints/model.pt`). The checkpoint *is* the built artifact — the model, frozen at a moment in time. |
| 9 | Push to Artifactory | **Model registry** | Store the checkpoint somewhere versioned and retrievable, so a known-good model can always be pulled back. (Here: the `checkpoints/` folder. In production: a real registry.) |
| 10 | Vulnerability scan | **Safety eval** | Check the model for bad behaviour before it ships: does it repeat itself, leak training text, produce harmful output? A scan on the artifact, not on the source. |
| 11 | Deploy | **Inference serving** | Put the model behind an endpoint so something can ask it questions. Generation (`generate`) is the model running in production. |
| 12 | Hotfix / patch release | **Finetuning** | Take a trained model and train it a little more on new, specific data — without rebuilding from zero. |

### Where the analogy BREAKS — read this carefully

The analogy is a teaching tool, not a truth. Three places where it stops working:

1. **Training is not deterministic like a build.** Run Maven twice on the same code and you get the same jar. Change the random seed and you get a *different* model — different starting weights, batch order and dropout. This project fixes the seed (1337), so repeat runs on the same machine normally match; a GPU or another PyTorch version can still differ slightly.

2. **Loss is a signal, not a pass/fail gate.** A unit test passes or fails. Loss is a number that goes down gradually — 4.35, then 3.2, then 2.1, then 1.5. There is no green/red moment. You decide "good enough" by watching the trend and by reading the generated text. The gate is your judgement, informed by the numbers.

3. **Data quality changes the model itself, not just the artifact.** In CI/CD, bad source code makes a bad build, but the build *process* is unchanged. In LLM training, bad data makes a bad *model* — the weights themselves absorb the data's flaws, biases, and repetitions. You cannot fix a badly trained model by re-packaging it. Data is not an input to the pipeline; it is half the product.

---

## Project layout

```
llm-from-scratch/
├── README.md                  ← you are here
├── LAYERS-AND-PYTORCH-DEEP-DIVE.md ← 20 vs 5,000 steps, tokenizer changes, every component's role, how layers are built, where the neural network fits, PyTorch in detail
├── visuals/
│   ├── gpu-kernel-visual.html  ← watch a matmul kernel run, warp by warp — open it in a browser
│   └── llm-end-to-end-flow.svg ← the whole pipeline as one rendered diagram — open it in a browser
├── docs/
│   └── VISUAL-FLOW.md         ← the same diagram as Mermaid + a stage-by-stage walkthrough + is this like a CI/CD pipeline?
├── GPU-CORES-AND-KERNELS.md   ← what a GPU core and a kernel are, and which kernels run your model
├── VIDEO.md                   ← the Karpathy video, chapter by chapter
├── .kiro/steering/project.md  ← rules, plan and expected results for the Kiro coding agent (hidden folder)
├── .githooks/pre-push         ← stops a push that contains private words or keys
├── PROGRESS.md                ← which step we are on, and what was measured
├── LEARNING-LOG.md            ← my own answers, one entry per step
├── REVIEW-NOTES.md            ← what the review found, and what is still open
├── CONTEXT-FOR-REVIEW.md      ← share this with Claude / ChatGPT for a review
├── TROUBLESHOOTING.md         ← symptom → cause → check → fix
├── RUNBOOK.md                 ← step-by-step run order + "change data tomorrow" checklist
├── config.yaml                ← the ONLY file you change to resize the model
├── requirements.txt           ← torch and numpy. CPU works.
├── data/
│   └── input.txt              ← Tiny Shakespeare (~1 MB). Swap this file to change the data.
├── checkpoints/               ← saved models land here
└── src/
    ├── 01_tokenizer.py        ← text ↔ integers
    ├── 02_embeddings.py       ← integers → vectors
    ├── 03_data_loader.py      ← batches of chunks
    ├── 04_attention.py        ← one attention head
    ├── 05_multihead_and_kv.py   ← many heads, KV heads
    ├── 06_block.py            ← attention + feed-forward + layernorm + residual
    ├── 07_model.py            ← the full GPT: blocks + lm_head
    ├── 08_train.py              ← loss + optimizer loop
    ├── 09_generate.py         ← sample text from a checkpoint
    ├── 10_finetune.py         ← keep training a saved model on new data
    ├── 11_maths_from_scratch.py ← matmul, softmax, backprop BY HAND — pure Python + NumPy, no PyTorch, no autograd
    ├── 12_bpe_tokenizer.py    ← BPE tokenizer trainer, pure Python stdlib — learns merges, saves data/bpe_vocab.json
    ├── 13_gpu_kernels.py      ← GPU kernels by hand: relu, matmul, softmax, attention. Runs without a GPU
    └── 14_kernel_exercises.py ← your turn: write three kernels, checked against PyTorch
└── train_gpt.py               ← runs the whole pipeline; --tiny for a 20-step smoke test
```

Start with the diagram: open `visuals/llm-end-to-end-flow.svg` in a browser and trace it top to bottom. For the full CI/CD-sequence answer — is this sequence like a CI/CD pipeline, and where does it differ — read `docs/VISUAL-FLOW.md`. For the maths under the hood, run `python src/11_maths_from_scratch.py` and watch every intermediate number print.

Each `src/NN_*.py` file is one pipeline stage, in order, and each one can be run on its own to see what it does. `train_gpt.py` wires them together. For the deeper questions — 20 vs 5,000 training steps, what you can change in the tokenizer, the role of every component, how layers are built and divided, where the neural network fits at each stage, and PyTorch in detail — read `LAYERS-AND-PYTORCH-DEEP-DIVE.md`.

---

## The configuration — the only knobs that matter

`config.yaml` holds three profiles. The default is the Karpathy tiny GPT (for a GPU), `night` is a one-evening CPU run, and `tiny` is a smoke test.

| Setting | Default (Karpathy tiny GPT) | Tiny (smoke test) | What it means |
|---|---|---|---|
| `block_size` | 256 | 64 | How many characters of context the model sees at once. Like the window it reads through. |
| `batch_size` | 64 | 32 | How many chunks it trains on in one step. |
| `n_embd` | 384 | 64 | How wide each character's vector is. Wider = more room for meaning, more compute. |
| `n_head` | 6 | 4 | How many attention heads run in parallel. |
| `n_layer` | 6 | 2 | How many transformer blocks are stacked. |
| `dropout` | 0.2 | 0.0 | How much random "forgetting" during training, to stop memorisation. |
| `learning_rate` | 3e-4 (0.0003) | 1e-3 (0.001) | How big each adjustment step is. Too big = chaos, too small = never learns. |
| `max_iters` | 5000 | 20 | How many training steps to run. |

Roughly 10 million parameters at the default size. Validation loss around **1.48** is what a good run reaches. The tiny profile exists for one job: prove the pipeline works in under a minute before you spend real time training.

---

## Component 1 — The tokenizer: text becomes integers

**WHAT:** A tokenizer turns text into a list of integers, and back again. It is a lookup table, nothing more.

**WHY:** A neural network can only do arithmetic on numbers. It cannot read the letter `T`. So before anything else, every character must become a number.

**HOW DEEP:** Understand the two dictionaries. That is the whole mechanism.

**WHERE TO STOP:** You do not need subword tokenizers (BPE, WordPiece) yet. Character-level is enough to learn the pipeline, and it is what this project uses by default.

**EXAMPLE:** Our data has 65 unique characters. The tokenizer builds two maps:

- `stoi` (string-to-integer): `{'T': 32, 'o': 53, ' ': 1, ...}` — each character gets a number from 0 to 64.
- `itos` (integer-to-string): the reverse — `{32: 'T', 53: 'o', 1: ' ', ...}`.

Encoding `"To be"`:

```
"T" → 32, "o" → 53, " " → 1, "b" → 40, "e" → 43
→ [32, 53, 1, 40, 43]
```

Decoding `[32, 53, 1, 40, 43]` gives `"To be"` back. The model trains on the numbers and we read the output through `itos`.

One detail that matters later: the vocabulary size (65 here) sets the size of the embedding table and of the final prediction layer. Change the data to something with more unique characters, and the vocabulary — and therefore the model — grows. That is why the tokenizer check is step one in the "change data tomorrow" checklist (`RUNBOOK.md`).

**File:** `src/01_tokenizer.py`

---

## Component 2 — Embeddings: integers become meaning

**WHAT:** An embedding is a list of numbers (a vector) that stands for one character. Every character in the vocabulary gets its own vector, stored in a table of shape `[vocab_size, n_embd]` — here `[65, 384]`. So the letter `T` is not the number 32 any more; it is 384 numbers.

**WHY:** A single number (32) carries no information about what `T` *means* or how it relates to other letters. A 384-number vector has room to carry that: after training, characters that behave similarly end up with similar vectors. The model learns that `a` and `e` are both vowels, that `.` ends things, that a capital letter often starts a word — not because anyone told it, but because similar vectors help it guess the next letter better.

**HOW DEEP:** Two facts. First, the embedding table is a matrix you can picture: 65 rows, 384 columns. Second, the table is **learned**.

**WHERE TO STOP:** You do not need to know how to read a 384-number vector by eye. Nobody can. You judge embeddings by what the model *does* with them, not by inspecting them.

**EXAMPLE — the question you already asked, answered directly:**

> *How are embeddings stored, and why do they change every learning loop?*

They are stored as a plain table of numbers — a matrix — inside the model, exactly like a spreadsheet with 65 rows and 384 columns. At the start, the table is filled with random numbers. Then, every training step:

1. The model looks up the vectors for the characters in the current batch.
2. It makes its guesses and measures how wrong it was (the loss).
3. Backpropagation works out, for every number in the table, which direction would have made the guess *less* wrong.
4. The optimizer nudges every number a tiny amount in that direction.

**Embeddings change every learning loop because they are weights, and all weights are updated by backpropagation on every step.** They are not a fixed dictionary you look up once. They start random and meaningless, and training slowly sculpts them into meaning. If they never changed, the model could never learn anything — it would be guessing from random numbers forever.

There is a second embedding in this project too: the **position embedding**. A character's meaning depends on *where* it sits in the chunk, so each position (0 to 255) also gets a vector, and the two vectors are added together. Same mechanism, same learning rule.

**File:** `src/02_embeddings.py`

---

## Component 3 — The data loader: batches of chunks

**WHAT:** The data loader cuts the long stream of integers into short chunks and groups them into batches. It also splits the data into a training set (first 90%) and a validation set (last 10%).

**WHY:** The model cannot read 1.1 million characters at once. It reads a window of `block_size` (256) characters at a time, and it trains on `batch_size` (64) windows at once, so the computer does 64 guesses in parallel instead of one at a time. The train/val split exists so you can test on text the model has never seen — the only honest test of learning.

**HOW DEEP:** Understand the input/target trick. For each chunk of 256 characters, the target is the *same chunk shifted by one*: the model sees characters 0–255 and must predict characters 1–256. That is the "cover the next letter" game, built into the data itself.

**WHERE TO STOP:** You do not need to write a custom sampler or a distributed loader. Random chunks from a text file is the whole mechanism at this scale.

**EXAMPLE:** Chunk = `"To be, or not to be, that is the question"`. Input = every character except the last. Target = every character except the first. The model reads `T`, guesses `o`; reads `To`, guesses ` `; reads `To `, guesses `b` — all 256 positions at once, in parallel, and the loss is the average wrongness across all of them.

**File:** `src/03_data_loader.py`

---

## Component 4 — Attention: looking back before guessing

### 4a. One attention head

**WHAT:** An attention head lets each position in the chunk look back at earlier positions and decide which ones matter for its guess. It does this with three learned projections of each vector: a **query** ("what am I looking for?"), a **key** ("what do I offer?"), and a **value** ("what do I actually say?").

**WHY:** Guessing the next letter after `"To be, or not to b"` is easy if you can see the whole sentence. It is impossible if you can only see the last letter. Attention is the mechanism that lets the model use context. Without it, the model is a bigram — it only knows what usually follows one letter — and its text is gibberish.

**HOW DEEP:** The core maths is one idea: score every earlier position by how well its key matches the current query, turn the scores into weights (softmax), and take a weighted average of the values. And one rule: a position may only look *backwards*, never forwards — the future is masked off, because in real generation the future does not exist yet.

**WHERE TO STOP:** You do not need to derive softmax gradients or the scaling factor from first principles. Know that scores are divided by the square root of the head size to keep them from exploding, and move on.

**EXAMPLE:** At the position after `"To be, or not to b"`, the query is roughly "I need a letter that completes a famous phrase." The key of the earlier `o` in `"To"` and the `e` in `"be"` match strongly, so the head pays attention to them and the weighted average of their values steers the guess toward `e`.

**File:** `src/04_attention.py`

### 4b. Multi-head attention, and KV heads (MHA vs GQA vs MQA)

**WHAT:** Instead of one attention head, run several in parallel and combine their outputs. Each head can specialise: one tracks nearby letters, another tracks the start of the sentence, another tracks punctuation.

**WHY:** One head can only learn one pattern of "what to look at." Real text needs several patterns at once. Multiple heads are how the model looks at the same sentence from several angles simultaneously.

**HOW DEEP:** Know the arithmetic and the three variants:

- `head_dim = n_embd // n_head`. Here, 384 / 6 = **64**. Each head works on a 64-number slice of the 384-number vector.
- **MHA (multi-head attention):** every query head has its own key head and value head. 6 query heads, 6 KV heads. The original design; the most memory-hungry at generation time.
- **GQA (grouped-query attention):** query heads share key/value heads in groups — e.g. 6 query heads sharing 2 KV heads. Most modern models (Llama 3, Gemma) use this. A good middle ground.
- **MQA (multi-query attention):** all query heads share a single key head and a single value head. Fastest at generation, slightly weaker.

**WHERE TO STOP:** The default config is MHA. The code also does GQA and MQA: set `n_kv_heads` to 2 or 1 in `config.yaml`. Try it after your first MHA run works.

**EXAMPLE — the KV-cache formula, the number that matters in production:**

When the model generates text one character at a time, it does not recompute the keys and values of everything it has already seen. It *caches* them. The memory that cache takes per token is:

```
KV-cache per token = 2 × KV_heads × head_dim × bytes_per_number
```

The `2` is because both keys and values are stored. With this project's numbers (6 KV heads, head_dim 64, 2 bytes for fp16):

```
2 × 6 × 64 × 2 bytes = 1,536 bytes per token, per layer
```

Times 6 layers = 9,216 bytes per token. A 1,000-token conversation holds about 9 MB of cache. That is tiny here — but scale the same formula to a 70-billion-parameter model with 80 layers and long contexts, and the cache becomes the thing that decides how many users one GPU can serve. That is why GQA and MQA exist: fewer KV heads, smaller cache, more users per GPU. The formula is the same; only the numbers change. (`src/09_generate.py` does not use a cache: it recomputes the window for every character. Adding one is a good next exercise.)

**File:** `src/05_multihead_and_kv.py`

---

## Component 5 — The feed-forward layer: the thinking step

**WHAT:** After attention, each position's vector passes through a small two-layer network on its own: expand it to 4× its width (384 → 1536), apply a non-linearity, shrink it back (1536 → 384). It runs position by position — no looking at neighbours.

**WHY:** Attention *gathers* information from other positions. The feed-forward layer is where each position *does something* with what it gathered — it is the "thinking" step. Most of a transformer's parameters live here (about two-thirds), and most of what the model "knows" is stored here.

**HOW DEEP:** Know the shape (384 → 1536 → 384) and that the non-linearity (ReLU here; GPT-2 uses GELU) is what makes it more than a straight-line calculation. Without the non-linearity, the whole network would collapse into a single linear operation, no matter how many layers you stacked.

**WHERE TO STOP:** You do not need to know what any individual neuron "means." The layer works as a whole.

**EXAMPLE:** Attention has just told the position after `"not to b"` that the sentence is the famous Hamlet line. The feed-forward layer is where that information turns into a strong preference for `e` over every other letter. Attention finds the clue; feed-forward acts on it.

**File:** `src/06_block.py`

---

## Component 6 — Layernorm: keeping the numbers steady

**WHAT:** LayerNorm rescales each vector so its numbers have mean 0 and spread 1, then applies a learned scale and shift. It runs before attention and before feed-forward in each block.

**WHY:** As numbers flow through 6 blocks, they drift — they grow, shrink, and skew. Training a network whose internal numbers keep changing scale is like trying to tune a radio while someone keeps turning the volume knob. LayerNorm holds the scale steady so learning stays stable.

**HOW DEEP:** Know *what* it normalises (each vector, independently) and *where* it sits (before each sub-layer — "pre-norm"). That placement is the modern standard and one reason deep models train at all.

**WHERE TO STOP:** The exact formula is one line of arithmetic. If you can say "it rescales each vector to mean zero, spread one," you know enough.

**EXAMPLE:** Think of a pipeline stage that normalises build artefacts before the next stage consumes them — same idea. Without it, the numbers leaving block 1 are ten times bigger than the numbers entering block 6, and the final predictions are garbage.

**File:** `src/06_block.py`

---

## Component 7 — Residual connections: never lose the original

**WHAT:** Around attention and around feed-forward, the block adds the input back to the output: `x = x + attention(x)`, then `x = x + feedforward(x)`.

**WHY:** Without this, each block would have to carry the *entire* meaning of the text forward by itself, and after 6 blocks the original signal would be washed out. With it, each block only has to add a *refinement* to what is already there. It also gives gradients a direct path backwards during training — the single most important trick that made deep networks trainable.

**HOW DEEP:** Know the formula and the intuition: the block *adds* to the signal instead of *replacing* it.

**WHERE TO STOP:** You do not need the gradient-flow maths. The intuition — "add, don't replace" — is the whole lesson.

**EXAMPLE:** Like a code review that adds comments to a pull request instead of rewriting the file. The original is always still there underneath; each reviewer only adds their layer of understanding.

**File:** `src/06_block.py`

---

## Component 8 — The transformer block, and the full model

**WHAT:** One block = LayerNorm → attention → residual → LayerNorm → feed-forward → residual. Stack 6 blocks. Then a final LayerNorm, and the `lm_head`: a linear layer that turns the final 384-number vector at each position into 65 scores — one per character in the vocabulary.

**WHY:** The block is the repeated unit, like one stage in a pipeline that runs six times in series. The `lm_head` is the translator at the end: it converts "what the model thinks" (a vector) into "what the model predicts" (a score for each possible next letter).

**HOW DEEP:** Count the parameters once and know where they live: embeddings (~25K), 6 blocks (the bulk — attention plus feed-forward), position table (~98K), `lm_head` (~25K, its own separate weights here; GPT-2 ties it to the embedding table). 10,788,929 in total.

**WHERE TO STOP:** You do not need to hand-count every parameter. Run `src/07_model.py` and it prints the count for you.

**EXAMPLE:** A 256-character chunk flows in. Each block refines all 256 vectors. Out of the last block, position 200's vector has "seen" characters 0–200 and holds a refined summary of them. `lm_head` turns that vector into 65 scores. The highest score is the model's guess for character 201.

**File:** `src/07_model.py`

---

## Component 9 — Is this a neural network? Yes.

**WHAT:** Yes. This whole thing is a neural network. There are no rules, no grammar tables, no lists of "if the sentence is Hamlet, the next letter is e."

**WHY this matters:** Everything the model knows is stored as numbers — the weights — and those numbers were learned from data. The tokenizer is a lookup, the embeddings are learned tables, attention/feed-forward/layernorm are learned matrices. The *architecture* (how the pieces connect) is designed by humans. The *knowledge* (what the numbers are) is learned by training. That distinction — architecture designed, weights learned — is the single most important idea in deep learning.

**EXAMPLE:** Nobody wrote a rule that `q` is usually followed by `u`. The model learned it because, across 1.1 million characters, every time it guessed something else after `q`, the loss punished it, and the weights shifted a little toward `u`. After thousands of steps, the preference for `u` is baked into the numbers.

---

## Component 10 — The training loop, step by step

**WHAT:** Training is a loop. Each step:

1. **Sample a batch** — 64 random chunks of 256 characters from the training data.
2. **Forward pass** — run the batch through the model, get predictions for every next character.
3. **Compute the loss** — how wrong the predictions were (see below).
4. **Backward pass** — backpropagation works out how every weight contributed to the wrongness.
5. **Optimizer step** — AdamW nudges every weight a little in the direction that reduces the loss. Learning rate 3e-4 sets the size of the nudge.
6. **Repeat** — 5,000 times. Every few hundred steps, measure the loss on the *validation* set too, and save a checkpoint.

**WHY:** There is no shortcut. A model learns the way a person learns a skill: many small attempts, each followed by a small correction. The loop is the learning.

**HOW DEEP:** Know the six steps in order and what each one does. Know that AdamW is the optimizer (Adam with proper weight decay) and that weight decay (a small penalty on large weights) keeps the model from memorising.

**WHERE TO STOP:** You do not need to derive backpropagation by hand. You need to know it exists, what it produces (a gradient for every weight), and that the optimizer consumes it.

**File:** `src/08_train.py`, wired together in `train_gpt.py`

---

## Component 11 — How loss is calculated (cross-entropy), worked example

**WHAT:** The loss is cross-entropy: a number that says how surprised the model was by the correct next character. Low loss = the model put high probability on the right answer. High loss = it was confident about the wrong answer.

**WHY:** "How wrong were you?" needs a number, or the optimizer has nothing to minimise. Cross-entropy is that number, and it has one beautiful property: being *confidently wrong* is punished much harder than being *uncertain*.

**HOW DEEP:** Work one example by hand. That is enough.

**WHERE TO STOP:** You do not need the information-theory derivation. The worked example below is the understanding.

**WORKED EXAMPLE:** The true next character is `e`. The model outputs probabilities for all 65 characters. Suppose:

- The model gives `e` a probability of **0.80** → loss = −ln(0.80) ≈ **0.22**. Small loss. Good.
- The model gives `e` a probability of **0.10** → loss = −ln(0.10) ≈ **2.30**. Bigger loss.
- The model gives `e` a probability of **0.01** → loss = −ln(0.01) ≈ **4.61**. Big loss. The model was nearly certain it was something else.

The formula is `loss = −ln(probability of the correct character)`. The training loss is the average of this number across all 256 positions and all 64 chunks in the batch.

Two reference points to remember:

- **Random guessing** over 65 characters gives each character probability 1/65, so loss = ln(65) ≈ **4.17**. A model at loss 4.17 knows nothing. (If you ever see loss stuck around 4.2–4.7, that is what is happening — see `TROUBLESHOOTING.md`.)
- **This project's target** is validation loss around **1.48**. At that point the generated text reads like rough Shakespeare — not correct, but recognisably in the style, with words and sentence shapes.

**File:** `src/08_train.py`

---

## Component 12 — How many iterations, and when to stop

**WHAT:** `max_iters = 5000` in the default config. Each iteration is one batch of 64 chunks. 5,000 steps × 64 chunks × 256 characters ≈ 82 million characters processed (with repetition — the data is only 1.1 million characters, so the model sees the same text many times).

**WHY:** There is no magic number. You stop when the validation loss stops improving. Training loss will keep falling — the model keeps memorising the training text — but validation loss is the honest signal. When it flattens or rises, you are done; more training just memorises.

**HOW DEEP:** Watch two curves: training loss (should fall steadily) and validation loss (should fall, then flatten). The gap between them is overfitting. A small gap is healthy; a large gap means the model memorised instead of learning.

**WHERE TO STOP:** Do not chase loss to zero. Loss 1.48 on Shakespeare is good. Loss 0.5 would mean the model has memorised the text and can no longer generalise. The goal is a model that writes *new* Shakespeare-like text, not one that recites the training data.

**EXAMPLE:** After 500 steps, validation loss is around 2.0 (measured on `--night`) and the output is word-like but incoherent. After 5,000 steps, ~1.48, and the output has recognisable words and phrasing. After 20,000 steps, training loss keeps dropping but validation loss creeps up — you have passed the useful point. The checkpoint saved at the *best* validation loss is the one you keep.

**Rule of thumb for stopping:** stop when validation loss has not improved for a few hundred steps, or when the generated text reads well enough for your purpose. Save the best checkpoint, not the last one.

---

## Component 13 — Generation: using the trained model

**WHAT:** Start with a seed (e.g. a newline, or `"To be"`), run the model, take the predicted probabilities for the next character, sample one (not always the top one — sampling adds variety), append it, and repeat.

**WHY:** Training taught the model to predict one character. Generation is that prediction looped: each new character becomes part of the context for the next guess.

**HOW DEEP:** Know the two sampling settings: **temperature** (higher = more random/creative, lower = more conservative; 0.8 is a good default) and **top-k** (only consider the k most likely characters; 40 is a good default). These two knobs control the personality of the output more than anything else after training.

**WHERE TO STOP:** You do not need beam search or nucleus sampling yet. Temperature + top-k is enough.

**EXAMPLE:** Seed `"ROMEO:"`, temperature 0.8, generate 500 characters. A well-trained tiny GPT produces something like Shakespearean dialogue — invented words, correct-ish rhythm, characters speaking in turns. It is not real Shakespeare, and that is the point: it learned the *pattern*, not the text.

**File:** `src/09_generate.py`

---

## Component 14 — Finetuning: teach an old model new data

**WHAT:** Finetuning is training a *saved* model further on new data, instead of starting from random weights. Load a checkpoint, point `--data` at the new text, train for a few hundred steps at a *lower* learning rate (e.g. 1e-4 instead of 3e-4).

**WHY:** Starting from scratch throws away everything the model learned. Finetuning keeps the general knowledge (how English works, how sentences flow) and only teaches the new speciality (your domain, your style, your vocabulary). It is the difference between re-hiring and re-training an employee.

**HOW DEEP:** Know three things: load the checkpoint, lower the learning rate, train fewer steps. That is the whole method at this scale.

**WHERE TO STOP:** Do not finetune on tiny data with a high learning rate — the model will overwrite its general knowledge with your small dataset (catastrophic forgetting). Small steps, low rate, watch the validation loss.

**EXAMPLE:** Train the base model on Shakespeare (5,000 steps). Then finetune it on your own text for 500 steps at lr 1e-4. (Digits and symbols Shakespeare never used, such as `7` or `#`, are unknown to this model; `--drop_unknown` deletes them.) The model now writes in a Shakespeare-flavoured style about engineering topics. Swap the finetuning data, keep the base model, and you have a new specialist in an afternoon.

**File:** `src/10_finetune.py`

---

## Component 15 — Serving: the model in production

The checkpoint is the deployable artifact. Serving means loading it into a process that accepts text and returns generated text. At this scale that is `src/09_generate.py` wrapped in a loop. In production it is the same idea behind an API: load once, generate on request, and watch the KV-cache formula from Component 4b to know how many concurrent users one GPU can hold.

This project stops at the checkpoint + generation script. The serving layer (API, batching, scaling) is a separate project — the architecture is the same, the engineering around it is bigger.

---

## Set up on a new machine

```bash
git clone https://github.com/sai337/llm-from-scratch.git
cd llm-from-scratch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt warp-lang
```

**This repo is public.** Before the first push, switch on the guard. It stops any push that contains a word from your own private list, which stays on your machine:

```bash
git config core.hooksPath .githooks
nano ~/.private-words      # company names, domains, internal names: one per line
```

Then open this folder in Kiro. Progress lives in `PROGRESS.md`; every finished step is pushed, so the work can be reviewed from GitHub.

---

## How to run

```bash
# 1. Install (torch and numpy; CPU works)
pip install -r requirements.txt

# 2. Smoke test — 20 steps, proves the pipeline works (~1 minute)
python train_gpt.py --tiny

# 3a. One-evening training on a CPU — 3,000 steps, validation loss ~1.63
python train_gpt.py --night

# 3b. Full training — 5,000 steps, validation loss ~1.48 (use a GPU)
python train_gpt.py

# 4. Generate text from the saved checkpoint
python src/09_generate.py --prompt "ROMEO:" --max_new_tokens 500

# 5. Finetune on new text (do NOT swap data/input.txt for this)
python src/10_finetune.py --checkpoint checkpoints/model.pt --data my_text.txt --lr 1e-4 --max_iters 500
```

Expected output at each step is in `RUNBOOK.md`. If something goes wrong, `TROUBLESHOOTING.md` has the symptom table.

---

## How to swap the data / size tomorrow

This is the whole point of the template. To train a different model, change **two things only**:

1. **`data/input.txt`** — replace it with your own plain text. Any text. Your notes, a codebase, a book. Plain `.txt`, UTF-8.
2. **`config.yaml`** — change the size: bigger `n_layer` / `n_embd` for a bigger model, smaller for a faster one. Or leave it alone.

Then run the checklist in `RUNBOOK.md`: re-run the tokenizer check (new data = new vocabulary size — the model adjusts automatically, but *verify* it), train, eval, generate.

Same pipeline, different source. Like pointing the same CI/CD pipeline at a different git repo.

---

## What this project does NOT do (yet)

- **BPE is off by default.** To use it: `python src/12_bpe_tokenizer.py --vocab-size 1000`, set `vocab_type: bpe` in `config.yaml`, and train from scratch. Learn with characters first.
- **No distributed training.** One process, one device (CPU or single GPU).
- **No RLHF / instruction tuning.** Finetuning here is continued pre-training on new text, not chat alignment.
- **No serving API.** Generation script only — see Component 15.
- **No safety eval suite.** The safety-eval stage in the table is a placeholder for the real thing.

Each of these is a next project that plugs into this template without changing the pipeline.

---

## Sources and honesty notes

- The method follows Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out" (Jan 17 2023, 1:56:39). Full chapter list and link in `VIDEO.md`. This project **paraphrases** the method; it does not reproduce the transcript or paste Karpathy's files.
- The default config (block 256, batch 64, n_embd 384, n_head 6, n_layer 6, dropout 0.2, lr 3e-4, 5,000 iters, ~10M params, val loss ~1.48) is the scaled-up configuration from the video.
- Tiny Shakespeare: ~1 MB, 1,115,394 characters, 65 unique characters, public domain.
- Loss numbers and the ln(65) ≈ 4.17 baseline are arithmetic, not claims — verify them by running the code.
