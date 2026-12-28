# Layers and PyTorch — The Deep Dive

**Companion to:** `README.md` in this project, and to the Karpathy
"Let's build GPT: from scratch, in code, spelled out" guide
(Jan 17, 2023, 1:56:39, 30 chapters — see `VIDEO.md`).

**Who this is for:** Sai — Senior AI/ML Architect, 8 years as a DevOps
engineer building CI/CD pipelines. You already know the pipeline
picture: `git clone → build (Maven) → unit tests → quality checks
(SonarQube) → Docker image → push to Artifactory → vulnerability scan
→ deploy if the gates pass`. This document answers the questions that
come after that picture: how long do you train, what can you change
in the tokenizer, what does every part actually do, how are the layers
built and divided, and where does the neural network — and PyTorch —
fit in at each stage?

**How to read it:** every concept gets the same five boxes:

- **WHAT** — what this thing is, in one plain sentence
- **WHY** — why it exists, what breaks without it
- **HOW DEEP** — how far you need to go to use it
- **WHERE TO STOP** — the line you do not need to cross yet
- **EXAMPLE** — a concrete, real-time example

Read one concept, make sure it clicks, then move to the next. Do not
stack a new rung on a shaky one.

---

## 1. 20 steps vs 5,000 steps — the same loop, a different budget

### 1a. One step, in plain words

**WHAT:** One training step is one round of the learning loop:
take one batch, guess, measure how wrong you were, adjust the
weights a little.

**WHY:** A model does not learn in one big jump. It learns the way a
person learns a skill: many small attempts, each followed by a small
correction. The loop is the learning.

**HOW DEEP:** Know the six moves in order. They are the same at step
1 and at step 5,000:

1. Sample a batch — 64 random chunks of text.
2. Forward pass — run the batch through the model, get predictions
   for every next character.
3. Compute the loss — how wrong the predictions were.
4. Backward pass — backpropagation works out how every weight
   contributed to the wrongness.
5. Optimizer step — AdamW nudges every weight a little in the
   direction that reduces the loss.
6. Repeat.

**WHERE TO STOP:** You do not need to derive backpropagation by hand.
Know that it exists, that it produces a gradient for every weight,
and that the optimizer consumes it.

**EXAMPLE:** Think of a CI/CD pipeline that runs once per commit.
One training step is one pipeline run. The code (the weights) changes
a tiny amount after every run. After 20 runs you can tell the pipeline
works. After 5,000 runs you have a finished product.

### 1b. The 20-step tiny run — a wiring check, not training

**WHAT:** `python train_gpt.py --tiny` runs 20 steps on a tiny model:
2 layers, 64 wide, 4 heads, block size 64, batch size 32, learning
rate 0.001. It has 112,193 weights.

**WHY:** Its job is only to prove the wiring works: the shapes match,
the data loads, the loss falls, a checkpoint saves. It takes about
10 seconds on a CPU.

**HOW DEEP:** Know its numbers, because they are the baseline you
compare against:

- Step 0: train loss 4.2579, validation loss 4.2584
- Step 19: train loss 3.2757, validation loss 3.3164

Loss fell, so learning happened. But the text it generates after
20 steps is still gibberish. That is expected. Twenty steps is not
enough to learn language. It is enough to learn that the code runs.

**WHERE TO STOP:** Do not judge the model by the tiny run. Judge the
pipeline by it. If the tiny run fails, fix the code. If it passes,
move on to real training.

**EXAMPLE:** In CI/CD terms, the tiny run is `mvn -o test` on one
module before you run the full build. It does not prove the app
works. It proves the build is not broken.

### 1c. The 5,000-step full run — real training

**WHAT:** `python train_gpt.py` runs 5,000 steps on the full model
from `config.yaml`: 6 layers, 384 wide, 6 heads, block size 256,
batch size 64, learning rate 0.0003, about 10 million weights.

**WHY:** 5,000 steps is enough for this tiny model, on this tiny
dataset, to learn the *shape* of Shakespeare: recognisable words,
speaker names, line breaks, old-style phrasing. The meaning is
still nonsense, but the style is right.

**HOW DEEP:** Know the target and the scale. Each step processes
64 chunks × 256 characters = 16,384 characters. Over 5,000 steps
that is about 82 million characters processed — but the dataset is
only 1.1 million characters, so the model sees the same text many
times over. That repetition is normal at this scale. Validation
loss around **1.48** is what a good run reaches.

**WHERE TO STOP:** Do not treat 5,000 as a magic number. It is a
budget you set in `config.yaml` (`max_iters`). A bigger model, or
more data, needs a bigger budget. A smaller model needs less.

**EXAMPLE:** 20 steps is a smoke test. 5,000 steps is the full
build, test, and package. Same pipeline, different budget — like
running the same CI/CD pipeline once to check it works, then
running it for real on a release.

### 1d. When to stop — the signs that matter more than the number

**WHAT:** You stop training when the validation loss stops improving,
not when a counter hits a number.

**WHY:** Training loss will keep falling almost forever — the model
keeps memorising the training text. Validation loss is the honest
number, because it is measured on text the model never trained on.
When it stops falling, the model has learned what it can at this
size. When it starts *rising* while training loss keeps falling,
the model is memorising instead of learning. That is overfitting.

**HOW DEEP:** Watch two curves, checked every `eval_interval`
(500 steps here):

- Training loss: should fall steadily.
- Validation loss: should fall, then flatten.

The gap between them is overfitting. A small gap is healthy. A
large gap means the model memorised instead of learning.

**WHERE TO STOP:** Do not chase loss to zero. Loss 1.48 on
Shakespeare is good. Loss 0.5 would mean the model has memorised
the text and can no longer generalise. The goal is a model that
writes *new* Shakespeare-like text, not one that recites the
training data. Save the checkpoint at the *best* validation loss,
not necessarily the last one.

**EXAMPLE:** After 500 steps, validation loss is around 2.0 (measured on `--night`)
and the output is word-like but incoherent. After 5,000 steps,
about 1.48, and the output has recognisable words and phrasing.
After 20,000 steps, training loss keeps dropping but validation
loss creeps up — you have passed the useful point.

---

## 2. The tokenizer — what is in the zip, and what you can change

### 2a. What is in the zip

**WHAT:** `src/01_tokenizer.py` is a character-level tokenizer.
It builds two dictionaries from the text itself:

- `stoi` (string-to-integer): each unique character gets a number.
- `itos` (integer-to-string): the reverse.

**WHY:** A neural network can only do arithmetic on numbers. It
cannot read the letter `T`. So before anything else, every
character must become a number.

**HOW DEEP:** Understand the two dictionaries. That is the whole
mechanism. Tiny Shakespeare has 65 unique characters, so the
vocabulary is 65 and the numbers run from 0 to 64.

**WHERE TO STOP:** You do not need subword tokenizers yet.
Character-level is enough to learn the pipeline.

**EXAMPLE:** Encoding `"To be"`:

```
"T" → 32, "o" → 53, " " → 1, "b" → 40, "e" → 43
→ [32, 53, 1, 40, 43]
```

Decoding `[32, 53, 1, 40, 43]` gives `"To be"` back. The model
trains on the numbers and we read the output through `itos`.

### 2b. Change the data — the vocabulary rebuilds, and the old checkpoint will not fit

**WHAT:** If you replace `data/input.txt` with your own text, the
vocabulary is rebuilt automatically from your new text the next
time you run the tokenizer.

**WHY:** The vocabulary is not a fixed list. It is *derived* from
the data: `sorted(set(text))`. New text, new set of characters,
new vocabulary.

**HOW DEEP:** Know the knock-on effect. Vocabulary size sets the
size of two things: the embedding table (`vocab × n_embd`) and
the final prediction layer (`n_embd × vocab`). If your new text
has 80 unique characters instead of 65, both of those tables get
bigger. An old checkpoint, saved with a 65-character vocabulary,
will not load into a model built for 80 characters. The shapes
do not match.

**WHERE TO STOP:** You do not need to edit the tokenizer code to
change the data. Just replace the text file and re-run the
tokenizer check in `RUNBOOK.md`. But you *must* retrain from
scratch. Finetuning an old checkpoint onto a new vocabulary does
not work.

**EXAMPLE:** Swap Shakespeare for your engineering notes. Your
notes contain digits, `@`, `#`, maybe backticks — characters
Shakespeare never used. The vocabulary grows, say from 65 to 90.
The model now knows those characters. The price is a fresh
training run. That is the trade, and it is the correct one.

### 2c. Change char to BPE — the big upgrade

**WHAT:** BPE (Byte Pair Encoding) is what real models use. Instead
of one token per character, the tokenizer *learns* the most common
chunks of text — `"ing"`, `" the"`, `"tion"` — and makes each one a
single token.

**WHY:** A 256-token window holds only 256 characters at
character level — about 50 words. At BPE level, the same 256-token
window holds more, because each token carries a chunk: about 640 to 690
characters with a 1,000-token vocabulary (measured here), and roughly
1,000 with the much bigger vocabularies real models use.

**HOW DEEP:** Know what changes and what stays the same:

- Changes: vocabulary grows from 65 to tens of thousands. The
  embedding table grows with it. You need a tokenizer *training*
  step — BPE is learned from the data, not just listed from it —
  and a saved tokenizer file, so training and generation use the
  same vocabulary.
- Stays the same: everything after the tokenizer. Embeddings,
  attention, feed-forward, loss, the training loop — all identical.
  They work on token numbers. They do not care whether a token is
  a character or a word-piece.

**WHERE TO STOP:** Learn with char first (this project), switch to
BPE when your text gets big, when your vocabulary would pass a
few thousand unique characters, or when you want longer effective
context. Do not switch before you understand the char version,
or you will be debugging two new things at once.

**EXAMPLE:** The word `"understanding"` is 13 characters at char
level — 13 tokens, 13 positions in the window. At BPE level it
might be 3 tokens: `"under"`, `"stand"`, `"ing"`. Same word, a
quarter of the window. Multiply that across a whole document and
the model can suddenly see much further back.

**How to use BPE here:** run `python src/12_bpe_tokenizer.py
--vocab-size 1000`, set `vocab_type: bpe` in `config.yaml`, then train
from scratch. An old character checkpoint cannot be reused, because its
embedding table has 65 rows and a BPE model needs 1,000.

### 2d. Add special tokens

**WHAT:** Special tokens are extra vocabulary entries that are not
characters in the text, for example an end-of-text token that
marks where a document stops.

**WHY:** Without one, the model never learns where a document ends.
It just keeps generating. A special token gives it a way to say
"finished".

**HOW DEEP:** Adding a special token means adding entries to the
vocabulary *before* training, and making sure the data loader
inserts them at the right places. It changes the vocabulary size,
so — same rule as above — it changes the embedding size, and old
checkpoints will not fit.

**WHERE TO STOP:** You do not need special tokens for the tiny
Shakespeare run. You need them when you move to real text with
documents, conversations, or prompts.

**EXAMPLE:** Train on many short notes instead of one long play.
Put an end token at the end of each note. The model learns that
after an end token, a new note starts. Without it, it blends notes
together into one endless document.

### 2e. Role and importance of the tokenizer

**WHAT:** The tokenizer decides what the model can ever see.

**WHY:** If a character or word-piece is not in the vocabulary,
the model cannot read it and cannot write it. Everything
downstream — embeddings, attention, loss — works on token
numbers, never on raw letters. A bad tokenizer caps the whole
model before training even starts.

**HOW DEEP:** Hold one sentence: *the tokenizer is the boundary
between human text and model numbers.* Get it wrong and no amount
of training fixes it.

**WHERE TO STOP:** You do not need to design a tokenizer from
scratch yet. You need to know how to check one: run the tokenizer
demo, look at the vocabulary size, encode a sentence, decode it
back, and confirm the round trip works.

**EXAMPLE:** Your new data contains the euro sign `€`. The old
vocabulary does not. The tokenizer either crashes on it or
replaces it with an unknown token, and the model never learns
what `€` means. The fix is in the tokenizer, not in the model.

---

## 3. Role and importance of EACH component

This is the full list, in pipeline order. For each one: what it is,
why it matters, and what breaks if you remove it.

### 3a. Tokenizer

- **Role:** text to numbers, and back. A lookup table, nothing more.
- **Importance:** it sets the vocabulary, and therefore the size of
  the embedding table and the final prediction layer.
- **If removed:** the model cannot read text at all. There is no
  input.

### 3b. Token embedding

- **Role:** a table of shape `[vocab, n_embd]` — here `[65, 384]`.
  Each token number looks up one row, a list of 384 numbers.
- **Importance:** a single number (32 for `T`) carries no meaning.
  A 384-number vector has room to carry it. After training,
  characters that behave similarly end up with similar vectors.
- **If removed:** every token would be an identical blank, or a
  one-hot vector with no learned similarity. The model could not
  learn that `a` and `e` are both vowels.
- **How it changes:** the table starts random. Every training step,
  backpropagation works out which direction each number should
  move to make the guess less wrong, and the optimizer nudges it.
  Embeddings change every learning loop because they *are* weights.
  If they never changed, the model could never learn.

### 3c. Position embedding

- **Role:** a second table, one row per position in the block
  (0 to 255). Added to the token embedding, so the model knows
  order.
- **Importance:** without it, `"cat sat"` and `"sat cat"` would
  look identical to the model. Attention on its own has no sense
  of order.
- **If removed:** the model loses word order. It becomes a bag of
  characters.

### 3d. Attention (one head)

- **Role:** lets each position look back at earlier positions and
  decide which ones matter, using Q (query), K (key), V (value).
  Q asks "what am I looking for?", K answers "this is what I
  offer", V carries "the information to pass on".
- **Importance:** this is how context flows. Guessing the next
  letter after `"To be, or not to b"` is easy if you can see the
  whole sentence. Impossible if you can only see the last letter.
- **If removed:** the model is a bigram — it only knows what
  usually follows one letter — and its text is gibberish.

### 3e. Multi-head attention

- **Role:** several attention heads in parallel, each on a slice
  of the vector. Here, 384 divided by 6 heads is 64 per head.
  Their outputs are joined back together.
- **Importance:** one head can only learn one pattern of "what to
  look at". Several heads look at the same sentence from several
  angles at once — one tracks nearby letters, another tracks the
  start of the sentence, another tracks punctuation.
- **If removed (back to one head):** the model still works, but
  it can only track one kind of relationship at a time. Quality
  drops.

### 3f. KV heads (MHA vs GQA vs MQA)

- **Role:** KV heads are how many distinct K and V memories the
  Q heads share. They decide the size of the KV cache at
  generation time.
- **Importance:** this is a serving knob, not just a training
  detail. Fewer KV heads means a smaller cache, which means more
  users per GPU.
  - **MHA:** every Q head has its own K/V head. 6 Q heads,
    6 KV heads. Most expressive, biggest cache.
  - **GQA:** groups of Q heads share one KV head. The middle
    ground most modern models use.
  - **MQA:** all Q heads share one KV head. Smallest cache,
    fastest decode.
- **If removed (in the sense of "ignored"):** you build a model
  that trains fine and then cannot serve many users, because the
  KV cache eats the GPU. The formula is:
  `2 × KV heads × head size × bytes per token, per layer`.
- **File:** `src/05_multihead_and_kv.py`

### 3g. Feed-forward layer

- **Role:** a small two-layer network at each position, on its
  own: expand 384 → 1536, apply a non-linearity (ReLU), shrink
  1536 → 384. It runs position by position — no looking at
  neighbours.
- **Importance:** attention *gathers* information. Feed-forward
  is where each position *does something* with what it gathered.
  Most of a transformer's parameters live here (about
  two-thirds), and most of what the model "knows" is stored here.
- **If removed:** attention would gather context and then have
  nowhere to think about it. The model would be much weaker.
  Without the non-linearity, the whole network would collapse
  into a single straight-line calculation, no matter how many
  layers you stacked.

### 3h. LayerNorm

- **Role:** rescales each vector so its numbers have mean 0 and
  spread 1, then applies a learned scale and shift. It runs
  before attention and before feed-forward in each block
  ("pre-norm").
- **Importance:** as numbers flow through 6 blocks, they drift —
  they grow, shrink, and skew. Training a network whose internal
  numbers keep changing scale is like tuning a radio while
  someone keeps turning the volume knob. LayerNorm holds the
  scale steady so learning stays stable.
- **If removed:** training becomes unstable, loss jumps around,
  and deep models often fail to train at all.

### 3i. Residual connection

- **Role:** add the input back to the output: `x = x + attention(x)`,
  then `x = x + feedforward(x)`.
- **Importance:** each block only has to add a *refinement* to
  what is already there, instead of carrying the entire meaning
  forward by itself. It also gives gradients a direct path
  backwards during training — the single most important trick
  that made deep networks trainable.
- **If removed:** after 6 blocks the original signal would be
  washed out, and gradients would fade before they reached the
  early layers. Deep stacking would stop working.

### 3j. lm_head (the final layer)

- **Role:** a linear layer that turns the final 384-number vector
  at each position into 65 scores (logits) — one per character
  in the vocabulary.
- **Importance:** it is the translator at the end: "what the model
  thinks" (a vector) becomes "what the model predicts" (a score
  for each possible next letter). The highest score is the best
  guess.
- **If removed:** the model would produce vectors and have no way
  to turn them into a prediction. There would be nothing to
  measure loss against.

### 3k. Cross-entropy loss — worked example

- **Role:** a number that says how surprised the model was by the
  correct next character. Low loss means the model put high
  probability on the right answer.
- **Importance:** "how wrong were you?" needs a number, or the
  optimizer has nothing to minimise. Cross-entropy punishes
  *confidently wrong* much harder than *uncertain*.
- **Worked example:** the true next character is `e`.
  - Model gives `e` 90% probability → loss = −ln(0.90) ≈ **0.11**.
    Small loss. Good.
  - Model gives `e` 10% probability → loss = −ln(0.10) ≈ **2.30**.
  - Model gives `e` 1% probability → loss = −ln(0.01) ≈ **4.60**.
    Big loss. The model was nearly certain it was something else.
  - The formula is `loss = −ln(probability of the correct character)`.
    The training loss is the average of that number across every
    position in the batch.
  - Random guessing over 65 characters gives loss = ln(65) ≈ **4.17**.
    A model stuck near 4.2 knows nothing.
- **If removed:** there is no signal to learn from. The optimizer
  would have nothing to minimise, and the weights would never move.
- **File:** `src/08_train.py` — it shows the longhand version
  (log-softmax, pick the true token, negate, average) and the
  one-liner `F.cross_entropy`, and proves they agree.

### 3l. AdamW optimizer, learning rate, weight decay, gradient clipping

- **AdamW — role:** the thing that actually changes the weights.
  Adam adapts the step size per weight (weights with noisy
  gradients get smaller steps). The `W` means weight decay is
  handled properly.
- **Learning rate — role:** how big each adjustment step is.
  0.0003 here. Too big and training jumps around chaotically.
  Too small and it never learns.
- **Weight decay — role:** a gentle pull of every weight toward
  zero. It stops weights growing wild and memorising the training
  set. Set to 0.01 here.
- **Gradient clipping — role:** if the gradients explode on one
  weird batch, scale them back down to a maximum size (1.0 here)
  before stepping. It is insurance against one bad batch wrecking
  hours of training.
- **If removed:** without an optimizer, the gradients are computed
  and then thrown away — nothing learns. Without clipping, one bad
  batch can blow the weights up and the loss goes to NaN.
- **File:** `src/08_train.py`

---

## 4. Layers — there is no separate "reasoning layer" and "attention layer"

### 4a. The correction, stated plainly

**WHAT:** In a standard GPT, there is **no** reasoning layer and
**no** attention layer as separate types. Every transformer block
is identical in structure.

**WHY this matters:** If you go looking for the "reasoning layer"
to make it bigger, or the "attention layer" to tune it, you will
not find them. Reasoning is what the whole stack does together.
It is not assigned to a layer.

**HOW DEEP:** Know the block, because it is the only unit there is:

```
LayerNorm → attention → residual
→ LayerNorm → feed-forward → residual
```

That is one block. The model is that block, repeated.

**WHERE TO STOP:** Do not design different block types until you
have built and trained the identical-block version. The identical
version is the baseline everything else is compared against.

**EXAMPLE:** Think of a CI/CD pipeline stage that runs six times
in series — same tools, same checks, different input each time.
Nobody calls run 3 the "reasoning run" and run 4 the "attention
run". They are the same stage, doing the same job, on data that
has already been refined by the previous runs.

### 4b. How the layers are built and divided

**WHAT:** You build one Block class (`src/06_block.py`), then you
stack it `n_layer` times (6 here, in `config.yaml`). Each copy
has its *own* weights — block 1 and block 6 do not share weights.
The output of block 1 becomes the input of block 2, and so on.

**WHY:** Reusing the same *design* with different *weights* is
what makes the model both simple and powerful. One design to
understand, six sets of weights to learn different things.

**HOW DEEP:** Know the two numbers that divide the model:

- `n_layer` — how many blocks are stacked. 6 here.
- `n_embd` — how wide every vector is. 384 here.

Everything else follows from those two: head size is
`n_embd / n_head` (384 / 6 = 64), the feed-forward expands to
`4 × n_embd` (1536), and the parameter count grows with both.

**WHERE TO STOP:** You do not need to hand-count parameters.
Run `src/07_model.py` and it prints the count for you.

**EXAMPLE:** A 256-character chunk flows in. Block 1 refines all
256 vectors a little. Block 2 refines them a little more. By
block 6, position 200's vector has "seen" characters 0–200 and
holds a refined summary of them. Then `lm_head` turns that
vector into 65 scores.

### 4c. What early, middle, and late layers tend to learn

**WHAT:** Early layers tend to learn local patterns — letters,
common pairs, word shapes. Middle layers tend to learn syntax
and relationships — subject and verb, a name and its later
mention. Later layers tend to learn longer, more abstract
patterns.

**WHY:** Each layer can only build on what the previous layer
gave it. Local patterns have to come first, because everything
else is built from them.

**HOW DEEP:** Hold this as a *tendency*, not a rule. Nobody
assigns "layer 3 does syntax". If you inspect a trained model,
you will find the tendency. If you design a model, you do not
assign it.

**WHERE TO STOP:** Do not try to hand-design what each layer
learns. Train the stack, then inspect it if you are curious.
The learning decides.

**EXAMPLE:** In the tiny Shakespeare model, an early layer might
learn that `q` is usually followed by `u`. A middle layer might
learn that after a speaker name like `ROMEO:` a line of dialogue
follows. A later layer might learn that a scene ends and a new
one begins. Same block design, different learned behaviour.

### 4d. Basis for choosing how many layers

**WHAT:** `n_layer` is a capacity decision. More layers means
more capacity for complex patterns. It also means more compute,
more memory, and harder training.

**WHY:** Too few layers and the model cannot learn the pattern —
it does not have enough refinement steps. Too many and you pay
for capacity you do not use, and training gets harder for no
benefit.

**HOW DEEP:** Change `n_layer` together with `n_embd` and your
data size, not alone. A bigger model on tiny data just memorises
faster. A small model on huge data underfits. The three — layers,
width, data — have to grow together.

**WHERE TO STOP:** Start with the default (6 layers, 384 wide)
and get it training and generating well. Only then grow it, one
knob at a time, and watch the validation loss.

**EXAMPLE:** The tiny smoke-test model has 2 layers and 64 wide.
It proves the pipeline works, but it cannot learn Shakespeare.
The full model has 6 layers and 384 wide. Same pipeline, same
code, different capacity — and it can.

### 4e. Real-model exceptions you already know

**WHAT:** Some real models *do* mix layer types — but that is an
exception, not the standard GPT design.

**WHY:** Once the identical-block design works, engineers start
specialising layers to save compute or memory.

**HOW DEEP:** Know the two examples Sai has already calculated:

- **Gemma 4:** 50 sliding-window attention layers (16 KV heads)
  plus 10 global attention layers (4 KV heads). Sliding layers
  only look back a short window, so they are cheap. Global layers
  look back across the whole context, so they are expensive, and
  there are fewer of them. The KV-cache maths from Section 3f
  is exactly how you work out what that costs.
- **MoE (Mixture of Experts):** some layers replace the
  feed-forward with several expert networks, and a router sends
  each token to one or two experts. Same block shape, different
  feed-forward inside.

**WHERE TO STOP:** Do not build these yet. They are variations on
the block you have already built. Understand the identical-block
version first, and the variations become small changes to it.

**EXAMPLE:** Gemma's sliding layers are like a CI/CD stage that
only checks the last few commits, while its global layers are a
full-history audit that runs less often. Same pipeline, different
scopes, chosen on purpose to save cost.

---

## 5. Where the neural network fits at each stage

### 5a. The whole picture, in one table

| Stage | Neural network? | What it is |
|---|---|---|
| Tokenizer | No | A lookup table (`stoi` / `itos`). No learning. |
| Data loader | No | Code that cuts text into chunks and batches. No learning. |
| Token embedding | **Yes** | A learned table, `[vocab, n_embd]`. Weights, updated every step. |
| Position embedding | **Yes** | A learned table, one row per position. Weights, updated every step. |
| Attention Q/K/V | **Yes** | Learned linear layers. Weights, updated every step. |
| Attention output | **Yes** | A learned linear layer that joins the heads back together. |
| Feed-forward | **Yes** | Two learned linear layers with a non-linearity between them. |
| LayerNorm | **Yes, partly** | The normalisation itself is arithmetic. The scale and shift after it are learned weights. |
| Residual | No | Addition. No weights, no learning — but it is what makes the learning work. |
| lm_head | **Yes** | A learned linear layer, 384 → 65 scores. |
| Loss | No | Maths that measures how wrong the prediction was. No weights. |
| Optimizer | No | Maths that updates the weights. No weights of its own. |

### 5b. What "neural network" means here

**WHAT:** A neural network is a set of learned weights, arranged
in layers, with non-linearities between them, trained by
backpropagation.

**WHY:** The architecture (how the pieces connect) is designed by
humans. The knowledge (what the numbers are) is learned by
training. That distinction — architecture designed, weights
learned — is the single most important idea in deep learning.

**HOW DEEP:** Hold this: if a stage has weights that change during
training, it is part of the neural network. If it has no weights,
it is code *around* the neural network.

**WHERE TO STOP:** You do not need to know the calculus of
backpropagation to use it. You need to know it exists and what it
produces: a gradient for every weight.

**EXAMPLE:** Nobody wrote a rule that `q` is usually followed by
`u`. The model learned it because, across 1.1 million characters,
every time it guessed something else after `q`, the loss punished
it, and the weights shifted a little toward `u`. After thousands
of steps, the preference for `u` is baked into the numbers.
That is a neural network learning. The tokenizer, the data loader,
and the loss function did not learn anything — they just did their
jobs around it.

---

## 6. PyTorch in detail — yes, we are using it, and here is exactly what for

### 6a. The short answer

**WHAT:** Yes. The model and its training use PyTorch, and only PyTorch.
`src/01` and `src/12` are plain Python and `src/11` uses NumPy; every other `src` file imports torch.

**WHY:** PyTorch is the tool at the learning stage, like Maven is
the tool at the build stage in your CI/CD pipeline. It does not
change what the model is. It makes building and training it
practical.

**HOW DEEP:** Know the five things PyTorch gives you in this
project, and which file uses each one.

**WHERE TO STOP:** You do not need to know PyTorch's internals.
You need to know what to import, what it does for you, and what
you would have to write by hand without it.

**EXAMPLE:** Maven does not change what your Java code does. It
fetches dependencies, compiles, and packages. PyTorch does not
change what your transformer does. It provides the layers,
computes the gradients, and steps the optimizer.

### 6b. The five things PyTorch provides here

**1. The building blocks — `torch.nn`**

- `nn.Embedding` — the token and position tables.
  Used in `src/02_embeddings.py` and `src/07_model.py`.
- `nn.Linear` — a learned matrix plus a bias. This is the Q/K/V
  projections, the attention output projection, the feed-forward
  layers, and `lm_head`. Used in `src/04_attention.py`,
  `src/05_multihead_and_kv.py`, `src/06_block.py`, and
  `src/07_model.py`.
- `nn.LayerNorm` — the normalisation layer. Used in
  `src/06_block.py`.
- `nn.Dropout` — randomly switches off a fraction of neurons
  during training, to stop memorisation. Used in
  `src/06_block.py`, set by `dropout` in `config.yaml`.
- `nn.Module` — the base class every part of the model inherits
  from. It is what makes `model.parameters()` work — one call
  that lists every weight in the whole model, so the optimizer
  can update them all.

**2. Tensors — the data structure everything runs on**

A tensor is a multi-dimensional array of numbers, like a NumPy
array, but it can run on a GPU and it remembers how it was
computed, so gradients can flow backwards through it. Every
batch, every embedding, every attention score in this project is
a tensor. Shapes like `[batch, time, n_embd]` — `[64, 256, 384]`
here — are the first thing to check when something breaks. If a
shape is wrong, the error is almost always in the stage that
produced that tensor.

**3. Autograd — `loss.backward()`**

**WHAT:** Autograd records every operation the model performs
during the forward pass, then works backwards through that
record to compute the gradient of the loss with respect to every
weight.

**WHY:** Without it, you would have to derive and write the
gradient for every layer by hand — matrix calculus for
attention, for LayerNorm, for the feed-forward, for the
embeddings. That is weeks of work and a rich source of bugs.
With it, you write `loss.backward()` and PyTorch does it.

**HOW DEEP:** Know the three lines that make training work, in
`src/08_train.py`:

```python
optimizer.zero_grad(set_to_none=True)  # clear last step's gradients
loss.backward()                        # compute this step's gradients
optimizer.step()                       # nudge every weight against its gradient
```

**WHERE TO STOP:** You do not need to know how autograd builds
its computation graph. You need to know that forgetting
`zero_grad()` means gradients pile up from previous steps, and
that is one of the first things to check when training misbehaves.

**4. The loss function — `torch.nn.functional`**

`F.cross_entropy` does the four-step loss calculation from
Section 3k in one call: log-softmax, pick the true token,
negate, average. `src/08_train.py` also shows the longhand
version and proves the two agree, so you can see the one-liner
is not magic.

**5. The optimizer — `torch.optim.AdamW`**

`torch.optim.AdamW(model.parameters(), lr=..., weight_decay=...)`
takes the list of all weights from `model.parameters()` and
updates them each step. Adam adapts the step size per weight.
The `W` means weight decay is handled properly, as a separate
pull toward zero, instead of being mixed into the gradient.

### 6c. What you would have to write by hand without PyTorch

**WHAT:** The same model, in plain NumPy, would need you to write:

- Matrix multiplication and addition, with correct shapes, for
  every linear layer.
- Softmax, with the numerical-stability trick (subtract the max
  before exponentiating, or the numbers overflow).
- LayerNorm, by hand, for every vector.
- Backpropagation: the gradient of the loss with respect to every
  weight, through attention, through LayerNorm, through the
  feed-forward, through the embeddings. Each one is a page of
  matrix calculus, and one sign error anywhere silently breaks
  learning.

**WHY this matters:** PyTorch is not a shortcut around
understanding. It is a shortcut around *re-implementing* what
you already understand. You still need to know what a linear
layer does, what softmax does, and what a gradient is. PyTorch
just does the arithmetic for you, correctly, and on a GPU.

**WHERE TO STOP:** You do not need to write a NumPy version to
prove you understand it. Reading the PyTorch version and being
able to say, for each line, "this is a linear layer" or "this is
the loss" is the understanding.

**EXAMPLE:** In CI/CD terms, writing the model in plain NumPy is
like compiling Java by hand with `javac` on every file, in the
right order, with the right classpath, every time. Maven does
that work for you. PyTorch does the equivalent work for a neural
network. The build is the same. The tool does the repetitive,
error-prone part.

### 6d. How to check PyTorch is doing what you think

- Run `python train_gpt.py --tiny` and watch the loss fall from
  about 4.26 to about 3.28. If the loss falls, autograd and the
  optimizer are working.
- Run `python src/08_train.py` on its own. It proves the longhand
  loss and the one-liner agree, and it trains 200 toy steps
  and prints the loss falling well below the random-guessing
  baseline of ln(65) ≈ 4.17.
- If the loss is NaN, or stuck at about 4.2, the first suspects
  are in `TROUBLESHOOTING.md`: learning rate too high, gradients
  not cleared, or a shape mismatch. PyTorch is rarely the problem.
  The config or the data usually is.

---

## How this document fits the template

Change the data tomorrow, and Sections 2 and 3 still apply — the
tokenizer rebuilds, the embeddings resize, the pipeline stays the
same. Change the size in `config.yaml`, and Section 4 still
applies — more blocks, same block design, more capacity. Change
the training budget, and Section 1 still applies — same loop,
different number of steps.

That is the whole point of the template: the stages do not change.
The inputs do.

---

## Sources and honesty notes

- The method follows Andrej Karpathy's "Let's build GPT: from
  scratch, in code, spelled out" (Jan 17, 2023, 1:56:39). Full
  chapter list and link in `VIDEO.md`. This document paraphrases
  the method; it does not reproduce the transcript.
- Numbers used here are the verified numbers from the project:
  Tiny Shakespeare 1,115,394 characters, 65 unique characters;
  default model block 256, batch 64, n_embd 384, n_head 6,
  n_layer 6, dropout 0.2, learning rate 0.0003, 5,000 steps,
  about 10 million parameters, validation loss about 1.48;
  tiny smoke-test model 2 layers, 64 wide, 112,193 parameters,
  20 steps, train loss 4.2579 → 3.2757, validation loss
  4.2584 → 3.3164.
- The BPE trainer is `src/12_bpe_tokenizer.py` (added Dec 27, 2026).
  Switch it on with `vocab_type: bpe` in `config.yaml`.
- Gemma 4 layer counts (50 sliding-window layers, 16 KV heads;
  10 global layers, 4 KV heads) are from Sai's own Oct 3, 2026
  KV-cache calculation, not from this project's code.
- Full 5,000-step training has not been run on this project. The
  tiny smoke test and the 3,000-step `--night` run have
  (validation loss 1.63).
