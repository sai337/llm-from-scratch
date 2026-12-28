"""
11 — The maths from scratch: matmul, softmax, backpropagation
================================================================
Pure Python + NumPy only. NO PyTorch, NO autograd.

WHAT this file is for
---------------------
PyTorch does three pieces of maths for you in this project:
matrix multiplication, softmax, and backpropagation. If you only
ever call them, they stay magic. This file builds each one by hand,
with small numbers you can follow on paper, so you can see what
PyTorch is doing under the hood — and so you can troubleshoot it
when the loss does something strange.

WHY
---
Every layer in the model is one of these three operations, repeated.
If you can do one matmul, one softmax, and one gradient by hand,
you can read every file in src/ and know what each line is doing.

HOW DEEP
--------
Follow the worked examples. Do NOT go deeper yet: no Jacobian
matrices, no second derivatives, no fused kernels. Those come later,
if you ever need them.

WHERE TO STOP
-------------
Stop when you can say, in your own words: "a layer is a matmul
plus a small twist, softmax turns scores into probabilities, and
backprop is the chain rule telling each weight how much it caused
the error." That is enough to build and troubleshoot this model.

CI/CD ANALOGY (the whole file, in one picture)
----------------------------------------------
Think of your old pipeline:
  git clone -> Maven build -> unit tests -> SonarQube -> Docker build
  -> Artifactory -> vulnerability scan -> deploy

  * matmul        = the Maven build step. It TRANSFORMS the input
                    into something new. Raw material in, built
                    artefact out.
  * softmax       = the quality gate. It turns raw scores into a
                    decision: probabilities that add up to 1, so you
                    can pick a winner and measure how confident the
                    model was.
  * backprop      = the feedback loop. A failed test does not just
                    say "build failed" — it tells the developer WHICH
                    line broke. Backprop tells EACH weight how much
                    it contributed to the error, so each weight can
                    be fixed by the right amount.

IS THIS SEQUENCE LIKE A CI/CD PIPELINE? (short answer: yes, with
three differences — full answer is in docs/VISUAL-FLOW.md)
  YES: same stages in the same order every time —
  tokenize -> embed -> blocks -> loss -> backprop -> optimizer
  -> checkpoint -> generate. Each stage has one job and one tool,
  and the output of one stage is the input of the next, exactly
  like git clone -> Maven -> tests -> SonarQube -> Docker ->
  Artifactory -> scan -> deploy.
  DIFFERENCES:
  1. Training is ITERATIVE. The loop runs 5,000 times; a CI/CD
     pipeline runs once per commit.
  2. Loss is a SIGNAL, not a pass/fail gate. A loss of 3.2 is not
     "failed" — it is "better than 4.2, worse than 1.5".
  3. Data changes the MODEL itself, not just the artefact. Bad
     data does not just fail a test — it teaches the model the
     wrong thing.
"""

import math

import numpy as np


# =====================================================================
# 1. MATRIX MULTIPLICATION
# =====================================================================
# WHAT:  A matmul takes a row of the left matrix and a column of the
#        right matrix, multiplies them element by element, and adds
#        the results. That one number is one entry of the answer.
#        Rows meet columns. That is the whole idea.
#
# WHY:   Every neural layer is a matmul. A layer takes an input
#        vector, multiplies it by a weight matrix, and produces an
#        output vector. The weights are what the model learns.
#
# EXAMPLE (work this by hand — every multiplication is shown):
#   A = [[1, 2, 3],      B = [[ 7,  8],
#        [4, 5, 6]]           [ 9, 10],
#                             [11, 12]]
#   A is 2x3, B is 3x2, so the answer is 2x2. The inner sizes (3 and 3)
#   must match — that is the shape rule, and it is the #1 shape error
#   you will hit when you change n_embd or n_head.
#
#   C[0,0] = 1*7 + 2*9 + 3*11  =  7 + 18 + 33 = 58
#   C[0,1] = 1*8 + 2*10 + 3*12 =  8 + 20 + 36 = 64
#   C[1,0] = 4*7 + 5*9 + 6*11  = 28 + 45 + 66 = 139
#   C[1,1] = 4*8 + 5*10 + 6*12 = 32 + 50 + 72 = 154
#
# WHERE IN THIS PROJECT (shapes — read them like a packing list):
#   * Token embedding lookup is NOT a matmul. It is a table lookup:
#     token 10 -> row 10 of a [65, 384] table. No multiplication.
#   * Q / K / V projections ARE matmuls:
#     input [batch, time, 384] x weight [384, 64] -> [batch, time, 64]
#     (one head; 6 heads run in parallel, then join back to 384).
#   * Attention scores ARE a matmul: Q x K-transpose.
#     [batch, heads, time, 64] x [batch, heads, 64, time]
#     -> [batch, heads, time, time] — "how much does each token
#     attend to each earlier token?"
#   * Feed-forward IS a matmul: [batch, time, 384] x [384, 1536],
#     then ReLU, then [batch, time, 1536] x [1536, 384].
#   * lm_head IS a matmul: [batch, time, 384] x [384, 65] -> logits.
#
# WHERE TO STOP: if you can multiply a 2x3 by a 3x2 on paper, you
# understand matmul. You do not need to know how a GPU tiles it.

def matmul_by_hand(A, B):
    """Matrix multiplication written out with plain loops.

    A: list of rows, shape (m, k).  B: shape (k, n).  Returns (m, n).
    """
    m = len(A)
    k = len(A[0])
    n = len(B[0])
    assert len(B) == k, "inner sizes must match: A is %dx%d, B is %dx%d" % (m, k, len(B), n)
    C = [[0.0] * n for _ in range(m)]
    for i in range(m):
        for j in range(n):
            total = 0.0
            for t in range(k):
                total += A[i][t] * B[t][j]
            C[i][j] = total
    return C


# =====================================================================
# 2. SOFTMAX
# =====================================================================
# WHAT:  Softmax turns raw scores (logits) into probabilities that
#        add up to 1. Biggest score -> biggest probability.
#        softmax(z)_i = exp(z_i) / sum(exp(z_j))
#
# WHY:   The model outputs raw scores, which can be any size and do
#        not add up to anything. To pick a next token, and to measure
#        how wrong the model was, you need probabilities.
#
# EXAMPLE: scores [2.0, 1.0, 0.1]
#   exp:  e^2.0 = 7.389,  e^1.0 = 2.718,  e^0.1 = 1.105
#   sum:  7.389 + 2.718 + 1.105 = 11.212
#   probs: 7.389/11.212 = 0.659,  2.718/11.212 = 0.242,
#          1.105/11.212 = 0.099   (they add up to 1.000)
#
# WHY SUBTRACT THE MAX FIRST (numerical stability):
#   exp(1000) overflows — the computer cannot store it. So first
#   subtract the biggest score: [2.0, 1.0, 0.1] -> [0.0, -1.0, -1.9].
#   exp: 1.000, 0.368, 0.150; sum 1.518; probs 0.659, 0.242, 0.099.
#   Same answer, no overflow. This is what every real softmax does.
#
# LOG_SOFTMAX: same thing, then take the log. log-probabilities are
#   what the cross-entropy loss actually uses (see 08_train.py).
#
# WHERE IT IS USED TWICE IN THIS MODEL:
#   1. Inside attention: scores between tokens -> attention weights.
#      "How much should this token listen to that token?"
#   2. At the end: lm_head logits (65 scores) -> probabilities for
#      the next character. Highest probability = best guess.
#
# WHERE TO STOP: if you can turn [2, 1, 0.1] into [0.66, 0.24, 0.10]
# on paper, you understand softmax.

def softmax(scores):
    """Scores -> probabilities. Subtracts the max first, for stability."""
    scores = np.asarray(scores, dtype=float)
    shifted = scores - np.max(scores)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def log_softmax(scores):
    """Scores -> log-probabilities (what the loss uses)."""
    scores = np.asarray(scores, dtype=float)
    shifted = scores - np.max(scores)
    return shifted - math.log(float(np.sum(np.exp(shifted))))


# =====================================================================
# 3. BACKPROPAGATION BY HAND
# =====================================================================
# WHAT:  Backprop answers one question for EVERY weight: "how much
#        did YOU contribute to the error?" Then each weight is moved
#        a little in the direction that reduces the error.
#
# WHY:   A model has ~10 million weights. You cannot guess which ones
#        to change. Backprop computes the gradient — the exact
#        "blame" for each weight — using the chain rule.
#
# THE CHAIN RULE, IN PLAIN WORDS:
#   If loss depends on y, and y depends on W, then
#   dL/dW = dL/dy  x  dy/dW.
#   "How much the loss moves when y moves" times "how much y moves
#   when W moves" = "how much the loss moves when W moves."
#   That is all backprop is: the chain rule, applied layer by layer,
#   backwards, from the loss to the first embedding.
#
# WORKED EXAMPLE (follow every number):
#   One linear layer:  y = W . x + b,   loss = (y - target)^2
#   x      = [1.0, 2.0]          (the input)
#   W      = [0.5, -0.2]         (the weights — what we are learning)
#   b      = 0.1                 (the bias)
#   target = 1.0
#
#   Forward:
#     y    = 0.5*1.0 + (-0.2)*2.0 + 0.1 = 0.5 - 0.4 + 0.1 = 0.2
#     loss = (0.2 - 1.0)^2 = (-0.8)^2 = 0.64
#
#   Backward (chain rule, one step at a time):
#     dL/dy = 2 * (y - target) = 2 * (-0.8) = -1.6
#       ("the loss falls fastest if y goes UP" — negative gradient
#        means: increase y to reduce the loss.)
#     dy/dW = x = [1.0, 2.0]    (y moves with W exactly as x does)
#     dL/dW = dL/dy * dy/dW = -1.6 * [1.0, 2.0] = [-1.6, -3.2]
#     dL/db = dL/dy * 1 = -1.6
#
#   Update (gradient descent, learning rate lr = 0.1):
#     W_new = W - lr * dL/dW = [0.5, -0.2] - 0.1 * [-1.6, -3.2]
#           = [0.5 + 0.16, -0.2 + 0.32] = [0.66, 0.12]
#     b_new = 0.1 - 0.1 * (-1.6) = 0.26
#
#   Check — forward again with the new weights:
#     y_new  = 0.66*1.0 + 0.12*2.0 + 0.26 = 1.16
#     loss   = (1.16 - 1.0)^2 = 0.0256   (was 0.64 — learning worked)
#
#   That is ONE learning step. The real model does this 5,000 times,
#   on 64 sequences at once, for ~10 million weights — same maths,
#   bigger matrices.
#
# CROSS-ENTROPY SHORTCUT (the loss this project actually uses):
#   When softmax and cross-entropy are combined, the gradient has a
#   beautifully simple form:
#       dL/dlogits = probabilities - one_hot(target)
#   Example: logits [2.0, 1.0], target = class 0.
#   probs = [0.731, 0.269]; one_hot = [1, 0];
#   gradient = [0.731 - 1, 0.269 - 0] = [-0.269, 0.269].
#   Read it as: "push logit 0 UP (it was right but not confident
#   enough) and push logit 1 DOWN." That is the whole learning signal.
#
# WHAT PyTorch DOES: loss.backward() runs this chain rule backwards
#   through every layer — lm_head, blocks, attention, embeddings —
#   and fills in .grad for every weight. optimizer.step() then does
#   W = W - lr * grad for all of them at once (AdamW, used here, also
#   adapts the step per weight and adds weight decay). This file shows what
#   it is doing under the hood for ONE weight; PyTorch does it for
#   ~10 million, automatically.
#
# WHERE TO STOP: if you can do the [0.5, -0.2] example above on
# paper, you understand backprop. You do not need Jacobians.

def linear_forward(x, W, b):
    """y = W . x + b for one output. x, W: 1-D arrays; b: float."""
    return float(np.dot(W, x) + b)


def mse_loss(y, target):
    """Loss = (y - target)^2."""
    return float((y - target) ** 2)


def linear_backward(x, y, target):
    """Hand-computed gradients for y = W.x + b, loss = (y-target)^2.

    Returns (dL/dW, dL/db). Chain rule: dL/dW = dL/dy * dy/dW,
    and dy/dW = x, dy/db = 1.
    """
    dL_dy = 2.0 * (y - target)
    dL_dW = dL_dy * np.asarray(x, dtype=float)
    dL_db = dL_dy
    return dL_dW, dL_db


def finite_difference_check(x, W, b, target, eps=1e-5):
    """Check a hand gradient by perturbing one weight at a time.

    dL/dW[i] ~= (loss(W[i]+eps) - loss(W[i]-eps)) / (2*eps).
    If the hand gradient is right, the two agree to ~1e-6.
    """
    hand_dW, _ = linear_backward(x, linear_forward(x, W, b), target)
    numeric = np.zeros_like(W, dtype=float)
    for i in range(len(W)):
        W_plus = W.copy()
        W_plus[i] += eps
        W_minus = W.copy()
        W_minus[i] -= eps
        loss_plus = mse_loss(linear_forward(x, W_plus, b), target)
        loss_minus = mse_loss(linear_forward(x, W_minus, b), target)
        numeric[i] = (loss_plus - loss_minus) / (2.0 * eps)
    return hand_dW, numeric


# =====================================================================
# DEMO — run this file and watch every number
# =====================================================================

if __name__ == "__main__":
    print("=" * 64)
    print("1. MATRIX MULTIPLICATION — by hand")
    print("=" * 64)
    A = [[1, 2, 3], [4, 5, 6]]
    B = [[7, 8], [9, 10], [11, 12]]
    print("A (2x3) =", A)
    print("B (3x2) =", B)
    print("C[0,0] = 1*7 + 2*9 + 3*11  = 58")
    print("C[0,1] = 1*8 + 2*10 + 3*12 = 64")
    print("C[1,0] = 4*7 + 5*9 + 6*11  = 139")
    print("C[1,1] = 4*8 + 5*10 + 6*12 = 154")
    C_hand = matmul_by_hand(A, B)
    C_np = np.matmul(np.array(A), np.array(B)).tolist()
    print("by hand:", C_hand)
    print("numpy  :", C_np)
    print("match:", C_hand == C_np)
    print()
    print("Shapes in this project: Q/K/V projection is")
    print("  [batch, time, 384] x [384, 64] -> [batch, time, 64]")
    print("  (one head; 6 heads run in parallel, then join to 384).")
    print("  Token embedding lookup is NOT a matmul — it is a table row.")

    print()
    print("=" * 64)
    print("2. SOFTMAX — scores to probabilities")
    print("=" * 64)
    scores = [2.0, 1.0, 0.1]
    print("scores:", scores)
    print("exp:    e^2.0=7.389, e^1.0=2.718, e^0.1=1.105; sum=11.212")
    probs = softmax(scores)
    print("probs: ", [round(float(p), 3) for p in probs], " sum =", round(float(np.sum(probs)), 3))
    print("log_softmax:", [round(float(v), 3) for v in log_softmax(scores)])
    print("Used twice: (1) attention weights, (2) final logits ->")
    print("next-character probabilities (65 scores -> 65 probs).")

    print()
    print("=" * 64)
    print("3. BACKPROPAGATION — by hand, one layer")
    print("=" * 64)
    x = np.array([1.0, 2.0])
    W = np.array([0.5, -0.2])
    b = 0.1
    target = 1.0
    lr = 0.1
    y = linear_forward(x, W, b)
    loss = mse_loss(y, target)
    print(f"x={x.tolist()}, W={W.tolist()}, b={b}, target={target}")
    print(f"forward: y = 0.5*1.0 + (-0.2)*2.0 + 0.1 = {y}")
    print(f"loss    = (0.2 - 1.0)^2 = {loss}")
    dW, db = linear_backward(x, y, target)
    print(f"dL/dy = 2*(0.2-1.0) = -1.6")
    print(f"dL/dW = -1.6 * [1.0, 2.0] = {dW.tolist()}")
    print(f"dL/db = {db}")
    W_new = W - lr * dW
    b_new = b - lr * db
    y_new = linear_forward(x, W_new, b_new)
    loss_new = mse_loss(y_new, target)
    print(f"update (lr=0.1): W -> {W_new.tolist()}, b -> {b_new:.2f}")
    print(f"forward again: y = {y_new:.2f}, loss = {loss_new:.4f}  (was 0.64)")

    print()
    print("Cross-entropy shortcut: logits [2.0, 1.0], target class 0")
    p = softmax([2.0, 1.0])
    grad = p - np.array([1.0, 0.0])
    print(f"  probs = {[round(float(v), 3) for v in p]}")
    print(f"  dL/dlogits = probs - one_hot = {[round(float(v), 3) for v in grad]}")
    print("  Read it as: push logit 0 UP, push logit 1 DOWN.")

    print()
    print("Finite-difference check (perturb one weight by 1e-5):")
    hand, numeric = finite_difference_check(x, W, b, target)
    print(f"  hand gradient:    {hand.tolist()}")
    print(f"  numeric gradient: {[round(float(v), 4) for v in numeric]}")
    print(f"  max difference: {float(np.max(np.abs(hand - numeric))):.2e}")
    print("  CHECK PASSED" if float(np.max(np.abs(hand - numeric))) < 1e-4 else "  CHECK FAILED")

    print()
    print("PyTorch does the same for ~10M weights at once:")
    print("  loss.backward()  = this chain rule, backwards, every layer.")
    print("  optimizer.step() = W = W - lr * grad, plus AdamW's refinements.")
