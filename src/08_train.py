"""
08 — Training loop: how the model actually learns
=================================================
Training is a loop with four moves, repeated max_iters times:

  1. FORWARD: feed a batch through the model, get logits.
  2. LOSS: how wrong were the predictions? (cross-entropy, below)
  3. BACKWARD: loss.backward() works out how every weight contributed
     to the error — the gradient for each weight.
  4. STEP: the optimizer nudges every weight a little against its
     gradient. Repeat. The model gets slightly less wrong each time.

The loss, worked out step by step (cross-entropy)
-------------------------------------------------
At ONE position the model outputs `logits`: 65 raw scores, one per
character. The true next character is `target`, say token 20.

  Step 1 — log_softmax: turn scores into log-probabilities.
      log_probs = log( softmax(logits) )
      Now every number is <= 0, and they behave like probabilities
      in log space: more negative = "model thinks this is unlikely".

  Step 2 — pick the target: take the log-probability of the TRUE token.
      log_prob_of_truth = log_probs[target]     (a single number)

  Step 3 — negative: the loss for this position is -log_prob_of_truth.
      If the model gave the true token 90% probability, loss = -log(0.9)
      = 0.11 (small — good). If it gave it 1%, loss = -log(0.01) = 4.6
      (big — bad). Confidently wrong is punished hardest.

  Step 4 — mean: average that number over every position in the batch.
      That average is THE loss for this step.

In code, PyTorch's F.cross_entropy does all four steps in one call —
the function below shows the longhand version first, then the
one-liner, so you can see they are the same thing.

The other ingredients:
  * AdamW: the optimizer. Adam adapts the step size per weight
    (weights with noisy gradients get smaller steps); the W means
    weight decay is handled properly. lr = how big a step to take.
  * Weight decay: a gentle pull of every weight toward zero, which
    stops weights growing wild and memorising the training set.
  * Gradient clipping: if the gradients explode (one weird batch),
    scale them back down to a max size (grad_clip) before stepping.
  * eval_loss: every eval_interval steps, pause training and measure
    the average loss on train AND validation data. The validation loss
    is the honest number — it uses text the model never trained on.
  * Checkpoints: save the model's weights (and the step number) to a
    file so you can stop, resume, or generate text later.

When to stop (max_iters, and the signs that matter more):
  * Loss stops falling and sits flat for a long while -> it has learned
    what it can at this size; more steps give little.
  * Validation loss starts RISING while training loss keeps falling ->
    OVERFITTING: the model is memorising the training text instead of
    learning the patterns. Stop, or add dropout / more data.
  * Otherwise, just let max_iters run out. A loss around 1.5 on Tiny
    Shakespeare means readable-ish text; near 2.5 is still gibberish
    with the right shape; a TRAINING loss below 1.0 on this small
    file usually means memorising, not better writing.
"""

import math
import pathlib
import time

import torch
import torch.nn.functional as F

import importlib.util


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).parent / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_step01 = _load("step01_tokenizer", "01_tokenizer.py")
_step12 = _load("step12_bpe", "12_bpe_tokenizer.py")
_step03 = _load("step03_data", "03_data_loader.py")
_step07 = _load("step07_model", "07_model.py")
get_batch = _step03.get_batch
GPTLanguageModel = _step07.GPTLanguageModel


def cross_entropy_longhand(logits, targets):
    """The loss, written out step by step so you can see each move.

    logits:  [batch, time, vocab] raw scores
    targets: [batch, time]        true next token at each position
    Returns the mean negative log-probability of the true tokens.
    """
    batch, time, vocab = logits.shape
    logits_flat = logits.view(batch * time, vocab)     # flatten positions
    targets_flat = targets.view(batch * time)

    log_probs = F.log_softmax(logits_flat, dim=-1)     # step 1: log-probs
    picked = log_probs.gather(1, targets_flat[:, None])  # step 2: true token only
    loss = -picked.mean()                              # steps 3+4: negate, average
    return loss


def compute_loss(model, idx, targets):
    """The one-liner used in training — identical to the longhand above."""
    logits = model(idx)
    batch, time, vocab = logits.shape
    return F.cross_entropy(logits.view(batch * time, vocab),
                           targets.view(batch * time))


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg):
    """Average loss over eval_iters batches, on train and on validation."""
    device = next(model.parameters()).device
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg["eval_iters"])
        for k in range(cfg["eval_iters"]):
            x, y = get_batch(data, cfg["block_size"], cfg["batch_size"], device)
            losses[k] = compute_loss(model, x, y).item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(model, optimizer, step, path, cfg=None, tokenizer=None, val_loss=None):
    """Save the weights PLUS everything needed to rebuild the model later:
    the config (its shape) and the tokenizer (which id means which letter).
    Weights without those two are a jar with no manifest."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "config": dict(cfg or {}),
        "tokenizer": tokenizer.to_dict() if tokenizer else None,
        "val_loss": val_loss,
    }, path)


def load_checkpoint(model, optimizer, path):
    """Load a checkpoint back into a model. Returns the step it was saved at."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt.get("step", 0)


def pick_device():
    """GPU if there is one (NVIDIA, then Apple), otherwise CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(path, device="cpu"):
    """Rebuild the exact model a checkpoint came from.

    Returns (model, tokenizer, ckpt). config.yaml is not read."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if not ckpt.get("config") or not ckpt.get("tokenizer"):
        raise SystemExit(f"{path} has no config/tokenizer inside (old format). Retrain it.")
    saved = ckpt["tokenizer"]
    tokenizer = (_step12.BPETokenizer.from_dict(saved) if saved["type"] == "bpe"
                 else _step01.CharTokenizer(saved["chars"]))
    c = ckpt["config"]
    model = GPTLanguageModel(len(tokenizer), c["block_size"], c["n_embd"],
                             c["n_head"], c["n_layer"], c["dropout"],
                             c.get("n_kv_heads"))
    model.load_state_dict(ckpt["model_state"])
    model.use_fused_attention(c.get("fused_attention", 0))
    return model.to(device), tokenizer, ckpt


def train(model, train_data, val_data, cfg, checkpoint_path=None, log=print, tokenizer=None):
    """The full training loop. Returns the trained model.

    The checkpoint is written only when validation loss IMPROVES, so the
    file on disk is always the best model so far, not merely the last one.
    """
    if cfg["max_iters"] < 1:
        raise SystemExit("max_iters must be at least 1.")
    for name, data in [("train", train_data), ("val", val_data)]:
        if len(data) <= cfg["block_size"] + 1:
            raise SystemExit(f"{name} split has {len(data)} tokens but block_size is "
                             f"{cfg['block_size']}: use more text or a smaller block_size.")
    device = next(model.parameters()).device
    best = float("inf")
    started = time.time()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg["learning_rate"],
                                  weight_decay=cfg.get("weight_decay", 0.01))
    for step in range(cfg["max_iters"]):
        # 1) a fresh random batch every step
        x, y = get_batch(train_data, cfg["block_size"], cfg["batch_size"], device)

        # 2) forward + loss
        loss = compute_loss(model, x, y)

        # 3) backward: clear old gradients, compute new ones
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # 4) clip runaway gradients, then step the optimizer
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
        optimizer.step()

        # 5) every so often, report the honest (validation) loss
        #    ("step 0" is printed after the first update, not before it)
        if step % cfg["eval_interval"] == 0 or step == cfg["max_iters"] - 1:
            losses = estimate_loss(model, train_data, val_data, cfg)
            log(f"step {step:5d} | train loss {losses['train']:.4f} "
                f"| val loss {losses['val']:.4f} | {time.time() - started:.0f}s")

            if not math.isfinite(losses["val"]):
                raise SystemExit("Loss is not a number any more: training blew up. "
                                 "Lower the learning rate (see TROUBLESHOOTING.md).")

            # 6) keep the checkpoint only if this is the best model so far
            if checkpoint_path and losses["val"] < best:
                best = losses["val"]
                save_checkpoint(model, optimizer, step, checkpoint_path,
                                cfg, tokenizer, best)
    return model


if __name__ == "__main__":
    # Tiny demo: prove the loss maths, then train 200 toy steps.
    torch.manual_seed(0)
    # Longhand vs one-liner must agree:
    logits = torch.randn(2, 3, 65)
    targets = torch.randint(0, 65, (2, 3))
    a = cross_entropy_longhand(logits, targets)
    b = F.cross_entropy(logits.view(-1, 65), targets.view(-1))
    print(f"longhand loss: {a.item():.4f} | one-liner loss: {b.item():.4f} "
          f"| match: {torch.allclose(a, b)}")

    # A random model scores ~ln(65) = 4.17 (pure guessing over 65 chars).
    model = GPTLanguageModel(vocab_size=65, block_size=8,
                             n_embd=32, n_head=4, n_layer=1, dropout=0.0)
    text = "To be, or not to be, that is the question. " * 200
    data = torch.tensor([ord(c) % 65 for c in text], dtype=torch.long)
    cfg = {"block_size": 8, "batch_size": 4, "learning_rate": 1e-3,
           "weight_decay": 0.01, "max_iters": 200, "eval_interval": 50,
           "eval_iters": 20, "grad_clip": 1.0}
    train(model, data, data, cfg, checkpoint_path=None)
    print("200 steps done. From random guessing (about 4.17) to well below it: that is learning.")
