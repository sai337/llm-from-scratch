"""
10 — Fine-tuning: teaching a trained model something new
=========================================================
Training from scratch (steps 01-08) teaches the model a whole world.
Fine-tuning starts from a model that already knows that world, and
teaches it a NEW corner of it — your emails, your company's docs,
a different author's style.

How it works: it is the SAME training loop as step 08, with three
changes:

  1. Load a checkpoint instead of starting from random weights.
     All the Shakespeare knowledge stays; you only add the new stuff.
  2. Use a LOWER learning rate (e.g. 10x smaller, 3e-5 instead of
     3e-4). A big step would wash away what the model already knows
     ("catastrophic forgetting"). Small steps = gentle adjustment.
  3. Train on a SMALL new dataset, for FEW steps, and watch the
     validation loss on the NEW data. Stop early — a handful of
     epochs is usually enough.

Full fine-tune vs freezing
---------------------------
  * FULL fine-tune (the default here): every weight keeps learning.
    Best results when the new data is reasonably sized (thousands of
    lines) and similar in spirit to the old data.
  * FREEZING: lock the early layers (embeddings + first Blocks) and
    only train the last Block(s) and the lm_head. Use it when the new
    dataset is TINY (hundreds of lines): fewer moving parts means
    less chance of overfitting. Freeze with:
        for p in model.blocks[0].parameters(): p.requires_grad = False
    then build the optimizer from only the parameters that still
    require grad.

When to fine-tune vs train from scratch
----------------------------------------
  * Fine-tune when: the new text is the same KIND of thing (more
    English, a new author, your domain's documents) and you already
    have a trained checkpoint. Faster, cheaper, better.
  * Train from scratch when: the new text is a different world
    (another language, code after prose, DNA sequences), or the old
    model is so small that starting over costs nothing anyway.
"""

import argparse
import pathlib

import torch

import importlib.util


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).parent / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_step07 = _load("step07_model", "07_model.py")
_step08 = _load("step08_train", "08_train.py")
GPTLanguageModel = _step07.GPTLanguageModel
train = _step08.train


def freeze_early_layers(model, n_freeze):
    """Freeze the first `n_freeze` Blocks (and embeddings) in place.

    Frozen weights get requires_grad=False, so the optimizer ignores
    them. Unfreeze everything again with the same call and n_freeze=0.
    """
    for table in (model.token_embedding_table, model.position_embedding_table):
        for p in table.parameters():
            p.requires_grad = n_freeze == 0
    for i, block in enumerate(model.blocks):
        frozen = i < n_freeze
        for p in block.parameters():
            p.requires_grad = not frozen
    return model


def finetune(checkpoint_path, new_data_path, lr=1e-4, max_iters=500, n_freeze=0,
             out_path=None, drop_unknown=False, device="cpu"):
    """Load a checkpoint, train it briefly on new text, save the best result.

    The new text is encoded with the CHECKPOINT's tokenizer, never with a
    vocabulary rebuilt from the new file. If the new file lacked one letter,
    a rebuilt vocabulary would shift every id after it: "e" would silently
    look up the row that was trained as "f".
    """
    model, tokenizer, ckpt = _step08.load_model(checkpoint_path, device)
    text = pathlib.Path(new_data_path).read_text(encoding="utf-8")
    unknown = tokenizer.unknown(text)
    if unknown and not drop_unknown:
        raise SystemExit(f"{len(unknown)} characters the model never saw: {unknown}\n"
                         "Clean the text, pass --drop_unknown to delete them, "
                         "or train from scratch on this data.")
    text = "".join(c for c in text if c not in unknown)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    cfg = dict(ckpt["config"], learning_rate=lr, max_iters=max_iters)
    cfg["eval_interval"] = max(1, min(cfg["eval_interval"], max_iters // 5))
    if n_freeze > 0:
        freeze_early_layers(model, n_freeze)
    return train(model, data[:n], data[n:], cfg, checkpoint_path=out_path, tokenizer=tokenizer)


def demo():
    # Tiny demo: no checkpoint exists yet, so we only show the mechanics.
    torch.manual_seed(0)
    model = GPTLanguageModel(vocab_size=65, block_size=8,
                             n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    total = sum(p.numel() for p in model.parameters())
    freeze_early_layers(model, n_freeze=1)   # freeze embeddings + Block 0
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"total parameters:     {total:,}")
    print(f"trainable after freeze: {trainable:,} "
          f"({100 * trainable / total:.0f}% still learning)")
    print("Freezing shrinks what can move — useful when new data is tiny.")
    print("\nTo actually fine-tune once you have a checkpoint, run")
    print("python src/10_finetune.py --checkpoint checkpoints/model.pt --data my_text.txt")


def main():
    ap = argparse.ArgumentParser(description="Fine-tune a checkpoint on new text.")
    ap.add_argument("--checkpoint", help="leave out for the freezing demo")
    ap.add_argument("--data", help="new .txt file to learn from")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max_iters", type=int, default=500)
    ap.add_argument("--freeze", type=int, default=0, help="freeze this many early Blocks")
    ap.add_argument("--drop_unknown", action="store_true")
    ap.add_argument("--out", default=str(
        pathlib.Path(__file__).parent.parent / "checkpoints" / "model_finetuned.pt"))
    a = ap.parse_args()
    if a.checkpoint is None:
        return demo()
    if a.data is None:
        ap.error("--data is required with --checkpoint")
    torch.manual_seed(1337)
    finetune(a.checkpoint, a.data, a.lr, a.max_iters, a.freeze, a.out,
             a.drop_unknown, _step08.pick_device())
    print(f"best fine-tuned model saved to {a.out}")


if __name__ == "__main__":
    main()
