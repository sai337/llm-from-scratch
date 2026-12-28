#!/usr/bin/env python3
"""
train_gpt.py — end-to-end: train the tiny GPT and generate a sample
=====================================================================
Usage (from the project root):
    python train_gpt.py           # full run from config.yaml (5000 steps)
    python train_gpt.py --night   # one-evening run, sized for a CPU
    python train_gpt.py --tiny    # 20-step smoke test, tiny model, CPU

What it does:
  1. Reads config.yaml (with a small built-in parser — no PyYAML needed).
  2. Loads the text, builds the vocabulary (char or BPE).
  3. Builds the GPT model from src/07_model.py.
  4. Trains it with the loop from src/08_train.py, printing the loss.
  5. Saves a checkpoint to checkpoints/model.pt.
  6. Generates a sample of text and prints it.

Everything here is wiring — the teaching lives in src/01..14.
"""

import argparse
import importlib.util
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))   # so `src` is importable from the project root


def _load(name, filename):
    """Load one of the numbered step files by path (their names start
    with a digit, so Python cannot import them normally)."""
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "src" / filename
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_config(path, profile=None):
    """A tiny YAML reader for this project's simple config file.

    Handles flat `key: value` lines, `#` comments, and nested
    profile sections (`tiny:`, `night:`). Values become int, float, or string.
    """
    cfg, section = {}, None
    for raw in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()   # strip comments
        if not line.strip():
            continue
        if not line.startswith((" ", "\t")) and line.rstrip().endswith(":"):
            section = line.strip()[:-1]        # e.g. "tiny:"
            cfg.setdefault(section, {})
            continue
        if ":" not in line:
            continue
        if not line.startswith((" ", "\t")):
            section = None                     # back to the main settings
        key, _, value = line.strip().partition(":")
        value = value.strip()
        try:
            parsed = int(value)
        except ValueError:
            try:
                parsed = float(value)
            except ValueError:
                parsed = {"true": 1, "false": 0}.get(value.lower(), value)
        target = cfg[section] if section else cfg
        target[key.strip()] = parsed
    profiles = {k: v for k, v in cfg.items() if isinstance(v, dict)}
    cfg = {k: v for k, v in cfg.items() if not isinstance(v, dict)}
    if profile:
        cfg.update(profiles[profile])          # profile overrides defaults
    return cfg


def main():
    args = argparse.ArgumentParser(description="Train the tiny GPT.")
    args.add_argument("--tiny", action="store_true",
                      help="20-step smoke test on a tiny model (CPU)")
    args.add_argument("--night", action="store_true",
                      help="one-evening run sized for a laptop CPU")
    args = args.parse_args()
    profile = "tiny" if args.tiny else "night" if args.night else None

    cfg = load_config(ROOT / "config.yaml", profile)
    data_path = ROOT / cfg["data_path"]        # works from any folder
    print("config:", {k: cfg[k] for k in
                      ("block_size", "batch_size", "n_embd", "n_head",
                       "n_layer", "max_iters", "learning_rate")})

    step01 = _load("step01_tokenizer", "01_tokenizer.py")
    step03 = _load("step03_data", "03_data_loader.py")
    step07 = _load("step07_model", "07_model.py")
    step08 = _load("step08_train", "08_train.py")
    step12 = _load("step12_bpe", "12_bpe_tokenizer.py")
    step09 = _load("step09_generate", "09_generate.py")

    # --- data + vocabulary (steps 01 and 03) ---
    text, chars, _, _ = step01.load_vocab(data_path)
    if cfg["vocab_type"] == "bpe":
        tokenizer = step12.BPETokenizer.load(ROOT / cfg["bpe_vocab_path"])
        if tokenizer.unknown(text):
            raise SystemExit("The BPE vocabulary was made from other text. Run "
                             "src/12_bpe_tokenizer.py on this data first.")
    elif cfg["vocab_type"] == "char":
        tokenizer = step01.CharTokenizer(chars)
    else:
        raise SystemExit("vocab_type must be char or bpe")
    vocab_size = len(tokenizer)
    print(f"data: {len(text):,} chars, vocab size {vocab_size}")
    train_data, val_data = step03.load_data(data_path, tokenizer=tokenizer)

    # --- model (step 07) ---
    torch.manual_seed(1337)
    model = step07.GPTLanguageModel(
        vocab_size=vocab_size,
        block_size=cfg["block_size"],
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        n_layer=cfg["n_layer"],
        dropout=cfg["dropout"],
        n_kv_heads=cfg.get("n_kv_heads"),
    )
    device = step08.pick_device()
    model = model.to(device).use_fused_attention(cfg.get("fused_attention", 0))
    print(f"model parameters: {model.count_parameters():,} on {device}")
    if device == "cpu" and model.count_parameters() > 3_000_000:
        print("WARNING: this size on a CPU takes many hours. Try --night.")

    # --- train (step 08) ---
    checkpoint = ROOT / "checkpoints" / "model.pt"
    step08.train(model, train_data, val_data, cfg, checkpoint_path=checkpoint,
                 tokenizer=tokenizer)
    model, tokenizer, best = step08.load_model(checkpoint, device)   # sample from the BEST model
    print(f"best checkpoint: step {best['step']}, val loss {best['val_loss']:.4f} -> {checkpoint}")

    # --- generate a sample (step 09) ---
    start = train_data[:1].view(1, 1).to(device)   # the first token of the data
    out = step09.generate(model, start, max_new_tokens=200,
                          temperature=0.8, top_k=40)
    print("\n--- sample ---")
    print(tokenizer.decode(out[0].tolist()))
    print("--------------")


if __name__ == "__main__":
    main()
