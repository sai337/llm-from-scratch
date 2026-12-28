# What changed

**Code**
- `src/09_generate.py` and `src/10_finetune.py` take the options the docs promised. Before, they ignored them and ran a demo.
- Fine-tuning uses the checkpoint's own tokenizer. Before, it rebuilt the vocabulary from the new file, which could silently shift every id.
- Checkpoints store config + tokenizer, and only the best validation loss is kept (before: always the last). If the loss becomes NaN, training stops with a message.
- The GPU (CUDA / Apple) is really used. Before, nothing moved to it.
- New `--night` profile for CPUs, and `fused_attention` setting.
- BPE is connected: `vocab_type: bpe`. Before, that setting did nothing. Also fixed: ties, and two tokens could share one id.
- `top_k` 0 or very large, `temperature` 0, `freeze_early_layers(model, 0)`, running from another folder, and data without a capital `T` all work.
- New: `src/13_gpu_kernels.py`, `src/14_kernel_exercises.py`, `GPU-CORES-AND-KERNELS.md`, `visuals/gpu-kernel-visual.html`.
- New: `.kiro/steering/project.md`, so the Kiro agent works one step at a time and stops for review.
- New: `PROGRESS.md`, `LEARNING-LOG.md` and `REVIEW-NOTES.md` track the work between machines and reviews.
- New: `.githooks/pre-push` stops a push that contains private words or keys.

**Docs**
- `VIDEO.md`: 23 of the 30 chapter titles were wrong. Now taken from the video description.
- Token ids for "To be" are 32, 53, 1, 40, 43. ReLU, not GELU. `lm_head` is not tied. GQA/MQA are implemented. Norm comes before attention, not after.
- Troubleshooting: unshifted targets make loss fall to ~0; unrelated targets stop at ~3.3.
- An untrained model scores about 4.35, not 4.17 or 4.7.
- Full config on a CPU: about 13 hours, not tens of minutes.

**Still open:** no KV cache in generation; training cannot resume; the full 10.8M model has not been trained; nothing here has run on a physical GPU.
