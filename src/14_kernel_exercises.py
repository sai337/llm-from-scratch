"""
14 — Your turn: write three kernels
====================================
Replace each `TODO` line, then run:  python src/14_kernel_exercises.py
It compares your answers with PyTorch. Look back at 13 as often as you like.
Solutions are at the end of GPU-CORES-AND-KERNELS.md.
"""

import importlib.util
import pathlib

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location(
    "step13", pathlib.Path(__file__).parent / "13_gpu_kernels.py")
_s13 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s13)
wp = _s13.wp


# 1. MAP: residual connection, out = x + fx
@wp.kernel
def residual(x: wp.array(dtype=float), fx: wp.array(dtype=float),
             out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = 0.0  # TODO


# 2. ROW REDUCE: LayerNorm without the learned scale and shift.
#    One thread per row: mean, then variance, then (x - mean) / sqrt(var + 1e-5)
@wp.kernel
def layernorm(x: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    r = wp.tid()
    n = x.shape[1]
    for c in range(n):
        out[r, c] = 0.0  # TODO (you will need more lines and more loops)


# 3. GATHER: embedding lookup, out[t] = table[ids[t]]
#    Launched with dim=(tokens, width), so you get two thread ids.
@wp.kernel
def embedding(table: wp.array2d(dtype=float), ids: wp.array(dtype=int),
              out: wp.array2d(dtype=float)):
    t, c = wp.tid()
    out[t, c] = 0.0  # TODO


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda:0" if wp.get_cuda_device_count() else "cpu"
    a, b, x = torch.randn(100), torch.randn(100), torch.randn(8, 16)
    ids = torch.randint(0, 8, (20,), dtype=torch.int32)
    A = lambda t: _s13.arr(t, dev)
    o1 = wp.zeros(100, dtype=float, device=dev)
    o2 = wp.zeros((8, 16), dtype=float, device=dev)
    o3 = wp.zeros((20, 16), dtype=float, device=dev)
    wp.launch(residual, dim=100, inputs=[A(a), A(b)], outputs=[o1], device=dev)
    wp.launch(layernorm, dim=8, inputs=[A(x)], outputs=[o2], device=dev)
    wp.launch(embedding, dim=(20, 16), inputs=[A(x), wp.array(ids.numpy(), dtype=int, device=dev)],
              outputs=[o3], device=dev)
    _s13.check("1 residual", o1, a + b)
    _s13.check("2 layernorm", o2, F.layer_norm(x, (16,)))
    _s13.check("3 embedding", o3, x[ids.long()])
