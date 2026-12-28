"""
13 — GPU cores and kernels: what actually runs your model
==========================================================
WHAT
----
A KERNEL is a small function that thousands of threads run at once.
Every thread runs the same code; its thread id tells it which piece of
the answer is its job. (Nothing to do with the Linux kernel.)

    CPU thinking:  for i in range(1000): out[i] = a[i] + b[i]
    GPU thinking:  launch 1000 threads; thread i does out[i] = a[i] + b[i]

The loop disappears. That is the whole mental shift.

WHY
---
`q @ k` in 05 is not run by Python. PyTorch picks a ready-made kernel and
launches it. "Slow" or "out of memory" on a GPU is nearly always about
which kernels ran, how often, and how much memory they moved.

THE HARDWARE, smallest to biggest (NVIDIA words)
    thread        one copy of the kernel, with one id
    warp          32 threads that step together, same instruction
    thread block  a team of threads (up to 1024) sharing fast memory
    SM            the "real core": runs whole blocks, holds shared memory
    GPU           many SMs + big, slower global memory (the "24 GB")
A "CUDA core" is one arithmetic lane inside an SM, much simpler than a
CPU core. Compare SMs with CPU cores, not CUDA cores with CPU cores.

HOW
---
This file uses NVIDIA Warp (confusingly, also called "warp"): you write a
kernel in Python and it is compiled for the CPU or for an NVIDIA GPU. With
no GPU, everything here still runs and gives the same answers. On the CPU
the threads run one after another, so you learn the CODE, not the speed.

    pip install warp-lang
    python src/13_gpu_kernels.py            # all the kernels
    python src/13_gpu_kernels.py --profile  # what PyTorch runs for one step

WHERE TO STOP
-------------
Stop when you can write kernel 2 (matmul) from a blank page and say why
kernel 5 needs less memory than kernels 2+3+4. You do not need CUDA C++ yet.
"""

import argparse
import importlib.util
import math
import pathlib

import numpy as np
import torch
import torch.nn.functional as F

try:
    import warp as wp
except ImportError:
    raise SystemExit("This step needs one extra package: pip install warp-lang")

wp.config.log_level = wp.LOG_ERROR   # hide the start-up messages


# --- Kernel 1: MAP. One thread per number, nobody talks to anybody. -------
@wp.kernel
def relu_kernel(x: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()                       # "which thread am I?"
    out[i] = wp.max(x[i], 0.0)         # same line for all: no divergence


# --- Kernel 2: MATMUL. One thread per OUTPUT cell. ------------------------
@wp.kernel
def matmul_kernel(a: wp.array2d(dtype=float), b: wp.array2d(dtype=float),
                  out: wp.array2d(dtype=float)):
    i, j = wp.tid()                    # my cell of the answer
    total = float(0.0)
    for k in range(a.shape[1]):        # row i of a meets column j of b
        total += a[i, k] * b[k, j]
    out[i, j] = total


# --- Kernel 3: CAUSAL MASK + SCALE. ---------------------------------------
@wp.kernel
def mask_kernel(scores: wp.array2d(dtype=float), scale: float,
                out: wp.array2d(dtype=float)):
    t, s = wp.tid()
    # select() computes both sides and picks one. An if/else would also work,
    # but a warp whose 32 threads disagree must walk BOTH paths (divergence).
    out[t, s] = wp.where(s <= t, scores[t, s] * scale, -1.0e30)


# --- Kernel 4: SOFTMAX. One thread per ROW, because a row must agree. -----
@wp.kernel
def softmax_kernel(x: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    r = wp.tid()
    biggest = float(-1.0e30)
    for c in range(x.shape[1]):
        biggest = wp.max(biggest, x[r, c])
    total = float(0.0)
    for c in range(x.shape[1]):
        e = wp.exp(x[r, c] - biggest)
        out[r, c] = e
        total += e
    for c in range(x.shape[1]):
        out[r, c] = out[r, c] / total


# --- Kernel 5: FUSED ATTENTION. Steps 2+3+4+2 in one kernel. --------------
# One thread per token. The [T, T] score matrix is never stored: each score
# is computed, used, and thrown away. Not storing T x T is the memory half of
# the FlashAttention idea. The real one also works in tiles sized to fit the
# SM's fast shared memory, which this teaching version does not do.
@wp.kernel
def fused_attention_kernel(q: wp.array2d(dtype=float), k: wp.array2d(dtype=float),
                           v: wp.array2d(dtype=float), scale: float,
                           out: wp.array2d(dtype=float)):
    t = wp.tid()
    dim = q.shape[1]
    biggest = float(-1.0e30)
    for s in range(t + 1):             # the causal mask is just the loop end
        score = float(0.0)
        for h in range(dim):
            score += q[t, h] * k[s, h]
        biggest = wp.max(biggest, score * scale)
    total = float(0.0)
    for h in range(dim):
        out[t, h] = 0.0
    for s in range(t + 1):
        score = float(0.0)
        for h in range(dim):
            score += q[t, h] * k[s, h]
        w = wp.exp(score * scale - biggest)
        total += w
        for h in range(dim):
            out[t, h] = out[t, h] + w * v[s, h]
    for h in range(dim):
        out[t, h] = out[t, h] / total


# --- Kernel 6: REDUCE. Many threads, ONE result: the classic trap. --------
@wp.kernel
def sum_kernel(x: wp.array(dtype=float), total: wp.array(dtype=float)):
    # total[0] = total[0] + x[i] would be a RACE: two threads read the same
    # old value and one update is lost. atomic_add makes them take turns.
    # A CPU runs threads in order and would hide that bug. A GPU would not.
    wp.atomic_add(total, 0, x[wp.tid()])


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).parent / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(name, mine, reference):
    """Compare a kernel's answer with PyTorch's."""
    if isinstance(mine, wp.array):
        mine = mine.numpy()
    gap = float(np.abs(np.asarray(mine) - reference.detach().numpy()).max())
    print(f"  {'PASS' if gap < 1e-4 else 'FAIL'}  {name:<34} biggest gap {gap:.1e}")
    return gap < 1e-4


def arr(t, dev):
    t = t.detach().contiguous().numpy()
    return wp.array(t, dtype=float, device=dev)


def run_kernels(dev):
    torch.manual_seed(0)
    T, H = 32, 16
    ok = []
    print("\nEach kernel against PyTorch:")

    x = torch.randn(1000)
    out = wp.zeros(1000, dtype=float, device=dev)
    wp.launch(relu_kernel, dim=1000, inputs=[arr(x, dev)], outputs=[out], device=dev)
    ok.append(check("1 relu (1,000 threads)", out, F.relu(x)))

    # A real attention head from step 04, so these are the project's numbers.
    head = _load("step04", "04_attention.py").SingleHeadAttention(H, H, T).eval()
    emb = torch.randn(1, T, H)
    q, k, v = head.query(emb)[0], head.key(emb)[0], head.value(emb)[0]
    scale = 1.0 / math.sqrt(H)
    TT = [wp.zeros((T, T), dtype=float, device=dev) for _ in range(3)]
    o = wp.zeros((T, H), dtype=float, device=dev)

    wp.launch(matmul_kernel, dim=(T, T), inputs=[arr(q, dev), arr(k.T, dev)],
              outputs=[TT[0]], device=dev)
    ok.append(check("2 matmul q @ k.T (1,024 threads)", TT[0], q @ k.T))
    wp.launch(mask_kernel, dim=(T, T), inputs=[TT[0], scale], outputs=[TT[1]], device=dev)
    wp.launch(softmax_kernel, dim=T, inputs=[TT[1]], outputs=[TT[2]], device=dev)
    ref = (q @ k.T * scale).masked_fill(torch.tril(torch.ones(T, T)) == 0, -1e30)
    ok.append(check("3+4 mask, then softmax", TT[2], F.softmax(ref, -1)))
    wp.launch(matmul_kernel, dim=(T, H), inputs=[TT[2], arr(v, dev)], outputs=[o], device=dev)
    ok.append(check("four launches = head from step 04", o, head(emb)[0]))

    wp.launch(fused_attention_kernel, dim=T,
              inputs=[arr(q, dev), arr(k, dev), arr(v, dev), scale], outputs=[o], device=dev)
    ok.append(check("5 fused: one launch, same answer", o, head(emb)[0]))

    total = wp.zeros(1, dtype=float, device=dev)
    wp.launch(sum_kernel, dim=1000, inputs=[arr(x, dev)], outputs=[total], device=dev)
    ok.append(check("6 sum with atomic_add", total, x.sum().reshape(1)))
    return all(ok)


def attention_memory():
    """Count what training must keep for the backward pass, one layer, full config."""
    MHA = _load("step05", "05_multihead_and_kv.py").MultiHeadAttention
    B, T, C = 8, 256, 384
    print(f"\nMemory kept for backward: ONE attention layer, batch {B}, {T} tokens, no dropout")
    for fused in (False, True):
        torch.manual_seed(0)
        m = MHA(C, 6, T, dropout=0.0)
        m.fused = fused
        seen = {}

        def pack(t):
            s = t.untyped_storage()
            seen[s.data_ptr()] = s.nbytes()
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = m(torch.randn(B, T, C))
        print(f"  {'fused ' if fused else 'manual'}  {sum(seen.values()) / 1e6:7.0f} MB")
        del y
    print("  With dropout > 0 a CPU falls back to the manual way and saves nothing.")


def profile():
    """One real training step, and the operations it was made of."""
    from torch.profiler import ProfilerActivity, profile as prof
    s8 = _load("step08", "08_train.py")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = s8.GPTLanguageModel(65, 64, 128, 4, 4, 0.0).to(dev)
    x = torch.randint(0, 65, (32, 64), device=dev)
    s8.compute_loss(model, x, x).backward()            # warm-up, not measured
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev == "cuda" else [])
    with prof(activities=acts) as p:
        s8.compute_loss(model, x, x).backward()
    key = "self_cuda_time_total" if dev == "cuda" else "self_cpu_time_total"
    print(f"One forward + backward on {dev}, busiest first:")
    print(p.key_averages().table(sort_by=key, row_limit=10, max_name_column_width=40))
    print("Read '# of Calls' first. On a GPU most rows launch a kernel.")


def main():
    ap = argparse.ArgumentParser(description="GPU kernels, by hand.")
    ap.add_argument("--profile", action="store_true")
    if ap.parse_args().profile:
        return profile()
    dev = "cuda:0" if wp.get_cuda_device_count() else "cpu"
    print(f"device: {dev}")
    if torch.cuda.is_available():
        g = torch.cuda.get_device_properties(0)
        print(f"  {g.name}: {g.multi_processor_count} SMs, {g.total_memory / 1e9:.0f} GB")
    else:
        print("  no NVIDIA GPU: threads run one after another, answers are the same")
    ok = run_kernels(dev)
    attention_memory()
    if not ok:
        raise SystemExit("\nAt least one kernel is wrong.")


if __name__ == "__main__":
    main()
