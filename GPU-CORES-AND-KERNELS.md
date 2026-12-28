# GPU Cores and Kernels — What Actually Runs Your Model

Open `visuals/gpu-kernel-visual.html` first and press Play. Then read this. Then run `src/13` and `src/14`.

## 1. What a kernel is

**WHAT:** A small function that thousands of threads run at the same time. Each thread asks "which one am I?" and does only its own piece.

**WHY:** Your model is almost all matmul, and every cell of a matmul answer can be worked out without waiting for any other cell. That is why it suits a GPU.

**EXAMPLE:** Adding two lists of 1,000 numbers.

```
CPU:  for i in range(1000): out[i] = a[i] + b[i]     one worker, 1,000 turns
GPU:  kernel(i):            out[i] = a[i] + b[i]     1,000 threads, one turn each
```

**WHERE TO STOP:** "The loop became threads." If you can say that and write one, you have it.

## 2. What a GPU core is

| Word | Plain meaning | CI/CD picture |
|---|---|---|
| Thread | One copy of the kernel, with its own id | One job |
| Warp | 32 threads that step together, same instruction | 32 identical jobs started by one trigger |
| Thread block | Up to 1,024 threads sharing fast memory | A job group sharing one workspace |
| SM (streaming multiprocessor) | Runs whole blocks. **This is the real "core"** | One build agent |
| CUDA core | One arithmetic lane inside an SM | One tool on that agent |
| Shared memory | Small, fast, inside the SM | The agent's local disk |
| Global memory | Big, slower, the "24 GB" on the box | Artifactory |

**The trap:** an RTX 4090 advertises 16,384 CUDA cores. That is 128 SMs with 128 lanes each. Compare the 128 with your laptop's CPU cores, not the 16,384.

Apple GPUs use other names for the same ideas (threadgroup, simdgroup). NVIDIA Warp does not run on the Apple GPU, so on a Mac `src/13` uses the CPU.

## 3. Three things that make a kernel slow

1. **Moving data.** Reading global memory costs far more than multiplying. Big matmuls are usually limited by maths. Reading out a KV cache one token at a time is usually limited by memory.
2. **Divergence.** A warp runs one instruction at a time. If 10 threads take the `if` and 22 take the `else`, the warp walks both paths. Try the switch in the visual.
3. **Tiny launches.** Each launch has a fixed cost. Thousands of tiny kernels leave the GPU waiting for Python. This is one reason batching helps.

## 4. Which kernels run your model

| Your code | Kernel shape | In `src/13` |
|---|---|---|
| Embedding lookup | Gather: copy one row per token | Exercise 3 |
| Q, K, V, feed-forward, `lm_head` | Matmul | Kernel 2 |
| `scores = q @ k.T` | Batched matmul | Kernel 2 |
| `masked_fill` and scaling | Map | Kernel 3 |
| Softmax, LayerNorm | Reduce along a row, then map | Kernel 4, exercise 2 |
| ReLU, residual `+` | Map | Kernel 1, exercise 1 |
| Loss | Reduce everything to one number | Kernel 6 |

Run `python src/13_gpu_kernels.py --profile` to see the operations in one real training step. On this model the busiest row is matmul (`aten::mm`).

## 5. Fused attention: one kernel instead of four

Hand-written attention launches matmul, mask, softmax, matmul, and training keeps the `[time, time]` table for the backward pass. For 256 tokens that is 65,536 numbers per head, per sequence. Double the context and it is four times bigger.

A fused kernel computes each score, uses it, and throws it away. Kernel 5 does that and gives the same answer. The real one, FlashAttention, also cuts the work into tiles that fit in fast shared memory.

Measured here on a CPU, one layer, batch 8, 256 tokens:

| | Dropout 0 | Dropout 0.2 |
|---|---|---|
| Manual | 29 MB | 54 MB |
| Fused | 16 MB | 54 MB (falls back, no saving) |

On a CPU the speed did not clearly change: `--night` took about 4 minutes both ways, with the same quality (1.636 fused, 1.633 manual). The proven gain here is memory; the speed gain is something to measure on a GPU. To try it, set `fused_attention: 1` in `config.yaml`.

## 6. The same matmul in CUDA C++

Read it next to kernel 2. Only the spelling changes.

```cpp
__global__ void matmul(const float* a, const float* b, float* out,
                       int rows, int inner, int cols) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;   // wp.tid()
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows || j >= cols) return;              // spare threads go home
    float total = 0.0f;
    for (int k = 0; k < inner; ++k)
        total += a[i * inner + k] * b[k * cols + j];
    out[i * cols + j] = total;
}
```

In CUDA you also choose the block size yourself. Warp picks one for you.

## 7. Run it on a real GPU

No NVIDIA GPU (every Mac)? Use a free Google Colab GPU: Runtime → Change runtime type → GPU, upload the zip, unzip it, `pip install warp-lang`, then run `src/13`. The first line should say `device: cuda:0`.

**Honest limit:** these kernels were run on a CPU and compiled to NVIDIA GPU code. They have not been run on a physical GPU yet. Your Colab run will be the first.

## 8. Questions you should be able to answer

- **Why not one thread per multiplication?** The results must be added together, so threads would queue up on `atomic_add`. One thread per output cell never has to wait.
- **Why is softmax one thread per row?** All values in a row share one maximum and one total.
- **Why does batching speed up serving?** The same launch cost and the same weight reads serve more tokens.
- **Does fused attention change the answer?** Only by rounding. Section 5 has the numbers.
- **What is a race?** Two threads read the same old value, both add, and one update is lost. `atomic_add` prevents it. A CPU test will not catch it.

## 9. Exercise solutions

Try `src/14_kernel_exercises.py` first.

```python
# 1. residual
out[i] = x[i] + fx[i]

# 2. layernorm (replaces the loop)
mean = float(0.0)
for c in range(n):
    mean += x[r, c] / float(n)
var = float(0.0)
for c in range(n):
    var += (x[r, c] - mean) * (x[r, c] - mean) / float(n)
for c in range(n):
    out[r, c] = (x[r, c] - mean) / wp.sqrt(var + 1.0e-5)

# 3. embedding
out[t, c] = table[ids[t], c]
```

## Sources

- CUDA Programming Guide: https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html
- NVIDIA Warp basics: https://nvidia.github.io/warp/stable/user_guide/basics.html
- PyTorch fused attention: https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html
