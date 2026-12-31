---
title: "Glue Kernels: Norms, Residuals and Why They Add Up"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "At one token, 38 of the 46 GPU operations in SGLang's Muse Spark Open layer sit between the big matrix multiplies. This post counts them, shows why they cost time without moving bytes, and works out which waits the math really needs."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "h200", "rmsnorm", "kernel-fusion", "residual-stream", "cuda-graphs", "sglang", "muse-spark-open", "decode"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

SGLang ships a very good kernel for the norm between two layers of Muse Spark Open. It splits one row across 16 thread blocks, does two normalizations with a single exchange, and picks its shape from measured timings. On an H200 it never runs. A one-line check on the GPU generation sends Hopper cards to the older version, where a single thread block handles the whole row.

I found that while reading the source for the *glue*: the norms, casts, gates and residual adds that sit between the big matrix multiplies. No single one matters. Together, the Open Kernel Challenge said, "that glue alone is a quarter of a decode step with one request."

![Forty-six cells, one per GPU operation in a one-token layer, with 8 blue big kernels and 38 amber glue operations in execution order](/imgs/blogs/glue-kernels-norms-residuals-and-why-they-add-up-1.webp)

The diagram above is the mental model. Think of a delivery van with 46 stops. Eight stops unload a truckload. The other 38 hand over an envelope, but the van still has to park, ring the bell and wait for a signature each time.

The challenge closed on 2026-11-19, so this is a look back. Operation counts come from [SGLang's source at `a55ab7d5`](https://github.com/sgl-project/sglang/tree/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f), the originally announced base, and the challenge's published baseline. I did not time anything on a GPU, and every assumed timing is labeled as one.

## 1. Counting the stops

Muse Spark Open wraps every sublayer in norms. In the notation of the `muse_decode_layer` task, with $s$ the residual stream, $a$ the attention output and $w$ a learned gain:

```python
s = alpha1 * s + beta1 * rmsnorm(a)      # post-attention norm, gated residual add
h = rmsnorm(s) * (1 + w)                 # pre-FFN norm
...
y = local_experts(rmsnorm(h @ pooler.T) * (1 + w))   # pre-expert norm
```

RMSNorm divides a row by the root of its mean square, so the row ends up with a standard length. Every norm therefore has the same shape: read a whole row, compute *one number*, multiply the row by it.

I walked through the baseline's `kernel_fn` and counted GPU operations. For the parts written as plain PyTorch I traced the call on a CPU with a dispatch hook (PyTorch 2.7.1) and dropped views and empty allocations. Each hand-written kernel counts as one, so this is a lower bound.

| Glue | 1 or 8 tokens | 16 tokens | 32 tokens and up |
|---|---|---|---|
| QK-norm with RoPE | 1 | 1 | 1 |
| Casts of q, k, v to FP8, then cache store | 4 | 4 | 4 |
| Output norm times sigmoid gate | 1 | 1 | 1 |
| Two norm + residual + norm boundaries | 2 | 2 | 2 |
| Top-8 routing | 1 | 1 | 1 |
| Adding the two halves of the split router | 0 | 1 | 1 |
| Pre-expert norm | 8 | 8 | 8 |
| Expert id lookup, token list alignment | 4 | 4 | 4 |
| SwiGLU | 1 | 1 | 1 |
| Post-expert norm and weighted sum | 14 | 14 | 1 |
| Zero pad after the unpooler | 2 | 0 | 0 |
| **Glue total** | **38** | **37** | **24** |
| Big kernels | 8 | 9 | 9 |

Two rows stand out. SGLang had already fused the hard ones, such as the residual boundaries. What stayed unfused was the ordinary code. The pre-expert norm is a single `F.rms_norm` call, which turns into a cast, a square, a mean, an epsilon add, a reciprocal square root, two multiplies and a cast back. The 14-operation fallback runs below 32 tokens, and [an earlier post](/blog/machine-learning/gpu-kernel-engineering/fusing-swiglu-post-expert-norm-and-weighted-sum) took it apart.

So 22 of the 38 come from two innocent-looking lines of Python. In a [profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile) they appear as many small bars with generic names, which is why nobody ranks them.

Some of the count is the harness's own. Two of the id operations and the zero pad stand in for things the multi-GPU server does differently.

## 2. Time without bytes

Decode on the H200 is mostly a story about [bytes, not FLOPs](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops). Glue is the exception.

The challenge's own floor formula charges the residual stream and the normalized input like this: tokens × 8,192 × (4 + 2) × 2 bytes, for one read and one write of an FP32 row and a BF16 row. At [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/):

| Tokens | Glue bytes | Time at 4.8 TB/s | Published layer floor (sliding) |
|---|---|---|---|
| 1 | 98 KB | 0.02 µs | 40.0 µs |
| 32 | 3.1 MB | 0.66 µs | 84.5 µs |
| 256 | 25.2 MB | 5.24 µs | 143.8 µs |

At one token the glue should cost 0.05% of the layer. The challenge measured about 25%. Almost all of that gap is overhead: starting a kernel, waiting for the first loads to come back from memory, combining a sum across threads, and draining before the next kernel may start.

A CUDA graph takes away the Python and most of the driver work, but dependent kernels still queue behind each other. What remains between two graph nodes, and how programmatic dependent launch hides some of it, is the subject of [launch overhead, PDL and CUDA graphs](/blog/machine-learning/gpu-kernel-engineering/launch-overhead-pdl-and-cuda-graphs).

For scale, suppose each extra stop costs 1 µs. That is an assumption, not a measurement. The plan in section 6 removes 29 of them. Over 62 layers, ${29 \times 62 = 1{,}798}$ µs per step. The floor for the whole one-request step is ${46 \times 40.0 + 16 \times 44.2 = 2{,}547}$ µs. The envelopes would cost 71% as much as all the trucks.

### Why it gets worse as you improve

Everyone starts with the big kernels, and every win there makes glue a larger share of what remains.

![Curve of glue share against speedup of everything else, rising from 25 percent at 1x to 50 percent at 3x and 73 percent at 8x](/imgs/blogs/glue-kernels-norms-residuals-and-why-they-add-up-2.webp)

If glue is 25% of the step and everything else gets $x$ times faster, glue's share becomes $0.25 / (0.25 + 0.75/x)$. At 3× on the big kernels, half of the step is glue and the total speedup is only 2×. With infinitely fast matrix multiplies the step still cannot pass 4×.

## 3. One row, one SM

Now look inside a single boundary kernel. After attention it must read, for one token:

| Input | Type | Bytes |
|---|---|---|
| Attention output `a` | BF16 | 16,384 |
| Residual stream `s` | FP32 | 32,768 |
| Gate coefficients $\alpha$, $\beta$ | FP32 | 65,536 |
| Pre-FFN gain | BF16 | 16,384 |
| **Total** | | **131,072** |

That is 0.03 µs for the whole chip. But the version that runs on the H200 gives each row to one thread block, and one thread block lives on one SM. The H200 has 132 SMs. If bandwidth is divided evenly, one SM gets 36 GB/s, and the same read takes 3.6 µs.

![Two floor plans of 132 SMs, one with a single lit SM needing 3.6 microseconds and one with 16 lit SMs needing 0.23 microseconds](/imgs/blogs/glue-kernels-norms-residuals-and-why-they-add-up-3.webp)

An even share is a pessimistic model, since a lone SM can pull more than its 1/132 when the others are idle. Still, at one token 131 SMs watch while one reads.

The fix is to spread the row. Hopper's [thread block clusters](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) let blocks on different SMs write into each other's shared memory, so 16 blocks can each take 512 columns and swap partial sums without touching HBM. By the same even-share model the read drops to 0.23 µs.

### The kernel that was switched off

SGLang had exactly this. Its [launch policy](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/norm_residual.py) uses 16 blocks per row up to 8 tokens, 8 up to 16, 4 up to 32, 2 up to 64 and 1 beyond that. The docstring calls it "the measured GB300 decode dispatch policy." Then comes the gate:

```python
# sglang/kernels/ops/muse_spark_v12/norm_residual.py, at a55ab7d5
supports_clusters = torch.cuda.get_device_capability(branch.device)[0] >= 10
```

An H200 reports capability 9.0. Clusters arrived *with* 9.0. My reading is that the authors enabled the path only where they had measured it.

So the cheapest experiment on this board was a changed comparison, followed by a re-tune of the thresholds. Sixteen also exceeds the portable cluster size of 8, so check what the device allows. The Blackwell thresholds may not carry over: the [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) recorded a related row-spread kernel at 0.6 to 1.4 µs *faster* per call with 4 to 8 blocks per row, and 0.4 to 0.9 µs *slower* with one.

Two boundaries per layer means 124 calls per step. At an assumed 1 µs saved each, that is 4.9% of the one-request floor.

## 4. Two norms, one trip

The boundary has two norms in a row, and the second seems to depend on the first. You need the RMS of $a$ to build the new stream, and you need the new stream to compute its RMS. Read, reduce, blend, reduce again.

The one-block kernel does it that way. The cluster kernel has a better trick. Write $r_1$ for the first norm's scale. The new stream is $\alpha s + r_1 \beta a$, so its sum of squares expands:

$$
\sum (\alpha s + r_1 \beta a)^2 = \sum (\alpha s)^2 + 2 r_1 \sum (\alpha s)(\beta a) + r_1^2 \sum (\beta a)^2
$$

Every sum on the right can be computed before $r_1$ is known. Add $\sum a^2$, which gives $r_1$ itself, and four numbers describe both norms.

![A four-element row worked by hand: four sums of 16, 20, minus 8 and 16 give both scales of one half without building the new row](/imgs/blogs/glue-kernels-norms-residuals-and-why-they-add-up-4.webp)

In the toy row, $r_1 = 1/2$, the new row's sum of squares is ${20 - 8 + 4 = 16}$, and $r_2 = 1/2$. Building the row gives the same 16.

Why does it matter? Within one block a reduction is cheap. Across 16 blocks each one is a round of messages and a barrier. SGLang packs the four sums into one 16-byte message per peer, so the row crosses the cluster once.

The same idea lets the sums move *upstream*. The four numbers are plain sums over columns, so whoever produces a slice of $a$ can contribute its part. That could be the last instruction of the `o` projection, with no separate kernel to re-read the row. The catch is in section 7.

## 5. Scalars can travel

A norm produces one scalar per row, and the matrix multiply that follows is linear. So the scalar does not have to be there when the multiply starts. It can be applied to the result:

$$
(r_2\, x)\, W^\top = r_2\, (x\, W^\top)
$$

Follow $r_2$, the scale of the pre-FFN norm, down its two paths.

**Into the pooler.** The pooler's output goes straight into another RMSNorm. Normalizing a row erases its length, so a constant factor in front of it disappears. The pooler never needs $r_2$ at all. The only trace is inside epsilon: use $\epsilon / r_2^2$ in place of $\epsilon$ and the result is identical.

**Into the router.** The logits are linear in the input, and the sigmoid is not. So $r_2$ must arrive before the sigmoid, not before the multiply.

The pre-expert norm's scale, call it $r_3$, travels too. The experts' first multiply is linear. Its output feeds SwiGLU, which already multiplies by a per-expert scale. Fold $r_3$ into that scale and the separate norm kernel has nothing left to do. The gain $(1 + w)$ is per column, so it stays on the input side.

![Two schematic lanes from the o projection to the experts: twelve kernels in a chain, against three big kernels with the scalars r1, r2 and r3 applied later](/imgs/blogs/glue-kernels-norms-residuals-and-why-they-add-up-5.webp)

Only $r_1$ is a true wait. It sits between two terms of a sum, so nothing after the blend can start without it. Three row-wide norms, one real dependency.

A CPU script checks both sections:

```python
# Illustrative CPU check. Shapes, eps and gate formula follow the challenge's reference.py.
import torch
torch.manual_seed(0)
H, D, E, TILE = 8192, 4096, 256, 512
POST, PRE = 1e-8, 1e-5
rms = lambda x, eps: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
rel = lambda a, b: f"{((a - b).norm() / b.norm()).item():.1e}"

b, s = 0.3 * torch.randn(H), 4 * torch.randn(H)          # attention output, residual stream
gate = torch.randn(H) / 0.3
beta = torch.sigmoid(gate)
alpha = torch.sqrt((torch.sigmoid(-gate) * (1 + beta)).clamp(min=1e-3))
gain = 1 + 0.1 * torch.randn(H)

# Reference: two row-wide sums, the second waiting on the first
stream = alpha * s + beta * rms(b, POST)
h = rms(stream, PRE) * gain

# One pass: each of 16 tiles contributes four numbers
A, B = (alpha * s).view(-1, TILE), (beta * b).view(-1, TILE)
bb, AA, AB, BB = [x.sum(-1).sum() for x in (b.view(-1, TILE)**2, A*A, A*B, B*B)]
r1 = torch.rsqrt(bb / H + POST)
r2 = torch.rsqrt((AA + 2 * r1 * AB + r1**2 * BB) / H + PRE)
stream1 = alpha * s + beta * (r1 * b)
print("stream", rel(stream1, stream), "| next input", rel(stream1 * r2 * gain, h))

# r2 need not reach the pooler or the router before they start
pooler, router = torch.randn(D, H) / H**.5, torch.randn(E, H) / H**.5
early = stream1 * gain                                   # no r2 anywhere
p = pooler @ early
no_r2 = p * torch.rsqrt(p.square().mean() + PRE / r2**2) # r2 only inside epsilon
print("expert input", rel(no_r2, rms(pooler @ h, PRE)))
print("router logits", rel(r2 * (router @ early), router @ h))
```

```console
stream 2.3e-08 | next input 2.6e-08
expert input 1.9e-07
router logits 1.9e-07
```

Those errors are FP32 rounding. A real kernel feeds BF16 into the pooler and the experts, as SGLang does, and adds the usual BF16 noise. It is still a real norm: every scale comes from the full row and takes effect once.

### The bill for skipping the boundary

If scalars travel, could the boundary kernel vanish? Let each pooler block build its own input on load: read $s$, $a$, $\alpha$, $\beta$ and the gain, blend, multiply.

If the pooler is split by output rows, all 132 blocks need the entire input. That is ${132 \times 131{,}072 = 17.3}$ MB of loads against 67.1 MB of pooler weights. Many would hit L2, but it is still a quarter of the weight traffic. It only makes sense when the pooler is [split along K](/blog/machine-learning/gpu-kernel-engineering/skinny-bf16-gemm-on-hopper-split-k-and-stream-k), so that each block loads just its own columns.

Otherwise keep the boundary and spread it over a cluster. Someone has to write the new residual stream anyway.

## 6. The order I would do it in

Rank by stops removed per hour of work, from the 38 at one token:

| Step | Removes | Left | Difficulty |
|---|---|---|---|
| 1. One kernel for the pre-expert norm, one for the post-expert norm and sum | 20 | 18 | An afternoon of Triton |
| 2. QK-norm writes FP8 q, k, v itself, cache rows included | 4 | 14 | Easy, watch the page index |
| 3. Expert ids computed inside the routing kernel | 3 | 11 | Easy |
| 4. The second boundary knows that padded columns are zero | 2 | 9 | Easy |
| 5. Enable and re-tune the cluster boundary | 0 | 9 | Small patch, real tuning |
| 6. Pre-expert norm folded into SwiGLU, sums moved into epilogues | varies | fewer | Hard |

Steps 1 to 4 remove 29 of 38 and need no Hopper knowledge. Step 5 makes two of the survivors faster. Follow step 6 to the end and you arrive at [a decode megakernel](/blog/machine-learning/gpu-kernel-engineering/toward-a-decode-megakernel).

Step 4 deserves care. Up to 8 tokens each GPU computes 1/8 of the unpooler's output and an all-gather fills in the rest, which the harness leaves as zeros. Exploiting those zeros is correct by the spec and useless in production.

## 7. The walls you cannot fuse through

In the challenge's kernel problems you could fuse everything into the big kernel before it, because all communication is the identity on one GPU. A server is different.

![One layer strip cut by three red walls, two all-reduces and one all-gather, with green brackets marking the four spans where fusion is safe](/imgs/blogs/glue-kernels-norms-residuals-and-why-they-add-up-6.webp)

With the model split over 8 GPUs, the `o` projection produces only a partial sum. The all-reduce that completes it sits exactly between `o` and the post-attention norm. A norm of a partial sum is not a partial norm: squares do not add across GPUs. So the elegant epilogue from section 4 is valid on the kernel board and wrong in the server.

That leaves two kinds of glue:

- **Between walls.** QK-norm, the output gate, the pre-expert norm and everything inside the expert block have no communication around them. Fuse freely, and the work can go upstream.
- **At a wall.** The first residual boundary always, and the second at 8 tokens or fewer. Here the partner to fuse with is the communication kernel, not the matrix multiply.

## Case studies

**1. A cluster kernel nobody on Hopper was running.** The boundary kernel's one-block version already contains good engineering. For small batches it issues the gate and gain loads before the first reduction, so that a launch "costs one DRAM round trip instead of three." The constants beside it record that 256 threads beat 1,024 by 0.3 to 0.5 µs per call at 32 rows or fewer, on a B300. A policy measured on one GPU needs a re-test on the next, and a `>=` on an architecture number is where such tests go missing.

**2. Fusing with the wall.** The winning serving build did the opposite of what the kernel board suggests. It folded the [post-attention norm into the all-reduce itself](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build): the thread block that finishes a reduced row normalizes it on the spot, while the residual stream is prefetched into L2 during the exchange. The result is bit-identical to the separate kernels. It did the same for an all-gather followed by an RMSNorm.

## When to chase glue, and when not to

Chase it when the batch is small, where [a fixed cost has nothing to hide behind](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go). Chase it again after each large win elsewhere, because its share has grown.

Leave it alone in two cases:

- **At prefill.** With thousands of tokens the glue is ordinary bandwidth work, one block per row fills the chip, and SGLang's policy is already right. [The prefill layer](/blog/machine-learning/gpu-kernel-engineering/prefill-layer-chunked-attention-plus-the-big-gemm) is decided by its big multiply.
- **When parity is required.** SGLang rounds the normalized branch through BF16 before the residual add, and the source calls this "load-bearing for parity." The judge allowed 3 to 15% error. An upstream reviewer comparing outputs bit by bit will not.

## On the board

> **Moves:** `muse_decode_layer`, mostly the decode 1 and verify 1 loads. The boundaries, top-8 routing and the pre-expert norm were timed on no other decode problem. The post-expert norm also counts in `muse_moe_w4a16`, and QK-norm, the cache store and the output gate in `muse_attention_decode`.
>
> **Lever:** 29 of 38 glue operations can go with plain kernels. A cluster boundary was already written and switched off for Hopper. Four sums give two norms in one exchange, and norm scalars can be applied after the next multiply.
>
> **Rule fence:** compute every norm from the whole row on fresh inputs. The residual stream stays FP32 in and out, activations stay BF16 where SGLang keeps BF16, and the KV cache stays FP8. Each load weighed the same in the score, so a win at one token counted as much as one at 256. Communication was the identity here, so label any fusion that only works without it.
