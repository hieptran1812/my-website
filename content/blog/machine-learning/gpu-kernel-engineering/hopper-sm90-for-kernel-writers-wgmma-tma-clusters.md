---
title: "Hopper SM90 for Kernel Writers: WGMMA, TMA and Thread Block Clusters"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "What changed from Ampere to Hopper for someone writing kernels, when each new feature actually moves a decode kernel's floor, and why mma.sync code cannot reach the tensor cores' peak."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "hopper", "h200", "wgmma", "tma", "cuda", "tensor-core", "decode"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 11
---

The Open Kernel Challenge, which closed on 2026-11-19, asked for kernels on one H200. That is a Hopper part (compute capability 9.0, "SM90"), and it is not a faster Ampere. The matrix instruction changed its unit of execution, bulk data movement got its own hardware, and thread blocks learned to read each other's shared memory. Code written with Ampere habits still runs, but it cannot reach the hardware's ceiling.

The useful question for a kernel writer is narrower: **for the shapes I have to run, which of these features moves the number?** The chart below answers it for one scored problem. For most shapes the answer is that the tensor cores barely matter, because reading the weights takes longer than multiplying with them. For the largest verify block the answer flips, and the choice of instruction moves the best possible time from 17.4 to 26.1 µs.

![Time floor against tokens per step for a 4096 by 8192 BF16 projection on H200: a flat byte floor, a compute line at tensor core peak and a steeper one at two thirds of peak](/imgs/blogs/hopper-sm90-for-kernel-writers-wgmma-tma-clusters-1.webp)

This post assumes you know what a streaming multiprocessor, a warp and shared memory are. If not, start with [inside the GPU: SMs, warps and the SIMT execution model](/blog/machine-learning/high-performance-computing/inside-the-gpu-sms-warps-and-the-simt-execution-model).

## What changed from Ampere

Here is the diff that matters for kernel code. The numbers come from NVIDIA's [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html), the [Hopper architecture post](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) and the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) (all read 2026-12-31).

| | Ampere (A100) | Hopper (H100 / H200) |
|---|---|---|
| Matrix instruction | `mma.sync`, issued by a warp | `wgmma.mma_async`, issued by a warpgroup |
| Global to shared copies | `cp.async`, issued by the threads | TMA bulk copies, one thread can issue |
| Shared memory per SM, max | 164 KB | 228 KB |
| Thread block clusters | no | yes, portable size up to 8 |
| Shared memory of another block | not addressable | distributed shared memory |
| Warps and registers per SM | 64 warps, 64K registers | 64 warps, 64K registers |

The H200 SXM has 132 SMs with 4 tensor cores each, 141 GB of HBM3e at 4.8 TB/s, and about 989 TFLOP/s of dense BF16 ([NVIDIA's H200 page](https://www.nvidia.com/en-us/data-center/h200/) lists 1,979 TFLOPS with sparsity). NVIDIA also states that the Hopper tensor cores deliver twice the dense matrix throughput per SM of A100's, clock for clock.

The last row matters as much as the others. You did not get more registers or more warps. Everything new has to fit in the same budget, which is why Hopper kernels look so different: they spend fewer registers on moving data so they can spend more on the accumulator.

## 1. First ask whether math is the bottleneck

A projection `x @ W.T` with `x` of shape `[m, k]` and `W` of shape `[n, k]` has two hard floors. You must read the weights once, and you must do $2mnk$ floating-point operations:

$$t_{\text{bytes}} = \frac{2nk}{4.8 \times 10^{12}}, \qquad t_{\text{flops}} = \frac{2mnk}{989 \times 10^{12}}$$

The kernel cannot beat the larger of the two. The script below evaluates them for two of the projections in the challenge's `muse_bf16_proj` problem, once at full tensor core peak and once at two thirds of it. Two thirds is Tri Dao's figure for the most `mma.sync` can reach on Hopper ([FlashAttention-3 write-up](https://tridao.me/blog/2024/flash3/), 2024). It ignores the activation bytes, which are small here.

```python
BW, PEAK = 4.8e12, 989e12          # H200 SXM: bytes/s, dense BF16 flop/s
MMA_SYNC = PEAK * 2 / 3            # upper bound quoted for mma.sync on Hopper

def us(m, n, k, peak):
    bytes_t = n * k * 2 / BW       # read the BF16 weight once
    flop_t = 2 * m * n * k / peak
    return bytes_t * 1e6, flop_t * 1e6

for name, n in [("qkv_gate", 2304), ("pooler", 4096)]:
    for m in (1, 32, 128, 256):
        b, fast = us(m, n, 8192, PEAK)
        _, slow = us(m, n, 8192, MMA_SYNC)
        print(f"{name:8s} m={m:3d} bytes={b:5.2f} wgmma={fast:5.2f} "
              f"mma.sync>={slow:5.2f} floor={max(b,fast):5.2f}->{max(b,slow):5.2f} us")
```

Run with `python3 -I`, it prints:

```console
qkv_gate m=  1 bytes= 7.86 wgmma= 0.04 mma.sync>= 0.06 floor= 7.86-> 7.86 us
qkv_gate m= 32 bytes= 7.86 wgmma= 1.22 mma.sync>= 1.83 floor= 7.86-> 7.86 us
qkv_gate m=128 bytes= 7.86 wgmma= 4.89 mma.sync>= 7.33 floor= 7.86-> 7.86 us
qkv_gate m=256 bytes= 7.86 wgmma= 9.77 mma.sync>=14.66 floor= 9.77->14.66 us
pooler   m=  1 bytes=13.98 wgmma= 0.07 mma.sync>= 0.10 floor=13.98->13.98 us
pooler   m= 32 bytes=13.98 wgmma= 2.17 mma.sync>= 3.26 floor=13.98->13.98 us
pooler   m=128 bytes=13.98 wgmma= 8.69 mma.sync>=13.03 floor=13.98->13.98 us
pooler   m=256 bytes=13.98 wgmma=17.37 mma.sync>=26.06 floor=17.37->26.06 us
```

The byte and `wgmma` floors match the floor column in the challenge's own task file: 7.9, 9.8, 14.0 and 17.4 µs.

The math time crosses the byte time at $m \approx 206$ for `wgmma` and $m \approx 137$ for a two-thirds ceiling (independent of the weight's shape, since $nk$ cancels). Of the scored token counts (1, 16, 32 for decode and 8, 128, 256 for verify), only $m = 256$ sits above either crossover. So for this problem, a better matrix instruction can change the floor on one shape per weight. Everywhere else the work is moving bytes, which is where TMA comes in. The [roofline post for decode](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) runs the same test over all the problems.

## 2. WGMMA: the warpgroup is the unit

On Ampere, a warp of 32 threads executes `mma.sync.m16n8k16` and each thread holds a few elements of each operand. The instruction is synchronous from the warp's point of view: the fragments live in registers, and the warp that issued it is the one doing the work.

Hopper's `wgmma.mma_async.m64nNk16` is issued by a **warpgroup**, four contiguous warps (128 threads) whose first warp index is a multiple of 4. `M` is fixed at 64, `K` at 16, and `N` runs from 8 to 256 in steps of 8.

![Output tiles to the same scale: a 16 by 8 mma.sync tile next to 64 by 8 and 64 by 256 wgmma tiles](/imgs/blogs/hopper-sm90-for-kernel-writers-wgmma-tma-clusters-2.webp)

The largest tile is 16,384 output elements per instruction against 128, a factor of 128. Four properties follow from the PTX specification, and each one changes how you write the kernel:

1. **B must be in shared memory.** A may be in registers or shared memory. There is no all-registers form.
2. **The accumulator D lives in registers**, spread across the 128 threads. An FP32 `64 x 256` tile is $16384 / 128 = 128$ registers per thread, against a limit of 255.
3. **The instruction is asynchronous.** It runs in what PTX calls the async proxy. You bracket it with `wgmma.fence`, `wgmma.commit_group` and `wgmma.wait_group`, and a `fence.proxy.async` when ordinary loads or stores wrote the shared memory it reads.
4. **Layouts are prescribed.** Each thread's fragment and the shared-memory arrangement are fixed by the instruction. Shared-memory operands must start on a 16-byte boundary.

The asynchrony is the point. While the tensor cores chew on a tile, the threads are free to do something else. A kernel that issues a `wgmma` and immediately waits for it has bought the larger tile and thrown away the overlap. Sharing that freedom between producer and consumer warps is the subject of [warp specialization](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines). The layouts in item 4 are where most hand-written Hopper kernels go wrong, and [CuTe layouts](/blog/machine-learning/gpu-kernel-engineering/cute-layouts-the-mental-model) gives the algebra for them.

## 3. The padding problem on decode shapes

A minimum tile of 64 rows is awkward when you have one token. If tokens sit on the `M` side, one token fills 1 of 64 rows, or 1.6% of the instruction. The standard fix is **swap-AB**: put weight rows in the `M` slot and tokens in the `N` slot, so one token fills 1 of 8 columns (12.5%) and an 8-token verify block fills all 8.

![Padding at one token: one useful row of 64 without swapping, one useful column of 8 with swap-AB, and a full tile at eight tokens](/imgs/blogs/hopper-sm90-for-kernel-writers-wgmma-tma-clusters-4.webp)

Be careful about how much this is worth. At $m = 1$ on `qkv_gate`, the math floor is 0.04 µs against a 7.86 µs byte floor. Even a 64-fold inflation from padding is about 2.4 µs of tensor core time, which in principle hides under the weight reads if the two overlap perfectly. In practice padding also wastes shared memory, registers and issue slots, so it is worth removing, but it is not the first thing to fix.

The first-place serving build is a good example of taking this seriously. Its mixture-of-experts kernel uses swap-AB `wgmma` for decode tiles, and tiles under 17 tokens fall back to `mma.sync.m16n8k16`, as described in [the teardown of that build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build). The older instruction is still a tool: its 16-wide tile wastes less when the tile is tiny. That is a design choice specific to their kernel, so measure it for yours.

## 4. TMA: one thread moves the data

On Ampere, `cp.async` already copied from global to shared memory without staging through registers. But the threads still computed the addresses and issued the small copies themselves. On a memory-bound kernel that is many warps spending issue slots and registers on bookkeeping.

The **Tensor Memory Accelerator** is a separate copy engine. You describe the tensor once on the host in a tensor map (shape, strides, box size, shared-memory layout), and a single thread then issues `cp.async.bulk.tensor` for a whole tile. It handles 1D to 5D tensors, in both directions. Completion of a load is signalled on a shared-memory barrier (`mbarrier`) that the consumers wait on. The box size must be a multiple of 16 bytes and the box address 16-byte aligned.

![Two schematic timelines: copy and compute alternating with gaps, against TMA copies overlapping wgmma on the previous buffer](/imgs/blogs/hopper-sm90-for-kernel-writers-wgmma-tma-clusters-3.webp)

The figure is a schematic, not a measurement, but it is the whole shape of a modern Hopper GEMM: two or more shared-memory buffers, TMA filling one while `wgmma` drains another. The skeleton below is illustrative CUDA-like pseudocode, not compiled. The helper names stand for the PTX instructions in the comments.

```cpp
// Illustrative only. tma_load = cp.async.bulk.tensor, wait = mbarrier wait.
if (tid == 0) tma_load(map_W, smem_W[0], coord(0), bar[0]);   // one thread
for (int i = 0; i < n_k_tiles; ++i) {
    int cur = i & 1, nxt = cur ^ 1;
    if (tid == 0 && i + 1 < n_k_tiles)
        tma_load(map_W, smem_W[nxt], coord(i + 1), bar[nxt]); // prefetch
    wait(bar[cur]);                 // data for this step has landed
    wgmma_fence();                  // accumulator registers are ready
    wgmma_m64nNk16(acc, smem_W[cur], smem_x);                 // async
    wgmma_commit_group();
    wgmma_wait_group<0>();          // drain before smem_W[cur] is reused
}
```

The last line is the conservative version: it waits for every outstanding group. Pipelined kernels let one stay in flight, at the cost of more careful buffer bookkeeping.

For a byte-bound decode kernel, TMA's value is not speed per copy. It is that 4.8 TB/s can only be approached if enough bytes are in flight at all times, and issuing them no longer competes with the threads that consume them.

## 5. Clusters and distributed shared memory

A thread block is confined to one SM and, on Hopper, at most 227 KB of shared memory (228 KB minus 1 KB that CUDA reserves). A **thread block cluster** is a group of blocks guaranteed to be scheduled at the same time on neighbouring SMs. Inside a cluster, a block can read, write and do atomics on another block's shared memory. This is distributed shared memory (DSMEM).

The attention problem shows why that matters. On TP8 (tensor parallel across 8 GPUs) each GPU holds 2 key/value heads of dimension 64, cached as FP8, one byte per element. So one key plus its value costs $2 \times 64 \times 2 = 256$ bytes, and the 2,048-token sliding window of a single request is 524,288 bytes, or 512 KiB.

![A 512 KiB key and value window as a bar, longer than one block's shared memory, split across the blocks of a cluster](/imgs/blogs/hopper-sm90-for-kernel-writers-wgmma-tma-clusters-5.webp)

That does not fit in one block. It needs at least 3, and a cluster of 8 has about 1.8 MB to work with. With a cluster you can keep the window resident on chip, split the keys across the blocks, let each compute a partial softmax state, and merge the partial states through DSMEM instead of through HBM. The winning build does exactly this, choosing between 3 and 8 blocks per request on sliding layers, depending on batch size.

![A cluster of thread blocks on neighbouring SMs exchanging data directly between their shared memories, against a round trip through global memory](/imgs/blogs/hopper-sm90-for-kernel-writers-wgmma-tma-clusters-6.webp)

Three cautions before you reach for it:

- **The portable maximum is 8 blocks.** H100 allows 16 by opting in, at the price of portability.
- **A cluster is a scheduling constraint.** All its blocks must find SMs at once, so large clusters can lower the number running concurrently. NVIDIA recommends checking with `cudaOccupancyMaxActiveClusters`.
- **It adds nothing to the byte floor.** A full-attention layer over an 80,000-token context still reads $80000 \times 256 = 20.5$ MB, which is 4.3 µs per request at 4.8 TB/s. Clusters help with what you do with those bytes, not with how fast they arrive.

The TMA engine also reaches into a cluster: it can multicast one global load into the shared memory of several blocks, and copy between a block and a neighbour.

## 6. Why `mma.sync` code leaves so much idle

"Naive code leaves half the chip idle" sounds like marketing, so here are the two measured statements behind it, both about Hopper.

- **The instruction ceiling.** `mma.sync` can only reach about two thirds of the Hopper tensor cores' peak ([Tri Dao, 2024](https://tridao.me/blog/2024/flash3/)). A third of the math capability is out of reach however well you write the rest.
- **A real kernel.** FlashAttention-2, a carefully tuned Ampere-era design, reached 35% utilization on H100, against 80 to 90% for optimized GEMM kernels ([FlashAttention-3 paper](https://arxiv.org/abs/2407.08608), 2024). FlashAttention-3 rebuilt it around `wgmma`, TMA and warp specialization. Its authors report 1.5 to 2.0 times the FP16 throughput of FlashAttention-2.

So the instruction alone costs you up to a third, and the Ampere-shaped structure around it (synchronous loads, address arithmetic on every warp, no overlap) costs more. The same paper's ablation shows that pipelining and warp specialization each matter separately: its full kernel runs at 661 TFLOP/s and drops to 570 to 582 TFLOP/s with one of the two removed.

This does not mean you must write `wgmma` by hand. SGLang's attention baseline for the challenge already calls FlashAttention-3, so the reference you were timed against was a Hopper-native kernel. Calling a library, or writing in CuTe DSL, Triton or TileLang, can get you the same instructions. See [a Hopper GEMM in CuTe DSL](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) and [when Triton, TileLang or CUDA wins](/blog/machine-learning/gpu-kernel-engineering/triton-tilelang-cuda-on-hopper-when-each-wins). To find out which limit your kernel is actually hitting, [read the Nsight Compute profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile) before rewriting anything.

A practical order of attack for a new kernel:

1. Compute both floors for every shape. It takes five minutes and tells you which shapes care about math at all.
2. For byte-bound shapes, get TMA prefetch and two buffers working, and check that achieved memory throughput approaches 4.8 TB/s.
3. For shapes near or above the crossover, move to `wgmma` and overlap it with the loads.
4. Reach for clusters when a working set does not fit in one block, or a single request is too small to fill the machine.

## On the board

**Problems moved:** all five kernel problems run on H200, so all of them are Hopper problems. `muse_bf16_proj` is mostly data movement (TMA's job), with `wgmma` mattering for the floor on the $m = 256$ verify shapes. `muse_attention_decode` is where clusters apply, because one request's window exceeds one block's shared memory. `muse_moe_w4a16` is where swap-AB and tile size earn their keep.

**The lever:** overlap. Keep bytes in flight with TMA, keep the tensor cores fed with asynchronous `wgmma`, and keep working sets on chip with DSMEM.

**The rule fence:** none of these features loosens the precision rules. BF16 weights stay BF16 and NVFP4 weights stay NVFP4 (lossless repacking is allowed, dequantizing in the kernel is fine). Timed calls replay as a CUDA graph, so no host synchronization and no allocation or branching that depends on input values. Attention must run over every key, so a cluster may split the window but may not skip parts of it. Native CUDA goes through `load_inline` inside the single submission file.

The challenge is over, but the order of questions is not tied to it: find out which floor binds, then spend Hopper's features on that one.
