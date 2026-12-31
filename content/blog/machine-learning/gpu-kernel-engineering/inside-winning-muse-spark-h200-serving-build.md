---
title: "Inside the Muse Spark H200 Build from the Open Kernel Challenge Winner: Techniques Grouped and Explained with Code"
date: "2026-12-10"
publishDate: "2026-12-10"
description: "A technique-by-technique teardown of the build the Open Kernel Challenge serving winner published after the contest. It covers XOR-encoded FP4 decode, cluster verify attention, BF12 weights, fused all-reduce norms and exact sampled speculative decoding, and marks which parts were in the winning entry and which came later."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "muse-spark-open", "sglang", "h200", "mixture-of-experts", "nvfp4", "speculative-decoding", "llm-inference", "cuda", "kv-cache"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 45
---

DongyunZou won the serving track of the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) with one patch on SGLang v0.5.23 (commit `297e54fd10`). It serves Muse Spark Open, an 816B-parameter mixture-of-experts model with 42B active parameters and NVFP4 experts, on one 8×H200 node. On the organizers' held-out reruns the entry scored a median of **4.4164×** over stock SGLang while using **1.91 GB less** peak GPU memory. That was the second-highest rerun score; final places also reflected review with SGLang maintainers. The entry took first place, $50,000 and an H200. Two pieces of it have since been merged into SGLang `main` ([#52182](https://github.com/sgl-project/sglang/pull/52182) and [#52465](https://github.com/sgl-project/sglang/pull/52465)), and the MoE kernels are proposed to FlashInfer as a generic SM90 op.

**Which build this post analyses.** There are two, and they are not the same code:

- **The contest entry** is [pull request #2](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2), a 407,471-byte patch under the challenge's 400 KB (409,600-byte) limit. The 4.4164× belongs to this one.
- **The published build** is [muse-spark-h200-serving](https://github.com/DongyunZou/muse-spark-h200-serving), a 972,632-byte patch released on 7 December, after the contest. It has no size limit and is extended for sampled agentic traffic. **The code below comes from this one**, and it has no contest score.

I compared the two diffs to see which techniques the winning entry already had:

| Group | Already in the contest entry | Only in the published build |
| --- | --- | --- |
| MoE | Fused W4A16 kernel, XDEC, replica slots, dynamic guests, small-M GEMV, split router | BF12 storage for layers 0 and 61 |
| Communication | Pull reduce-scatter, early PDL, per-pair barrier, sequence-parallel prefill with pushes | All-reduce fused with the norms, all-gather fused with RMSNorm, copy-engine o_proj |
| Attention | Fused verify and prefill attention | One-kernel metadata build |
| Speculative decoding | Greedy token tree, mixed verify (greedy batches only) | Sparse sampled verify, block verification, copy drafts, temperature calibration, dedicated draft kernels |
| Memory and runtime | HiCache run merging, prefill delayer changes, segment-cache tokenizing, warmup, finer prefill graph buckets | Long-context memory mode, `CacheGuard`, KV capacity check, graph padding above 32 |

Each section that covers a later addition says so at its start. Neither author nor organizers published a test that removes one technique at a time, so I can't say how much of the 4.4164× any row is worth.

A patch this large is hard to learn from in one sitting. The good news is that it decomposes cleanly. Almost every change attaches to one step of a Muse Spark decoder layer, to the speculative decoding loop around the layers, or to the memory budget underneath both. So this post walks it in five groups: **MoE kernels, communication, attention, speculative decoding, and memory plus runtime**. For each technique we cover the bottleneck, the mechanism, the code, and the one-sentence intuition you should walk away with.

![Muse Spark decoder layer with the techniques of the published build pinned to the step it rewrites](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-1.webp)

The diagram above is the mental model: read the strip left to right as one decoder layer executing on one GPU, the arc above it as the draft-and-verify cycle, and the bar beneath it as the memory every trick competes for. Everything that follows is a tour of that picture. It shows the published build, so it includes the later additions from the table above.

A note on sources. The code excerpts below marked with a file path are from the published patch, some shortened (paths relative to `python/sglang/`). The Python blocks marked "minimal re-implementation" are mine: small, runnable models of the same idea that I wrote and executed to check the claims. Numbers come from the repository's README, `ARCHITECTURE.md`, code comments and the `receipts/` folder, plus the organizers' [rerun and AgentX files](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/serving). I did not run either build. Where the code does not state something and I infer it, I say so.

## Why this build is different

Most "we made inference faster" write-ups are one trick deep: a new kernel, or a better scheduler, or speculative decoding. This build is dozens of tricks deep, and the interesting part is how they compose. Before diving in, here are the assumptions it overturns.

| Assumption | Naive view | What the published build shows |
| --- | --- | --- |
| No FP4 tensor cores means FP4 is slow on Hopper | H200 must dequantize, so W4A16 loses to BF16 | Decode is bandwidth-bound; if dequant costs one shift and one mask per pair of values, 4-bit bytes win outright |
| BF16 weights are incompressible without loss | You need a quantizer to shrink them | Exponents inside a 64-weight block are nearly equal, so 12.5 bits store BF16 **bit-exactly** |
| Communication and compute are separate kernels | All-reduce, then normalize | The rank that receives a reduced row can normalize it on the spot, bit-identical to the unfused pair |
| Sampled speculative decoding needs the full vocabulary | Rejection sampling reads p over every token | With `top_k = 64`, only 64 tokens can ever be sampled, so each rank ships 80 candidates |
| Faster always means more memory | Replicate experts, keep weight copies resident | At a 1M-token context the build turns those off automatically, because KV cache beats speed tricks there |
| The benchmark rewards average throughput | Push tokens per second | The contest score reads your throughput at *stock's* per-user speed, so per-user speed at high load pays at several loads at once |

That last row is where we start, because it explains why several of the techniques exist at all.

## How the contest score is computed, and what AgentX is

**Rule of thumb: optimize the metric's geometry, not the metric's name.**

The official rule is one sentence: "at each load, your throughput (tokens/s per GPU) at stock SGLang's per-user speed on the same node, divided by stock's throughput; the geometric mean of those ratios, so stock scores 1.00." The loads were 1, 4, 16 and 32 users. A valid run also had to stay within 2 GB of stock's memory per GPU and twice stock's time to first token at each load.

The [public run](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2) of the winning entry looks like this:

| Users | 1 | 4 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Stock, tok/s per user | 140.2 | 56.2 | 17.4 | 8.9 |
| Stock, tok/s per GPU | 6,440 | 10,020 | 12,302 | 12,627 |
| Entry at that load, tok/s per user | 338.6 | 163.9 | 59.5 | 34.1 |
| Entry at stock's per-user speed, tok/s per GPU | 30,400 | 42,364 | 47,432 | 47,432 |
| Ratio | 4.72 | 4.23 | 3.86 | 3.76 |

The geometric mean is 4.12, the entry's public score. The three held-out reruns gave 4.44, 4.41 and 4.42.

Look at the repeated 47,432. With 32 users the entry still gave each one 34.1 tokens per second, faster than stock managed with 16. So its 32-user throughput was read for both the 16-user and 32-user loads. Its 4-user reading, 42,364, also falls between its 16-user and 32-user points. High-load speed fed three of the four ratios. [Throughput at fixed interactivity](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score) works through the rule in full.

### AgentX: a separate test, outside the contest

The published build was tuned for something else. After the contest the organizers also ran the top 30 entries on **AgentX**, a set of recorded agent sessions, outside the challenge rules: no context limit and up to 128 running requests. It played no stated part in the final places. The winning entry has no score there. According to the [organizers' file](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/blob/serving/agentx.csv), it "did not finish": it ran out of memory at boot, and with a shorter context it had too little KV cache for the longest trace.

DongyunZou then extended the build and measured it on his own node, against pjmullin3's follow-up build. **Every AgentX number below is the author's measurement, not an official result.** They matter here because they explain why the later techniques exist. The scoring idea is the same as the contest's, but every request is sampled (temperature 1.0, `top_k` 64), the loads differ, and each one gives a point with two coordinates:

- **Interactivity** $I = 1000 / \text{ITL}_{p90}$ in tokens per second per user, where ITL is inter-token latency.
- **Throughput** $X$ in input plus output tokens per second per GPU.

For each stock rung (1, 8, 16, 32 and 48 users), the scorer takes the stock point's interactivity, reads the build's throughput at that interactivity off the build's own curve (piecewise linear in log-log space, clamped flat beyond the build's range), and divides by stock throughput. The score is the geometric mean of the five ratios. A TTFT rule caps any point whose TTFT p90 exceeds twice stock's.

![Log-log interactivity versus throughput curves on AgentX for stock, the published build and the follow-up build, with the stock 8-user rung marked](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-2.webp)

Look at where the dashed stock 8-user line crosses each curve. This build's 48-user point sits at ITL p90 14.14 ms, which is *faster per user* than stock's 8-user rung (17.85 ms). So the scorer reads this build flat at its 48-user throughput, 29,314 tok/s/GPU, for the 8-user rung and for the 16, 32 and 48 rungs as well. pjmullin3's follow-up build, the strongest published AgentX build the author knew of, reaches almost the same throughput at 48 users, but at 20.08 ms, so its 8-user rung is interpolated down to 26,474. Here is a minimal re-implementation that reproduces the author's published scores:

```python
# Minimal re-implementation of tools/agentx_score.py (stock machine A, no TTFT rule).
import math

STOCK_A = [(1, 1998.6, 6.84), (8, 4987.2, 17.85), (16, 6746.0, 24.96),
           (32, 7817.0, 34.09), (48, 9165.1, 32.39)]   # (users, tok/s/GPU, ITL p90 ms)

def read_curve(points, I):
    """Throughput of a build at interactivity I: log-log interpolation, flat outside."""
    pts = sorted(points)
    if I <= pts[0][0]:
        return pts[0][1]
    if I >= pts[-1][0]:
        return pts[-1][1]
    for (i0, x0), (i1, x1) in zip(pts, pts[1:]):
        if i0 <= I <= i1:
            t = (math.log(I) - math.log(i0)) / (math.log(i1) - math.log(i0))
            return math.exp(math.log(x0) + t * (math.log(x1) - math.log(x0)))

def score(build):
    pts = [(1000 / itl, x) for _, x, itl in build]
    ratios = [read_curve(pts, 1000 / itl) / x for _, x, itl in STOCK_A]
    return math.exp(sum(map(math.log, ratios)) / len(ratios)), ratios

this_build = [(8, 5962, 4.82), (16, 10168, 8.12), (32, 23093, 13.70), (48, 29314, 14.14)]
follow_up  = [(8, 6042, 4.82), (16, 9970, 8.05), (32, 23799, 15.72), (48, 29219, 20.08)]
print(score(this_build))   # (4.20, [4.27, 5.88, 4.35, 3.75, 3.20])
print(score(follow_up))    # (4.11, [4.25, 5.31, 4.33, 3.74, 3.19])
```

Four of the five rungs are within 2% of each other. Nearly the whole gap is the 8-user rung: 5.88 versus 5.31. That fits what the post-contest work goes after, the **tail of inter-token latency at high concurrency**: fused norms, sparse verification, and higher speculative acceptance (3.48 tokens per step at 48 users against 3.42 to 3.44 for the follow-up). The author's receipts make the tail visible: at 48 users, 6.1% of this build's tokens took longer than 16.9 ms, against 17.1% for the follow-up and 78.6% for stock.

> When a benchmark reads you along a curve, find the one point whose position moves the most rungs, and spend everything on it.

## Part 1. MoE kernels: making 4-bit weights cheap on a GPU without FP4

Muse Spark's experts dominate both bytes and time. Per GPU under EP8, each MoE layer holds 32 of the 256 experts, each expert is a 4096 to 8192 gate/up projection plus a 4096 down projection, and every token visits 8 experts. H200 has no FP4 tensor cores, so every expert GEMM is **W4A16**: 4-bit weights streamed from HBM, turned into BF16 in registers, multiplied on the BF16 tensor cores. At decode batch sizes this is [bandwidth-bound](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops): the weight bytes are the cost, and the dequantization has to be nearly free. (For the general pattern, see [dequant-fused GEMM with INT4 weights](/blog/machine-learning/inference-engineering/dequant-fused-gemm-int4-weights-on-the-fly).)

### 1.1 One fused kernel from routed tokens to the normalized sum

**Rule of thumb: every intermediate that touches HBM at decode size is a tax you pay per layer.**

Stock SGLang runs this MoE through the Marlin path: a pre-norm, the expert GEMMs, then a separate finalize step for the post-expert RMSNorm and the top-k weighted sum. The build's `moe_w4a16.cuh` (now upstream) does gate/up GEMM, SwiGLU, down GEMM, post-expert RMSNorm and the top-k sum in **one persistent launch**: one CTA per SM, 384 threads, about 227 KB of shared memory.

![Warp lanes over time inside the fused W4A16 MoE kernel: producer, consumer and epilogue warps overlapping](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-3.webp)

Notice that the three lanes are always busy at the same time, one tile apart. The 12 warps split into roles:

- **Warp 8, producer.** Issues `cp.async.bulk` loads into a 2 to 4 stage shared-memory ring tracked by mbarriers, with an evict-first L2 policy for weights (read once) and evict-last for activations (read by every expert).
- **Warps 0 to 7, consumers** (216 registers each). Dequantize the weights into registers and run the MMAs.
- **Warps 9 to 11, epilogue** (72 registers each). Apply SwiGLU and write the intermediate rows.

Three design choices are worth stealing.

**Swap-AB.** At decode, a tile has 8 to 64 tokens but hundreds of weight rows. The kernel puts the dequantized *weights* in the MMA's M slot (`wgmma.m64nNk16` with the A operand in registers) and the *tokens* in N, so a handful of tokens never gets padded up to 64. Tiles under 17 tokens use `mma.sync.m16n8k16` instead.

**Gate and up rows interleaved 8 and 8.** At repack time, each 16-row group of the gate/up weight becomes 8 gate rows followed by the matching 8 up rows. The gate and up values for the same feature land in the same thread's accumulators, so SwiGLU happens in registers with no shuffle. The kernel even folds the global scale $s$ into SwiGLU algebraically, $\text{silu}(g s)\cdot(u s) = (g u)\, s^2 / (1 + 2^{-\log_2 e \cdot s g})$:

```cpp
// kernels/jit/csrc/muse_spark/moe_w4a16.cuh: SwiGLU with the global scale folded in
const float gke = -1.4426950408889634f * gsc, gs2 = gsc * gsc;
return (u32)f2bf((g0 * u0) * (gs2 * rcp_ftz(1.f + ex2(g0 * gke))));
```

**The combine lives in the same kernel.** Tokens are claimed with an atomic counter. For each, the kernel waits on per-tile completion counters, loads each route's expert output, applies the norm weight, reduces the sum of squares over 4096 columns with warp shuffles, then scales by $\text{rsqrt}(ss/4096 + 10^{-8}) \cdot w_{\text{topk}}$ and accumulates:

```cpp
// kernels/jit/csrc/muse_spark/moe_w4a16.cuh: fused post-expert RMSNorm + top-k sum
      const float4 w = w4s[k];
      v[gq][4 * k] = y.x * w.x;
      ...
      ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
  ...
  for (int s2 = 16; s2 > 0; s2 >>= 1)
    for (int gq = 0; gq < 2; ++gq)
      ss[gq] += shfl_xor(ss[gq], s2);
  ...
      float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
      for (int k = 0; k < 16; ++k)
        accv[k] += r * v[gq][k];
```

The result is written once, directly into the all-reduce buffer that Part 2 consumes. Two smaller touches: experts are ordered heavy-light-heavy-light so that no SM gets stuck with two giants in a row, and while the routing plan is being built (when DRAM would otherwise idle) one warp prefetches the next weight tile into L2.

The down projection has its own trick. The last few tiles of phase 2 would leave most SMs idle, so they run as **4-way split-K** with FP32 partials (`ypart`, shape `[4, pmax, 4096]`), and the combine sums the slices. The number of split tiles is computed from the grid: `nspl = ceil(0.6 * grid / NRB2)`.

**Intuition:** one assembly line per expert. Weights arrive compressed, get unpacked in the registers that use them, and the finished token leaves already normalized and summed.

**Second-order gotcha:** fusing the norm into the MoE kernel only works if its numerics match. The fused path engages only when the post-norm is weight-first with `eps == 1e-8`, and otherwise falls back.

### 1.2 XDEC: decoding FP4 with a shift and a mask

**Rule of thumb: the cheapest conversion is no conversion; put the bits where the destination format already expects them.**

NVFP4 stores each weight as a 4-bit e2m1 code (sign, 2 exponent bits, 1 mantissa bit, values $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$) plus an FP8 E4M3 scale per 16 weights. The textbook conversion extracts a nibble, looks it up or computes it, and converts to BF16: several ALU instructions per value, executed for every weight byte in the inner loop. XDEC (credited in the README to PhilippMarquardt) does it in roughly one shift and one AND per **two** values.

![Worked example: an FP4 code dropped into four fixed BF16 bit positions becomes the value times two to the minus 126](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-4.webp)

The trick is visible in the mask `0x81C0`. It keeps BF16 bit 15 (sign), bits 8 and 7 (the two *lowest* exponent bits) and bit 6 (the top mantissa bit). Drop an e2m1 code into exactly those four positions and you get a valid BF16 number whose exponent field is the code's exponent $e \in \{0,1,2,3\}$, so its value is the e2m1 value times $2^{-126}$. For $e = 0$ it lands as a BF16 subnormal, which is still exact. The leftover power of two is folded into the scales. You can check all 16 codes:

```python
# Minimal re-implementation: an e2m1 code placed at BF16 bits 15, 8, 7, 6 equals value * 2^-126.
import numpy as np

def bf16_bits_to_float(u16: int) -> np.float32:
    return np.array([u16 << 16], dtype=np.uint32).view(np.float32)[0]

def e2m1_value(code: int) -> float:
    s, e, m = code >> 3, (code >> 1) & 3, code & 1
    mag = m * 0.5 if e == 0 else 2.0 ** (e - 1) * (1 + m * 0.5)
    return -mag if s else mag

def place(code: int) -> int:
    s, e, m = code >> 3, (code >> 1) & 3, code & 1
    return (s << 15) | (e << 7) | (m << 6)          # exactly the bits under mask 0x81C0

for c in range(16):
    assert bf16_bits_to_float(place(c)) == np.float32(e2m1_value(c) * 2.0 ** -126)
print("all 16 FP4 codes decode exactly")
```

That handles one code. The clever part is getting **many** codes out of one 32-bit register with almost no work. The kernel takes a stored 64-bit pair `(w0, w1)` and forms eight shifted or rotated views of it: `w0`, `w0<<2 ^ f`, `w0<<6`, `rotl(w0,12)`, `w1`, `w1<<4`, `rotl(w1,10)`, `rotl(w1,14) ^ f`, where `f = __byte_perm(w0, w1, 0x6341)`. Each view ANDed with `0x81C081C0` exposes two codes, one per BF16 half. Sixteen codes, eight registers, a shift and a mask each.

Shifted views of the same word overlap, so a stored bit appears in several outputs. The stored word therefore cannot be the raw nibbles. It is an **XOR pre-encoding**: the decode map is linear over GF(2) (64 bits in, 64 code bits out), so the packer builds the decode of every single-bit input, inverts that 64×64 binary matrix once with Gauss-Jordan elimination, and stores whatever word decodes to the wanted codes. A bijection, so the encoding is lossless.

```python
# kernels/ops/moe/muse_spark_nvfp4_w4a16_moe.py: the decode the kernels perform, mirrored on the host
def _decoded(pair: int) -> int:
    """FP4 codes the kernels' decode() reads from a stored word pair."""
    w0, w1 = pair & 0xFFFFFFFF, pair >> 32
    rotl = lambda x, n: (x << n | x >> (32 - n)) & 0xFFFFFFFF
    f = (
        (w0 >> 8 & 255) | (w1 & 255) << 8 | (w0 >> 24) << 16 | (w1 >> 16 & 255) << 24
    )  # __byte_perm(w0, w1, 0x6341)
    regs = (w0, w0 << 2 ^ f, w0 << 6, rotl(w0, 12), w1, w1 << 4, rotl(w1, 10), rotl(w1, 14) ^ f)
    ...

@functools.cache
def _tables(device: torch.device) -> torch.Tensor:
    """enc[i, b]: the stored word pair (int64) that decodes to byte b at code bits 8i .. 8i + 7, 0 elsewhere."""
    # decode() is linear over GF(2): Gauss-Jordan on the 64 one-bit pairs
```

On the device, each decoded pair is multiplied by its scale with one `mul.rn.bf16x2`:

```cpp
// kernels/jit/csrc/muse_spark/moe_w4a16.cuh: XDEC on the device (c_x8 = {4, 64, 16}: shifts by 2, 6, 4)
#define M_BF 0x81C081C0u
DEVI void dq4(u32 q, u32 qp, int j, u32 R, u32* a) {
  const u32 F = j == 0 ? __byte_perm(q, qp, 0x6341) : __byte_perm(qp, q, 0x6341);
  u32 o[4];
  o[0] = q & M_BF;
  if (j == 0) {
    o[1] = ((q * c_x8[0]) ^ F) & M_BF;
    o[2] = (q * c_x8[1]) & M_BF;
    o[3] = rotl(q, 12) & M_BF;
  } else {
    o[1] = (q * c_x8[2]) & M_BF;
    o[2] = rotl(q, 10) & M_BF;
    o[3] = (rotl(q, 14) ^ F) & M_BF;
  }
  a[0] = bmul2s<0>(o[0], R);
  a[1] = bmul2s<1>(o[1], R);
  ...
```

**The scales get the same treatment.** E4M3 scale bytes are stored as `byte - 0x40`, a 6-bit value, and unpacked to BF16 with one mask and one OR: `R = (w & 0x03F003F0) | 0x78007800`, which puts the 6 bits under a fixed exponent base so that the BF16 equals the E4M3 scale times $2^{112}$. The product of a decoded code and a decoded scale has at most about 6 significant bits, so the BF16 multiply is exact (my inference from the bit widths). Each 256×256 weight block is 32,768 bytes of codes plus 3,072 bytes of scales, 4.375 bits per weight against standard NVFP4's 4.5. The 6-bit scale needs every scale to be zero or in $[2, 448]$. The layer checks this at load with a MIN all-reduce across ranks so that all eight GPUs take the same path, and falls back otherwise.

**Intuition:** pre-shuffle the bits on disk so that at run time each value falls into place with one shift and one mask. The unshuffling was solved once, offline, as a linear system.

### 1.3 BF12: lossless 12.5-bit storage of BF16 weights

*Added after the contest: the winning entry kept these two layers in BF16.*

**Rule of thumb: "lossless compression of floats" is usually a lie, except when neighbouring values share an exponent.**

The NVFP4 checkpoint keeps two MoE layers, 0 and 61, in BF16. They are the largest weights per layer and the most bandwidth-bound part of a step. BF12 stores them in **12.5 bits per weight, bit-exact**.

![BF12 layout: the low byte stored verbatim, the high byte replaced by sign plus a 3-bit step below the block maximum](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-5.webp)

Split a BF16 value into its low byte (exponent bit 0 plus the 7 mantissa bits) and its high byte (sign plus exponent bits 7 to 1). Keep the low byte verbatim. For the high byte, note that within a 64-weight block along K, the weights have similar magnitude. So store once per row per block the maximum $MH$ of `exp >> 1`, and per weight only a 4-bit code $c = \text{sign} \ll 3 \,|\, d$ with $d = MH - (\text{exp} \gg 1)$ in 0 to 7. That covers 16 binades below the block's largest weight. The rare weight outside that window (an exact zero, a tiny outlier) is written out in full in a per-chunk patch list. The figure's bottom bar is the payoff: 8 + 4 + 0.5 bits of overhead is 12.5 bits, 78% of BF16's bytes.

Decoding is SIMD within a register. The high byte equals `MH - c + 17 * (c & 8)`: when the sign bit of `c` is set, `c = 8 + d`, and $-8 + 17 \cdot 8 = +128$ restores the sign bit. Because $MH \geq 15$, no byte ever borrows from its neighbour, so four high bytes decode in one 32-bit subtraction. Here is the format end to end:

```python
# Minimal re-implementation of BF12 pack/unpack for [rows, 64] blocks; verifies bit-exactness.
import numpy as np

def bf12_pack(w):
    u = (w.view(np.uint32) >> 16).astype(np.uint16)          # BF16 bit patterns
    hi, lo = u >> 8, (u & 0xFF).astype(np.uint8)
    eh = (hi & 0x7F).astype(np.int32)                        # exp >> 1
    mh = eh.max(axis=1, keepdims=True)                       # stored once per row per block
    assert (mh >= 15).all()                                  # the no-borrow condition
    d = mh - eh
    code = (((hi >> 7).astype(np.int32) << 3) | np.minimum(d, 7)).astype(np.uint8)
    patches = {(int(r), int(k)): int(u[r, k]) for r, k in zip(*np.nonzero(d > 7))}
    return lo, code, mh.astype(np.uint8), patches

def bf12_unpack(lo, code, mh, patches):
    c = code.astype(np.int32)
    hi = (mh.astype(np.int32) - c + 17 * (c & 8)) & 0xFF     # sign restored by +17*8 - 8
    u = ((hi << 8) | lo).astype(np.uint16)
    for (r, k), v in patches.items():
        u[r, k] = v
    return u

rng = np.random.default_rng(0)
w = (rng.standard_normal((128, 64)) * 0.02).astype(np.float32)
w[3, 5], w[7, 9] = 0.0, 1e-9                                  # outliers that need patches
w = ((w.view(np.uint32) >> 16) << 16).view(np.float32)       # snap to the BF16 grid
lo, code, mh, patches = bf12_pack(w)
assert (bf12_unpack(lo, code, mh, patches) == (w.view(np.uint32) >> 16)).all()
print("bit-exact; patched", len(patches), "of", w.size)     # bit-exact; patched 2 of 8192
```

The device version decodes four weights per instruction and interleaves bytes with `prmt`:

```cpp
// kernels/jit/csrc/muse_spark/moe_bf16_big.cuh: bf12_dec
// A bf16 = its low byte (stored) | high byte << 8, high = sign << 7 | exp >> 1 = MH - c + 17 (c & 8) per byte
// for code c = sign << 3 | d (no borrow: MH >= 15): one prmt of a low-byte word and a high-byte word per register
  const u32 M[2] = {prmt(w.mh, 0u, 0x0000u), prmt(w.mh, 0u, 0x1111u)}, cs[2] = {w.cw.x, w.cw.y};
  const uint2 lw[2] = {w.l0, w.l1};
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const u32 c = cs[p], ce = c & 0x0F0F0F0Fu, co = (c >> 4) & 0x0F0F0F0Fu;
    const u32 he = M[p] - ce + (ce & 0x08080808u) * 17u, ho = M[p] - co + (co & 0x08080808u) * 17u;
    a[0][p] = prmt(lw[p].x, he, 0x5140u);
    a[0][p + 2] = prmt(lw[p].x, he, 0x7362u);
    a[1][p] = prmt(lw[p].y, ho, 0x5140u);
    a[1][p + 2] = prmt(lw[p].y, ho, 0x7362u);
  }
  // ... then each lane with patches (bit-plane counts, <= 3) overwrites those A-register halves from the entry list
```

A chunk (one expert, a 128-row slice, a 64-wide K block: 8,192 weights) occupies 12,800 bytes, laid out in the exact order the RS-wgmma A fragments want, so each thread does three conflict-free 8-byte shared-memory loads per code word. Packing refuses, and the layer stays BF16, if $MH \lt 15$ or if patches exceed fixed budgets (3 per code word, 30 per half chunk).

The measured effect, from the code's docstrings: **1.41 GB less per GPU**, and 11 to 21% less time than BF16 on decode, verify and extend shapes, close to the 22% byte cut. One honest exception is recorded too: 16K-token prefill chunks run 16% *slower*, "at the 700 W cap: the decode competes with the MMA". Outputs are bit-identical to running the BF16 weights through the same kernel; against an FP64 reference, the worst element error over 92 shapes is 0.80 ulp versus 1.01 for the BF16 path it replaces.

**Intuition:** inside a block, store "how big" once and "how many steps down" per weight; write the rare outlier out in full on the side.

### 1.4 Balancing experts across ranks: replica slots and dynamic guests

**Rule of thumb: under expert parallelism the slowest rank sets the layer time, so balance the maximum, not the mean.**

Routing is skewed and changes every batch. If rank 3 happens to own the batch's hot experts, the other seven ranks wait for it at the next collective. (The general problem is covered in [MoE routing and the load imbalance problem](/blog/machine-learning/inference-engineering/moe-inference-routing-expert-parallel-and-the-load-imbalance-problem).) The build attacks it two ways, depending on batch size.

![Per-rank load bars before and after the greedy planner moves two replicated experts off the busiest rank](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-6.webp)

In this illustrative batch, two moves take the makespan from 520 to 330: compare the tallest bar before and after, not the average.

**Static replica slots (decode and verify, up to 256 tokens).** Pulling weights over NVLink per batch is too slow for a 5 ms step. Instead, each rank keeps resident copies of 6 other ranks' experts per MoE layer, chosen by a fixed spread rather than from load statistics (`SLOT_PEER = (1, 4, 2, 3, 5, 6, 7)`). Each batch, **every CTA on every rank runs the same deterministic greedy** on the routing histogram, so all ranks agree on the plan without exchanging a message. The cost of an expert with $n$ routed tokens at tile size $T$ is $64 \lceil n/T \rceil + n$: a tile overhead plus per-token work. Here is the greedy in plain Python:

```python
# Minimal re-implementation of the in-kernel replica plan (one MoE layer, 8 ranks).
import math

def tile_cost(n: int, T: int = 32) -> int:
    return 64 * math.ceil(n / T) + n if n else 0

def plan(routes, home, holders, T=32):
    """routes[e]: tokens routed to expert e; home[e]: owning rank;
    holders[e]: ranks holding a replica of e. Returns {expert: rank that runs it}."""
    run_on = dict(home)
    load = [0] * 8
    for e, n in routes.items():
        load[home[e]] += tile_cost(n, T)
    while True:
        r = max(range(8), key=lambda q: load[q])            # busiest rank
        best = None
        for e, n in routes.items():
            if run_on[e] != r:
                continue
            c = tile_cost(n, T)
            for g in holders.get(e, ()):                    # ranks with a copy of e
                if load[g] + c < load[r] and (best is None or load[g] + c < best[0]):
                    best = (load[g] + c, e, g)
        if best is None:
            return run_on                                   # no move lowers the maximum
        _, e, g = best
        c = tile_cost(routes[e], T)
        load[r] -= c; load[g] += c; run_on[e] = g
```

The kernel version is the same loop written for one warp, with the argmax and argmin done by `__reduce_max_sync` / `__reduce_min_sync` and ties broken by packing (load, expert, rank) into one integer:

```cpp
// kernels/jit/csrc/muse_spark/moe_w4a16.cuh: replica plan, one warp, identical on every CTA
    for (;;) {
      const int mx = __reduce_max_sync(~0u, ld * 8 + 7 - (lane & 7)), lmax = mx >> 3, r = 7 - (mx & 7),
                ldn = ld * 64 + nd;
      unsigned best = ~0u;
      for (int k = 0; k < 2; ++k) {
        const int g = cw[k] == ch[k] ? cg[k] : ch[k], gl = shfl(ldn, g), lg = gl >> 6, ng = gl & 63;
        if (cv[k] && cw[k] == r && lg + cwt[k] < lmax && ng < 32)
          best = min(best, ((unsigned)lg << 16) | ((unsigned)ce[k] << 8) | (unsigned)g);
      }
      best = __reduce_min_sync(~0u, best);
      if (best == ~0u) break;
      const int e = (best >> 8) & 255, g = best & 255;
      for (int k = 0; k < 2; ++k)
        if (cv[k] && ce[k] == e) cw[k] = g;
      const int wm = pwt(pcn(pcnt, e), T);
      ld += (lane == g ? wm : 0) - (lane == r ? wm : 0);
      nd += (lane == g) - (lane == r);
    }
```

**Dynamic guest experts (sequence-parallel prefill, 769 tokens and up).** At prefill sizes there is time to move weights. Each rank maps every peer's expert tensors through CUDA IPC at startup, and per batch picks up to **2 guest experts** to run on behalf of an overloaded rank. The guest's weights stream over NVLink from the peer's HBM while helper warps gather activation rows, and consumers wait on a per-block counter before touching the guest's tiles. The planner weights each rank's load by its **measured speed** from the previous batch (`w[q] = clamp(8192 * dur[q] / sum(dur), 1, 4095)`), so a rank that ran slow for any reason gets relief. This one is upstream.

**Intuition:** spare keys to a few neighbours' houses, cut in advance. Each batch, everyone independently does the same arithmetic to decide who covers for whom, so nobody has to phone anyone.

**Second-order gotcha:** CUDA IPC cannot map PyTorch's `expandable_segments` allocations, so dynamic guests turn themselves off under that allocator setting. And replica slots cost 9.2 GiB per GPU, which is why Part 5 turns them off at long context.

### 1.5 Small-M GEMV and an FP32 router made of two BF16 halves

The dense projections (qkv, o_proj) and the router see M of 1 to 256 tokens at decode and verify. cuBLAS wastes most of the MMA M dimension there, and split-K needs a separate reduce. The build's TileLang GEMV (`hopper_bf16_small_m_gemv.py`, on for this model only) uses the same swap-AB layout as the MoE kernel, a single-thread TMA producer, and **split-K across a thread-block cluster**: up to 8 CTAs push partial sums into the owning CTA's shared memory with `st.async.shared::cluster`, so the reduce never touches HBM.

The router wants FP32 accuracy, but BF16 tensor cores are what is fast. The answer is to split the FP32 weight $w$ into $w_{hi} = \text{bf16}(w)$ and $w_{lo} = \text{bf16}(w - w_{hi})$, interleave them in groups of 8 experts, and add the two accumulators in registers:

```python
# srt/models/muse_spark.py: the FP32 router as interleaved BF16 hi/lo halves
        hi = w.to(torch.bfloat16)
        lo = (w - hi.to(torch.float32)).to(torch.bfloat16)
        g = self._split2_g = 8 if e % 8 == 0 else e
        self._split2_hilo = (
            torch.stack([hi.view(e // g, g, k), lo.view(e // g, g, k)], 1)
            .reshape(2 * e, k)
            .t()
            .contiguous()
        )
```

With the 8/8 interleave, a thread's accumulator rows `i` and `i+8` hold the hi and lo of the same expert, so the final add is free. The code comment notes that splitting K six ways keeps the error below cuBLAS's own split2 path.

## Part 2. Communication: making TP8 cheaper than it looks

Every layer under TP8 has an all-reduce after o_proj and an all-gather around the MoE. At decode sizes these are latency problems, not bandwidth problems: a few KB per rank, dominated by kernel launches, barriers and HBM round trips. The build's theme here is **fold the communication into the compute on either side of it**.

### 2.1 The all-reduce fused with the attention-boundary norms

*Added after the contest: in the winning entry o_proj wrote into the all-reduce's workspace, but the reduce and the norms were still separate kernels.*

**Rule of thumb: whoever receives the data should finish the work on it.**

After attention, Muse Spark does o_proj, a TP8 all-reduce, then a "post-norm + gated residual + pre-norm" at the attention boundary. Stock runs this as three kernels with the reduced row round-tripping through HBM twice.

![Two lanes on one time axis: stock runs o_proj, all-reduce and norm as three kernels with three HBM round trips, the fused path runs them as one](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-7.webp)

Count the HBM round trips in each lane: three in stock, one fused. `all_reduce_norm_residual.cuh` runs the custom all-reduce's **own** algorithm for the size, with the same rank-order FP32 sums and BF16 rounding, and feeds each reduced row straight into the norm arithmetic. The output is bit-identical to all-reduce followed by the norm kernel. Four details make it fast:

- **The residual is prefetched into L2 during the exchange**, "without touching the SM", so the norm finds it warm when the row arrives.
- **A row is spread over a cluster of CTAs.** Each CTA does a slice of the norm, and only per-warp partial sums cross the cluster, through distributed shared memory (`st.async ... mbarrier::complete_tx`).
- **The producer pushes.** The o_proj GEMV writes its partial output directly into peers' reduce-scatter slots, so the all-reduce kernel starts with its push already done.
- **The algorithm adapts to the size**: 1-shot (left unfused for 8 or fewer rows), 2-shot, NVLS multicast with `multimem.ld_reduce`, and "split" variants with 16 dedicated reducer CTAs once rows exceed one per SM.

The 2-shot owner step shows the bit-identity trick. The rank that reduces a chunk also writes it into its own (r, r) slot, which the unfused kernel leaves unused, so every downstream CTA finds its row in one place regardless of who owns it:

```cpp
// kernels/jit/csrc/muse_spark/all_reduce_norm_residual.cuh: 2-shot owner reduction
      Vec out = reduce_vec(v);
      Lamport::clear_pos_zero(out.data());
      // the (r, r) slot carries this rank's own reduced chunk to its row CTAs
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i)
        ptx::st_relaxed_16B(out, epoch.slot_ptr(/*dst=*/i, /*src=*/r), chunk_vecs + j);
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i)
        if (i != r) ptx::st_global_16B(pos_zero(), epoch.slot_ptr(/*dst=*/r, /*src=*/i), j);
```

The Lamport buffers are pre-filled with `0xFFFF`, a NaN no rounding can produce, which serves as "not arrived yet": consumers spin on the data itself rather than a separate flag.

**Intuition:** instead of mailing the summed row home and having a second worker open it, the worker who receives each piece normalizes it on the spot, and spends the network wait prefetching what it will need.

### 2.2 Pull reduce-scatter, early PDL triggers and a flatter barrier

Three smaller communication changes ride along.

**Reduce-scatter as half an all-reduce.** An all-reduce is a reduce-scatter followed by an all-gather. When a layer only needs its own slice (sequence-parallel paths do), the build runs the custom all-reduce's 2-shot pull kernel and simply stops halfway, storing locally:

```cpp
// kernels/jit/csrc/distributed/custom_all_reduce.cuh: the 2-shot pull kernel with kScatter
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    if constexpr (kScatter)
      vec.store(params.output, vid);
    else
      impl.store_multi(vec, vid);
  }
```

**PDL at kernel start.** All four all-reduce kernels now trigger programmatic dependent launch at their *start*: the next kernel's launch and prologue overlap the entire collective, and it waits (`griddepcontrol.wait`) only before reading the output.

**A barrier without contended atomics.** The old barrier had every rank atomically increment a shared semaphore that the owner spun on. The new one gives each (owner, source) pair its own 32-bit slot: each thread `tx < W` does a plain release store into peer `tx`'s slot for this rank, then spins on its own slot from `tx`. No cross-GPU read-modify-write, no single hot counter (the motive is my inference; the code shows the change):

```cpp
// kernels/jit/include/sgl_kernel/distributed/communicator.cuh: per-pair barrier slots
      const uint32_t want = m_counter + n + 1;
      uint32_t* const out = slot(tx, m_rank);
      if constexpr (kNeedFence) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(out), "r"(want) : "memory");
      } else { ... }
      const uint32_t* const in = slot(m_rank, tx);
      while (static_cast<int32_t>((kNeedFence ? ptx::load_acquire_sys(in) : ptx::load_relaxed_sys(in)) - want) < 0)
```

### 2.3 Data as its own doorbell: all-gather fused with RMSNorm

*Added after the contest: the winning entry enabled SGLang's fused projection + all-gather and all-gather + norm-residual kernels on H200, but not this one.*

Before the MoE, Muse Spark computes a `pre_expert_proj` split across TP ranks, all-gathers it, and applies an RMSNorm. The fused `gemm_ag_rmsnorm` has each rank compute its column slice and **multicast** it (`st_multimem_16B`) into every rank's buffer. How does a receiver know a slot has arrived without a flag and a barrier? It reserves one bit pattern as "empty": +0.0. Real zeros are rewritten as −0.0, which is numerically identical:

```cpp
// kernels/jit/csrc/muse_spark/all_gather_rmsnorm.cuh: +0.0 means "not arrived"
      // +0.0 is the "not arrived" marker; -0.0 is numerically identical
      uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
        if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
      }
      ptx::st_multimem_16B(raw, params.ws_mc + half_off + (params.rank * num_local + elem) * sizeof(bf16_t), 0);
```

Each row is then normalized with the exact thread map and arithmetic of the stock RMSNorm kernel, so the result is bit-identical to all-gather then RMSNorm, "while the gathered rows never round-trip through global memory". A related row-spread variant at the FFN boundary measured −0.6 to −1.4 µs per call at 4 to 8 CTAs per row, and +0.4 to +0.9 µs at one, so the code picks it only when a row spans at least 4 CTAs. Small numbers, but they are paid 62 layers times every step.

**Intuition:** a slot is full when it stops holding the one bit pattern a real value can never have.

### 2.4 Sequence-parallel prefill with symmetric-memory pushes

Long prefills under plain TP8 replicate attention-side work on every rank. Sequence parallelism (SP, upstream) splits the extend tokens across the 8 ranks instead, which costs exchanges at every layer: qkv all-gather, o_proj all-to-all, expert dispatch and combine, routing. The build replaces those collectives with **pushes into symmetric memory**: each sender writes directly into each receiver's buffer over NVLink, then one barrier. The destination order is rotated by sender rank so that eight senders do not all hit receiver 0 first:

```c
// srt/layers/muse_spark/muse_spark_sp_experts.py (NVRTC source): o_proj all-to-all as direct pushes
extern "C" __global__ void __launch_bounds__(512) sp_push_a2a(const uint4* __restrict__ x,
    const u64* __restrict__ dst, int rows, int k16, int kf16, int me) {
  const int p = (blockIdx.y + me) % gridDim.y;  // rotated by sender: the senders spread over the receivers
  uint4* d = AS(uint4, dst[p]) + me * k16;
  const uint4* s = x + (i64)p * rows * k16;
  const i64 n = (i64)rows * k16;
  for (i64 i = blockIdx.x * 512LL + threadIdx.x; i < n; i += gridDim.x * 512LL) {
    const i64 r = i / k16;
    d[r * kf16 + (i - r * k16)] = s[i];
  }
}
```

The same idea runs through the rest of SP. The prefill attention kernel can write its output directly into the o_proj owners' receive buffers, so no all-to-all kernel runs at all. The MoE kernel pushes each route's output row to its token's owner, which sums the 8 routes with its top-k weights. The qkv all-gather copies peer shards on a side stream while the main stream multiplies its own rows first, then each peer's rows as they land.

### 2.5 Gathering o_proj on a copy engine

*Added after the contest: the winning entry kept every full copy resident.*

SP needs the **full** o_proj weight on every rank, which for every layer is 8× the TP shard, about 7.75 GiB per GPU. That is the layout the contest entry used. The published build, above a 262,144-token context, keeps only layer 0's full copy plus two ping-pong slots, and gathers the next layer's weight while the current layer runs.

<figure class="blog-anim">
<svg viewBox="0 0 800 500" role="img" aria-label="Ping-pong o_proj prefetch: while layer i runs attention, o_proj and FFN on the compute stream, a copy engine gathers the next layer's o_proj shards from eight peers into the other slot, in rotated order; the two slots swap roles every layer" style="width:100%;height:auto;max-width:820px">
<style>
.a1-box{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.a1-t{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.a1-s{font:500 12px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.a1-big{font:700 18px ui-sans-serif,system-ui;fill:var(--accent,#6366f1)}
.a1-hl{fill:var(--accent,#6366f1);opacity:0}
.a1-fill{fill:var(--accent,#6366f1);opacity:.35;transform-box:fill-box;transform-origin:left center}
.a1-sh{fill:var(--accent,#6366f1);opacity:0}
.a1-ln{stroke:var(--accent,#6366f1);stroke-width:2.5;opacity:0}
.a1-c2,.a1-c3,.a1-c4,.a1-r0,.a1-f1{opacity:0}
@keyframes a1-cnt{0%,24.9%{opacity:1}25%,100%{opacity:0}}
.a1-c1{animation:a1-cnt 12s linear 0s infinite}
.a1-c2{animation:a1-cnt 12s linear -9s infinite}
.a1-c3{animation:a1-cnt 12s linear -6s infinite}
.a1-c4{animation:a1-cnt 12s linear -3s infinite}
@keyframes a1-pA{0%,29.9%{opacity:.28}30%,100%{opacity:0}}
@keyframes a1-pO{0%,29.9%{opacity:0}30%,44.9%{opacity:.28}45%,100%{opacity:0}}
@keyframes a1-pF{0%,44.9%{opacity:0}45%,99.9%{opacity:.28}100%{opacity:0}}
.a1-hA{animation:a1-pA 3s linear infinite}.a1-hO{animation:a1-pO 3s linear infinite}.a1-hF{animation:a1-pF 3s linear infinite}
@keyframes a1-fill0{0%,22.4%{transform:scaleX(1)}22.5%{transform:scaleX(0)}50%,100%{transform:scaleX(1)}}
@keyframes a1-fill1{0%,72.4%{transform:scaleX(1)}72.5%{transform:scaleX(0)}100%{transform:scaleX(1)}}
.a1-g0{animation:a1-fill0 6s linear infinite}.a1-g1{animation:a1-fill1 6s linear infinite}
@keyframes a1-on1{0%,49.9%{opacity:1}50%,100%{opacity:0}}
@keyframes a1-on2{0%,49.9%{opacity:0}50%,100%{opacity:1}}
.a1-f0,.a1-r1,.a1-k1{animation:a1-on1 6s linear infinite}.a1-r0,.a1-f1,.a1-k0{animation:a1-on2 6s linear infinite}
@keyframes a1-m00{0%,22.4%{opacity:0;transform:translate(0,0)}22.5%{opacity:1;transform:translate(0,0)}29.0%{opacity:1;transform:translate(-203px,-169px)}30.0%,100%{opacity:0;transform:translate(-203px,-169px)}}
.a1-m00{animation:a1-m00 6s ease-in-out infinite}
@keyframes a1-m01{0%,25.2%{opacity:0;transform:translate(0,0)}25.3%{opacity:1;transform:translate(0,0)}31.8%{opacity:1;transform:translate(-281px,-169px)}32.8%,100%{opacity:0;transform:translate(-281px,-169px)}}
.a1-m01{animation:a1-m01 6s ease-in-out infinite}
@keyframes a1-m02{0%,28.0%{opacity:0;transform:translate(0,0)}28.1%{opacity:1;transform:translate(0,0)}34.6%{opacity:1;transform:translate(-359px,-169px)}35.6%,100%{opacity:0;transform:translate(-359px,-169px)}}
.a1-m02{animation:a1-m02 6s ease-in-out infinite}
@keyframes a1-m03{0%,30.8%{opacity:0;transform:translate(0,0)}30.9%{opacity:1;transform:translate(0,0)}37.4%{opacity:1;transform:translate(-437px,-169px)}38.4%,100%{opacity:0;transform:translate(-437px,-169px)}}
.a1-m03{animation:a1-m03 6s ease-in-out infinite}
@keyframes a1-m04{0%,33.6%{opacity:0;transform:translate(0,0)}33.7%{opacity:1;transform:translate(0,0)}40.2%{opacity:1;transform:translate(221px,-169px)}41.2%,100%{opacity:0;transform:translate(221px,-169px)}}
.a1-m04{animation:a1-m04 6s ease-in-out infinite}
@keyframes a1-m05{0%,36.4%{opacity:0;transform:translate(0,0)}36.5%{opacity:1;transform:translate(0,0)}43.0%{opacity:1;transform:translate(143px,-169px)}44.0%,100%{opacity:0;transform:translate(143px,-169px)}}
.a1-m05{animation:a1-m05 6s ease-in-out infinite}
@keyframes a1-m06{0%,39.2%{opacity:0;transform:translate(0,0)}39.3%{opacity:1;transform:translate(0,0)}45.8%{opacity:1;transform:translate(65px,-169px)}46.8%,100%{opacity:0;transform:translate(65px,-169px)}}
.a1-m06{animation:a1-m06 6s ease-in-out infinite}
@keyframes a1-m07{0%,42.0%{opacity:0;transform:translate(0,0)}42.1%{opacity:1;transform:translate(0,0)}48.6%{opacity:1;transform:translate(-13px,-169px)}49.6%,100%{opacity:0;transform:translate(-13px,-169px)}}
.a1-m07{animation:a1-m07 6s ease-in-out infinite}
@keyframes a1-m10{0%,72.4%{opacity:0;transform:translate(0,0)}72.5%{opacity:1;transform:translate(0,0)}79.0%{opacity:1;transform:translate(7px,-169px)}80.0%,100%{opacity:0;transform:translate(7px,-169px)}}
.a1-m10{animation:a1-m10 6s ease-in-out infinite}
@keyframes a1-m11{0%,75.2%{opacity:0;transform:translate(0,0)}75.3%{opacity:1;transform:translate(0,0)}81.8%{opacity:1;transform:translate(-71px,-169px)}82.8%,100%{opacity:0;transform:translate(-71px,-169px)}}
.a1-m11{animation:a1-m11 6s ease-in-out infinite}
@keyframes a1-m12{0%,78.0%{opacity:0;transform:translate(0,0)}78.1%{opacity:1;transform:translate(0,0)}84.6%{opacity:1;transform:translate(-149px,-169px)}85.6%,100%{opacity:0;transform:translate(-149px,-169px)}}
.a1-m12{animation:a1-m12 6s ease-in-out infinite}
@keyframes a1-m13{0%,80.8%{opacity:0;transform:translate(0,0)}80.9%{opacity:1;transform:translate(0,0)}87.4%{opacity:1;transform:translate(-227px,-169px)}88.4%,100%{opacity:0;transform:translate(-227px,-169px)}}
.a1-m13{animation:a1-m13 6s ease-in-out infinite}
@keyframes a1-m14{0%,83.6%{opacity:0;transform:translate(0,0)}83.7%{opacity:1;transform:translate(0,0)}90.2%{opacity:1;transform:translate(431px,-169px)}91.2%,100%{opacity:0;transform:translate(431px,-169px)}}
.a1-m14{animation:a1-m14 6s ease-in-out infinite}
@keyframes a1-m15{0%,86.4%{opacity:0;transform:translate(0,0)}86.5%{opacity:1;transform:translate(0,0)}93.0%{opacity:1;transform:translate(353px,-169px)}94.0%,100%{opacity:0;transform:translate(353px,-169px)}}
.a1-m15{animation:a1-m15 6s ease-in-out infinite}
@keyframes a1-m16{0%,89.2%{opacity:0;transform:translate(0,0)}89.3%{opacity:1;transform:translate(0,0)}95.8%{opacity:1;transform:translate(275px,-169px)}96.8%,100%{opacity:0;transform:translate(275px,-169px)}}
.a1-m16{animation:a1-m16 6s ease-in-out infinite}
@keyframes a1-m17{0%,92.0%{opacity:0;transform:translate(0,0)}92.1%{opacity:1;transform:translate(0,0)}98.6%{opacity:1;transform:translate(197px,-169px)}99.6%,100%{opacity:0;transform:translate(197px,-169px)}}
.a1-m17{animation:a1-m17 6s ease-in-out infinite}
@media (prefers-reduced-motion:reduce){.a1-c1,.a1-c2,.a1-c3,.a1-c4,.a1-hA,.a1-hO,.a1-hF,.a1-g0,.a1-g1,.a1-f0,.a1-f1,.a1-r0,.a1-r1,.a1-k0,.a1-k1,.a1-sh{animation:none!important}.a1-hF{opacity:.28}.a1-g0{transform:scaleX(.5)}.a1-sh{opacity:1}.a1-k1{opacity:1}.a1-f0,.a1-r1{opacity:1}}
</style>
<text class="a1-big a1-c1" x="20" y="34">layer i = 1</text>
<text class="a1-big a1-c2" x="20" y="34">layer i = 2</text>
<text class="a1-big a1-c3" x="20" y="34">layer i = 3</text>
<text class="a1-big a1-c4" x="20" y="34">layer i = 4</text>
<text class="a1-s" x="170" y="34">one layer per 3 s; o_proj reads slot i%2, the copy engine fills slot (i+1)%2</text>
<text class="a1-t" x="20" y="96">compute</text>
<text class="a1-s" x="20" y="112">stream</text>
<rect class="a1-box" x="110" y="64" width="160" height="56" rx="8"/>
<rect class="a1-hl a1-hA" x="110" y="64" width="160" height="56" rx="8"/>
<text class="a1-t" x="190" y="97" text-anchor="middle">attention</text>
<rect class="a1-box" x="280" y="64" width="190" height="56" rx="8"/>
<rect class="a1-hl a1-hO" x="280" y="64" width="190" height="56" rx="8"/>
<text class="a1-t" x="375" y="97" text-anchor="middle">o_proj (reads slot i%2)</text>
<rect class="a1-box" x="480" y="64" width="300" height="56" rx="8"/>
<rect class="a1-hl a1-hF" x="480" y="64" width="300" height="56" rx="8"/>
<text class="a1-t" x="630" y="97" text-anchor="middle">FFN (copy engine runs now)</text>
<line class="a1-ln a1-k0" x1="290" y1="190" x2="350" y2="122"/>
<line class="a1-ln a1-k1" x1="500" y1="190" x2="410" y2="122"/>
<text class="a1-t" x="210" y="182">slot 0</text>
<rect class="a1-box" x="210" y="190" width="160" height="60" rx="8"/>
<rect class="a1-fill a1-g0" x="216" y="196" width="148" height="48" rx="5"/>
<text class="a1-s a1-f0" x="290" y="225" text-anchor="middle">filling for layer i+1</text>
<text class="a1-s a1-r0" x="290" y="225" text-anchor="middle">read by o_proj (layer i)</text>
<text class="a1-t" x="420" y="182">slot 1</text>
<rect class="a1-box" x="420" y="190" width="160" height="60" rx="8"/>
<rect class="a1-fill a1-g1" x="426" y="196" width="148" height="48" rx="5"/>
<text class="a1-s a1-f1" x="500" y="225" text-anchor="middle">filling for layer i+1</text>
<text class="a1-s a1-r1" x="500" y="225" text-anchor="middle">read by o_proj (layer i)</text>
<text class="a1-s" x="620" y="214">each slot holds one</text>
<text class="a1-s" x="620" y="230">layer's full o_proj</text>
<text class="a1-t" x="20" y="446">copy engine, during FFN: rank 3 pulls P4, P5, P6, P7, P0, P1, P2, then its own P3</text>
<text class="a1-s" x="20" y="464">every rank starts one peer further on, so no peer link carries two pulls at once</text>
<rect class="a1-box" x="40" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="76" y="416" text-anchor="middle">P0</text>
<rect class="a1-box" x="132" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="168" y="416" text-anchor="middle">P1</text>
<rect class="a1-box" x="224" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="260" y="416" text-anchor="middle">P2</text>
<rect class="a1-box" x="316" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="352" y="416" text-anchor="middle">P3</text>
<rect class="a1-box" x="408" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="444" y="416" text-anchor="middle">P4</text>
<rect class="a1-box" x="500" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="536" y="416" text-anchor="middle">P5</text>
<rect class="a1-box" x="592" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="628" y="416" text-anchor="middle">P6</text>
<rect class="a1-box" x="684" y="362" width="72" height="36" rx="6"/>
<text class="a1-t" x="720" y="416" text-anchor="middle">P7</text>
<rect class="a1-sh a1-m00" x="436" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m01" x="528" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m02" x="620" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m03" x="712" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m04" x="68" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m05" x="160" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m06" x="252" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m07" x="344" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m10" x="436" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m11" x="528" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m12" x="620" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m13" x="712" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m14" x="68" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m15" x="160" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m16" x="252" y="371" width="16" height="18" rx="3"/>
<rect class="a1-sh a1-m17" x="344" y="371" width="16" height="18" rx="3"/>
<text class="a1-s" x="20" y="488">resident full copies for every layer: ~7.75 GiB/GPU; gathered: 3 layer-weights resident</text>
</svg>
<figcaption>Two ping-pong slots: while layer i computes from one, the copy engine fills the other from all eight peers' shards, rotated so no peer link is hit twice at once.</figcaption>
</figure>

The copy uses the **copy engine** (`cudaMemcpy2DAsync` on a side stream), not SMs, so it costs no compute. After layer $i$'s attention, `prefetch(i+1)` pulls each peer's shard into its column block of the other slot, starting from a different peer on each rank to spread the load over NVLink; the main stream waits on it only at the end of layer $i$, so "the copy runs under layer i's FFN":

```python
# srt/layers/muse_spark/muse_spark_sp_o_proj_gather.py: one layer's weight, gathered by the copy engine
    def _copy(self, index: int, dst: torch.Tensor, stream: torch.cuda.Stream) -> None:
        dpitch = self.row_bytes * self.world
        for step in range(self.world):
            p = (
                self.rank + step
            ) % self.world  # spread the reads over the peers' links
            rc = self._memcpy2d(
                dst.data_ptr() + p * self.row_bytes,
                dpitch,
                self.peer_ptrs[p] + index * self.layer_bytes,
                self.row_bytes,
                self.row_bytes,
                self.n,
                _MEMCPY_DEFAULT,
                stream.cuda_stream,
            )
```

Same bytes, same layout, so the GEMM code is unchanged. Three layer-weights stay resident instead of 62.

**Intuition:** do not keep every chapter photocopied; photocopy the next chapter while the current one is being read.

## Part 3. Attention: feeding Hopper an 8-row query

With DFlash2 speculation, the target model's decode step is really a **verify** step: each running request presents an 8-token draft block to be scored against its KV cache. Muse Spark mixes sliding-window layers (2,048 keys) and global layers, uses 16 query heads and 2 KV heads of dimension 64 per rank, and stores KV in FP8 E4M3. An 8-row query block is tiny for a GPU with 132 SMs.

### 3.1 Fused verify attention with one cluster per request

**Rule of thumb: when a single request's query is too small to fill the machine, split its keys, not its queries.**

Stock does QK-norm, RoPE, FP8 quantize, KV write, FlashAttention-3, output norm and output gate as separate kernels. `attn_srv.py` (upstream as `verify_attention.cuh`) does all of it in one NVRTC kernel per layer type.

![A 2,048-key sliding window split into eight slices, one per CTA of a cluster, with partial softmax states merged through distributed shared memory](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-8.webp)

The window strip is the point: one request's keys are cut into slices so that every CTA of a cluster works on the same 8 queries. For sliding layers, each request gets a **thread-block cluster of C CTAs**, and the window's keys are split across them. Each CTA issues `cp.async` loads for its entire KV share *before* `griddepcontrol.wait`, so its loads overlap the previous kernel's tail. Meanwhile the other threads load Q, apply RoPE, compute the 8 new K/V rows (RMSNorm, RoPE, E4M3), write them to the paged cache and drop them straight into the shared-memory tile. Each CTA produces partial softmax state $(m, \ell, o)$, which the CTAs exchange by DSMEM bulk pushes and combine. The epilogue applies the per-head output RMSNorm and the sigmoid output gate.

The cluster shape is picked per batch so that the whole window fits on chip:

```python
# srt/layers/muse_spark/fused/attn_srv.py: (batch bound, CTAs per cluster, 64-key tiles per CTA)
_VS_CFG = ((15, 8, 5), (17, 6, 6), (22, 5, 7), (30, 4, 9), (32, 3, 11))
...
@functools.cache
def _vs_cfg(dev, B):
    for _, C, T in (r for r in _VS_CFG if B <= r[0]):
        sel = f"vs_c{C}", C, _vs_smem(C, T)
        if _mod(dev).max_clusters(sel[0], sel[2], C) >= B:
            return sel
    return sel
```

Multiply it out: $8 \times 5 \times 64 = 2560$, $6 \times 6 \times 64 = 2304$, down to $3 \times 11 \times 64 = 2112$. Every row is at least 2,056 (the window plus 8 new keys), so as batch grows the build trades cluster width for depth while keeping the whole window resident (my arithmetic from the table). Each choice is validated against `cuOccupancyMaxActiveClusters`. Global layers instead use a persistent grid of one CTA per SM that splits all requests' KV into partial slots, followed by a combine kernel.

The same kernel handles **tree verification** (Part 4.5): each request's 8 rows carry an 8-bit ancestor mask and a depth byte. The default masks `0x01, 0x03, 0x07, ...` are the causal chain, and RoPE uses position `seq + depth` rather than the row index.

One eligibility detail shows how literal these kernels are: they require `window + 1 == 2048` because "SGLang window excludes the query; the kernel's includes it".

### 3.2 Fused prefill attention with a deterministic stream-K

`pfa.py` (upstream as `extend_attention.cuh`) is "sm90 extend attention (FA3 FP8 stream-K)". It runs four launches chained with PDL:

```python
# srt/layers/muse_spark/fused/pfa.py: the four launches
    m.launch("pa_post", (tz + 7) // 8 + 1, 256, args)       # plan + QK norm, RoPE, E4M3, KV write
    ...
    m.launch("pa_pack", min(2 * nkt, 8 * G), 256, args)     # pack paged KV contiguously
    m.launch("pa_fws" if window else "pa_fwd", G, 128 * (_CW + 1), args, 2)   # persistent, cluster 2
    m.launch("pa_cmb", (G - 2) * _CW, 128, args)            # merge cut units in a fixed tree
```

Stream-K splits work evenly across SMs by cutting some units mid-way. The catch is that the merge order of the cut pieces normally depends on timing, which breaks determinism. `pa_cmb` merges them in a **fixed merge tree**, so results are reproducible run to run. With the SP push option, output rows go straight to the o_proj owners on other ranks. The contest entry has the same four-stage design, with one `pa_fwd` kernel for both layer types.

### 3.3 Attention metadata in one kernel per step

*Added after the contest: this kernel is not in the winning entry.*

A small one, but it runs every step. Stock builds the per-step metadata (sequence lengths, the prefix sum `cu_seqlens_k`, full and sliding-window page tables) partly with a serial one-thread prefix sum, and launches a column tile per page even when the tile is dead. The build uses a vector `tl.cumsum`, lets each row's blocks stride over their columns so "dead tiles cost no launch", writes only the last few sliding-window pages when the full table is not needed, and shares one build between the draft model and the target:

```python
# kernels/ops/attention/metadata.py
    # 256 columns, 4 warps, 32 blocks per SM: measured best on H200 (cold L2, b 4-32).
    block_cols = 256
    ...
        grid = (
            batch_size,
            max(1, min(triton.cdiv(span, block_cols),
                       triton.cdiv(32 * _num_sms(seq_lens.device.index), max(batch_size, 1)))),
        )
```

## Part 4. Speculative decoding: more tokens per step, same distribution

This is the most mathematically interesting part of the published build, and most of it came after the contest. Sections 4.1 to 4.4 are absent from the winning entry. The token tree (4.5) and mixed verify (4.6) are in it, but there they ran only when every request in the batch was greedy.

AgentX samples every request (temperature 1.0, `top_k` 64), and the build's speculative decoder commits up to 8 tokens per step: up to 7 accepted drafts plus one bonus token. Everything in this part rests on one invariant from [speculative sampling](/blog/machine-learning/inference-engineering/experiment-speculative-decoding-acceptance-rates-in-the-wild):

> Rejection sampling returns the target distribution $p$ for **any** proposal $q$, as long as the verifier uses the $q$ that was actually sampled from, fixed before the coins are flipped.

Keep that sentence in mind. Sparse verify changes only *where* $p$ is computed. Copy drafts set $q$ to a point mass. Calibration changes $q$'s temperature. Block verification changes how the coins are read. None of them can bias the output; they can only change how many tokens a step commits.

### 4.1 Sampled verify without the vocabulary gather

**Rule of thumb: if only 64 tokens can win, ship 64 candidates, not the vocabulary.**

Under TP8 the LM head is split by vocabulary, so each rank holds about one eighth of every logits row. Stock sampled verification all-gathers the full row for each of the 8 verify positions of each request, every step, then applies softmax, top-k renormalization and rejection sampling, which "only ever reads those entries" in the top k.

![Funnel from eight vocabulary shards to 80 candidates each, merged to 128 and cut at the 64th to form the sampling distribution](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-9.webp)

The funnel's width is the cost: the whole vocabulary at the top, 5 KB per row by the middle. With `top_k = 64`, $p$ is zero outside the 64 largest logits, and every member of the global top 64 is necessarily in its own shard's top 64. So each rank takes its local top 80 (64 plus room for ties at the pivot), applies the softcap only to those 80 (softcap is monotonic, so it does not change which tokens are on top), packs (value, id) pairs into int32, and all-gathers just those:

```python
# kernels/ops/speculative/sparse_verify.py: shard_topk
    k = min(K_LOCAL, valid_width)
    vals, idx = torch.topk(
        shard_logits[:, :valid_width].float(), k, dim=-1, sorted=False
    )
    vals = vals.float()
    if softcap:
        vals = torch.tanh(vals / softcap) * softcap
    packed = torch.empty(
        (rows, K_LOCAL, 2), dtype=torch.int32, device=shard_logits.device
    )
    packed[:, :k, 0] = vals.view(torch.int32)
    packed[:, :k, 1] = (idx + col_offset).to(torch.int32)
    ...
    if world > 1:
        out = torch.empty(
            (world * rows, K_LOCAL, 2), dtype=torch.int32, device=packed.device
        )
        group.all_gather_into_tensor(out, packed)
```

That is 8 ranks × 80 pairs × 8 bytes, about 5 KB per row. Each row then keeps its global top 128, finds the pivot at rank 64, keeps everything at or above it (ties included, "as `top_k_renorm_prob` keeps them"), and applies softmax at temperature $T$. Same distribution as the dense path; only floating-point summation order differs. The draft distribution is sparse too: either the drafter's K candidates with their probabilities, or a one-hot for copy drafts.

**Second-order gotcha:** the shortcut is only exact under narrow conditions, and the code checks all of them per batch: `top_k` between 1 and 64 on every row, no top-p, no min-p, no logit adjustments, and a deferred vocabulary gather. Anything else takes the dense path.

### 4.2 Block verification: grade the draft as a block

Token-wise verification walks the drafts left to right, accepts $x_s$ with probability $\min(1, p(x_s)/q(x_s))$, and stops at the first rejection. One unlucky token kills everything after it. **Block verification** (Sun et al., arXiv 2403.10444, enabled by `--speculative-use-block-verification`) carries a running likelihood ratio instead, so a token the draft under-weighted can be offset by tokens it over-weighted later:

1. Prefix weights: $p_0 = 1$ and $p_s = \min(p_{s-1} \cdot P_s(x_s)/Q_s(x_s), 1)$.
2. Scan from the longest prefix down. Accept all $G$ drafts with probability $p_G$. Otherwise accept prefix $s$ with probability $h_s/(h_s + 1 - p_s)$, where $h_s = \sum_x \max(p_s P_{s+1}(x) - Q_{s+1}(x), 0)$ is the residual mass at the next position.
3. Draw the bonus token from $\max(p_t P_{t+1} - Q_{t+1}, 0)$, normalized, at the chosen prefix $t$.

The kernel's inner loop is a direct transcription:

```python
# kernels/ops/speculative/sparse_verify.py: _sparse_chain_accept_kernel, block branch (Triton)
            pref = tl.where(
                (q > 0.0) & (q <= 1.0),
                tl.minimum(pref * p / tl.maximum(q, 1e-30), 1.0),
                0.0,
            )
            prefs += (pref,)
        chosen = tl.full((), 0, tl.int32)
        for s in tl.static_range(G, 0, -1):
            pp = prefs[s - 1]
            coin = tl.load(u_ptr + b * G + s - 1)
            if s == G:
                acc_prob = pp
            else:
                ...
                h = tl.sum(tl.maximum(pp * tps - q_at, 0.0), axis=0)
                acc_prob = tl.where((pp > 0.0) & (pp < 1.0), h / (h + 1.0 - pp), pp)
            take = (chosen == 0) & (coin < acc_prob)
```

I did not want to take exactness on faith, so here is a self-contained simulation on a toy model with context-dependent target and draft distributions. It generates length-3 sequences through repeated block-verify steps and compares them to the exact target probabilities:

```python
# Minimal re-implementation: block verification is exact, and accepts more than token-wise.
import itertools
from collections import Counter
import numpy as np

V, G, L = 3, 3, 3

def dist(ctx, salt):
    r = np.random.default_rng(abs(hash((ctx, salt))) % 2**32)
    d = r.random(V) ** 2 + 0.05
    return d / d.sum()

P = lambda ctx: dist(ctx, "p")          # target, conditioned on the prefix
Q = lambda ctx: dist(ctx, "q")          # draft, conditioned on the prefix
sample = lambda d, rng: int(rng.choice(V, p=d))

def block_verify_step(ctx, rng):
    xs, qs, c = [], [], ctx
    for _ in range(G):                                       # draft G tokens
        q = Q(c); x = sample(q, rng); xs.append(x); qs.append(q); c += (x,)
    Ps = [P(ctx + tuple(xs[:s])) for s in range(G + 1)]
    pref = [1.0]
    for s in range(G):
        pref.append(min(pref[-1] * Ps[s][xs[s]] / qs[s][xs[s]], 1.0))
    chosen = 0
    for s in range(G, 0, -1):                                # longest prefix first
        if s == G:
            acc = pref[G]
        else:
            h = np.maximum(pref[s] * Ps[s] - qs[s], 0).sum()
            acc = h / (h + 1 - pref[s]) if 0 < pref[s] < 1 else pref[s]
        if rng.random() < acc:
            chosen = s
            break
    if chosen == G:
        bonus = sample(Ps[G], rng)
    else:
        r = np.maximum(pref[chosen] * Ps[chosen] - qs[chosen], 0)
        bonus = sample(r / r.sum(), rng)
    return tuple(xs[:chosen]) + (bonus,)

def generate(rng):
    out = ()
    while len(out) < L:
        out += block_verify_step(out, rng)
    return out[:L]

rng, N = np.random.default_rng(0), 300_000
emp = Counter(generate(rng) for _ in range(N))
tv = 0.0
for seq in itertools.product(range(V), repeat=L):
    pr, c = 1.0, ()
    for t in seq:
        pr *= P(c)[t]; c += (t,)
    tv += abs(emp[seq] / N - pr)
print("total variation:", round(tv / 2, 4))   # 0.0023 with PYTHONHASHSEED=0: sampling noise
```

With `PYTHONHASHSEED=0`, the total variation distance is 0.0023 over 27 outcomes and 300,000 samples, which is sampling noise. On the same toy, a token-wise verifier emits 2.70 tokens per step and block verification 2.87. That is a toy, not a measurement of the build; the only acceptance number in the repository is the server-side 3.48 at 48 users.

### 4.3 Copy drafts verified against a point mass

**Rule of thumb: agentic traffic repeats itself, so let history draft.**

Agentic coding traces quote tool output, re-emit code and repeat context verbatim. A learned drafter can miss a long exact repeat that the request's own history already contains. Copy drafts (following the design of pjmullin3's follow-up build, building on notnitsuj's "sampled prompt lookup") check whether the last 16 tokens of a sampled row occur earlier in its sequence; if so, the 7 tokens that followed the earlier occurrence become the draft.

![Worked example: a copied token accepted with its target probability, otherwise resampled from the target with that token removed, reproduces the target exactly](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-10.webp)

The bottom row of the figure is the proof in numbers: the target and output bars are identical. Why is it exact? The copy proposes token $x$ with a point-mass proposal $q = \delta_x$. Speculative sampling accepts with probability $\min(1, p(x)/q(x)) = p(x)$. On rejection it samples from $\max(p - q, 0)$ normalized, which is $p$ with $x$ removed and renormalized by ${1 - p(x)}$. So $P(\text{out} = x) = p(x)$ and $P(\text{out} = y) = (1 - p(x)) \cdot p(y) / (1 - p(x)) = p(y)$. The copy only changes how many tokens commit, never which ones. A quick simulation confirms it:

```python
# Minimal re-implementation: verifying a copied token against a point mass leaves p unchanged.
import random
from collections import Counter

def verify_point_mass(p: dict, x, rng: random.Random):
    if rng.random() < p[x]:                     # min(1, p(x) / 1)
        return x
    resid = {t: (0.0 if t == x else v) for t, v in p.items()}   # max(p - delta_x, 0)
    r = rng.random() * sum(resid.values())
    for t, v in resid.items():
        r -= v
        if r < 0:
            return t
    return t

p = {"x": 0.6, "y": 0.3, "z": 0.1}
rng = random.Random(1)
n = 200_000
counts = Counter(verify_point_mass(p, "x", rng) for _ in range(n))
print({k: round(v / n, 3) for k, v in sorted(counts.items())})   # {'x': 0.6, 'y': 0.299, 'z': 0.101}
```

The production side has three parts. A **token table** stores one token id per KV slot, written wherever KV is filled (prefill tokens, committed verify tokens, prefixes reloaded from host cache), and read through the request-to-token map so a radix-cache hit needs no copy; a stale entry "can only cost a hit, never exactness". A **match kernel** finds candidate end positions where the 16 previous tokens equal the suffix, with 32 programs per row each striding 1,024 candidates, and keeps the latest match with `atomic_max`. A **fill kernel** writes the 7 following tokens and overwrites the drafter's sparse proposal row with a point mass:

```python
# kernels/ops/speculative/copy_draft.py: _fill_kernel
        pos = e + k % (
            seq + 1 - e
        )  # a match overlapping the suffix repeats with its period
        ...
        if hit:
            tl.store(tok_ptr + b * tok_stride + 1 + k, t, mask=mk)
            if HAS_Q:
                # q row: (t, 1) in column 0; one filler id (never t) with q 0 in the others, so a dense scatter of the
                # row is exact too
                kk = tl.arange(0, K)
                off = (b * G + k[:, None]) * K + kk[None, :]
                ids = tl.where(
                    kk[None, :] == 0, t[:, None], tl.where(t != 0, 0, 1)[:, None]
                )
                qs = tl.where(kk[None, :] == 0, 1.0, 0.0)
```

Note the modulo: if the match overlaps the suffix itself (a repeating pattern like `abcabcabc`), the copy continues with the pattern's period. And why 16 tokens? The code says it came from "offline trace simulation: shorter matches add hits that are rarely accepted." The exactness claim was also tested empirically: a chi-square test on the sampled output passed with a Holm-adjusted minimum p-value of 0.93.

### 4.4 Per-depth temperature calibration

The drafter samples depth $d$ of the draft from $q_d = \text{softmax}(\text{scores}/T)$ with the request's temperature. Token-wise acceptance at a position is $\sum_v \min(p(v), q(v))$, which is largest when $q$'s sharpness matches $p$'s. The right sharpness can differ by depth: the drafter might be well calibrated at depth 1 and overconfident at depth 6.

![Acceptance as a function of the inverse-temperature multiplier, peaking near 1.4 rather than at the default of 1](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-11.webp)

On this illustrative position, the default $\alpha = 1$ sits well below the peak; the shaded band is the range the build allows $\alpha$ to move in. The build learns one multiplier $\alpha_d$ per depth, $q_d = \text{softmax}(\alpha_d \cdot \text{scores}/T)$, starting at 1 ("the uncalibrated proposal, bit for bit"). After every sampled verify, each (request, depth) the chain reached contributes the exact gradient of acceptance with respect to $\log \alpha_d$, computed from the target's full renormalized $p$ rather than just the accept or reject bit:

$$
\frac{\partial A}{\partial \log \alpha} = \sum_{v:\, q(v) \lt p(v)} q(v)\,\big(\log q(v) - \mathbb{E}_q[\log q]\big)
$$

This holds because $\partial \log q_v / \partial \log \alpha = \log q_v - \mathbb{E}_q[\log q]$ for a softmax, and $\min(p, q)$ only moves where $q$ is the smaller. Here is the gradient checked against a finite difference on the figure's toy distribution:

```python
# Minimal re-implementation: the calibration gradient matches a finite difference.
import math
import numpy as np

scores = np.array([3.0, 2.2, 1.6, 1.1, 0.7, 0.3, 0.0, -0.4])     # drafter's 8 candidates
p = np.array([0.62, 0.17, 0.08, 0.05, 0.035, 0.025, 0.012, 0.008])  # target on the same tokens

def q_of(alpha):
    e = np.exp(alpha * scores)
    return e / e.sum()

def acceptance(alpha):
    return np.minimum(p, q_of(alpha)).sum()

def grad_log_alpha(alpha):
    q = q_of(alpha); lq = np.log(q); m = q < p
    return (q[m] * (lq[m] - (q * lq).sum())).sum()

h = 1e-5
fd = (acceptance(math.exp(h)) - acceptance(math.exp(-h))) / (2 * h)
print(round(grad_log_alpha(1.0), 5), round(fd, 5))     # 0.37867 0.37867
print([round(acceptance(a), 3) for a in (1.0, 1.4)])    # [0.857, 0.962]
```

The update is deliberately conservative: gradients accumulate until at least 16 samples, the average is clamped to ±1.5, and $\theta = \log \alpha$ takes a step $\theta \leftarrow \theta + 0.12\,g - 0.002\,\theta$, clamped to $[-0.65, 0.45]$ (so $\alpha$ stays in roughly $[0.52, 1.57]$). The reduction is deterministic with no atomics, so all 8 TP ranks compute the identical $\alpha$ without communicating:

```python
# kernels/ops/speculative/proposal_calib.py: _calib_reduce_kernel (Triton)
    if c_sum > 0.0:
        eg = tl.load(ema_grad_ptr + d) + g_sum
        ec = tl.load(ema_cnt_ptr + d) + c_sum
        if ec >= MIN_SAMPLES:
            avg = tl.minimum(tl.maximum(eg / ec, -1.5), 1.5)
            th = tl.load(theta_ptr + d)
            th_new = th + 0.12 * avg - 0.002 * th
            th_new = tl.where(th_new == th_new, th_new, 0.0)
            th_new = tl.minimum(tl.maximum(th_new, -0.65), 0.45)
            tl.store(theta_ptr + d, th_new)
            tl.store(scales_ptr + d, tl.exp(th_new))
```

The scales live in a static buffer that the draft CUDA graph captured by address, so updating them in place between replays costs nothing. Why can it not bias sampling? Because "a step's proposal is fixed before its draws, rejection sampling uses that same q, and speculative sampling emits the target distribution for any proposal." A bad $\alpha$ only lowers acceptance. Chi-square on calibrated output: p = 0.50. (This technique is credited to pjmullin3's follow-up build.)

**Intuition:** a thermostat per draft position. If the target is more confident than the draft at depth 3, sharpen depth 3. The referee always uses the true odds, so tuning the guesser cannot rig the game.

### 4.5 An 8-node token tree for greedy requests

For greedy requests, a single chain of 8 dies at its first wrong token. DFlash2 already produces a lattice of K candidates per depth with edge scores between consecutive depths, so alternatives are free to read off. The build spends the same 8 verify rows on the most probable *branches*.

![An eight-node token tree with ancestor bitmasks, the accepted path highlighted](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-12.webp)

Read the masks along the highlighted path: each node's mask is its parent's plus its own bit, which is all the attention kernel needs. The tree is built best-first by one warp per request. Each lane holds one frontier entry (cumulative log-probability, depth, candidate, parent); each iteration pops the frontier maximum with a warp argmax, makes it a node, and pushes its top 4 children:

```cuda
// srt/speculative/dflash_tree.py (CUDA source): best-first expansion, one warp per request
  for (int it = 1; it < N; ++it) {
    float v = f_lp; int i = lane;
    warp_argmax(v, i);
    if (v == NEG_INF) break;
    const int ps = shfl(f_slot, i), pc = shfl(f_c, i), pp = shfl(f_par, i);
    if (lane == i) f_lp = NEG_INF;
    const int node = n++;
    if (lane == node) { my_tok = cd[ps * K + pc]; my_par = pp; my_depth = ps + 1; }
    if (ps + 1 < S) {
      const float* row = sc + ((i64)(ps + 1) * K + pc) * K;
      float l2 = lane_log_softmax(lane < K ? row[lane] : NEG_INF, lane < K);
      for (int k = 0; k < KIDS; ++k) {
        float v2 = l2; int i2 = lane;
        warp_argmax(v2, i2);
        if (lane == i2) l2 = NEG_INF;
        const u32 free_lanes = ballot(f_lp == NEG_INF);
        if (free_lanes && lane == __ffs(free_lanes) - 1) { f_lp = v + v2; f_slot = ps + 1; f_c = i2; f_par = node; }
      }
    }
  }
```

Each node gets an 8-bit ancestor mask (its own bit OR its parent's). The fused verify attention from Part 3.1 uses that mask so each tree row attends to the past KV plus only its ancestors' new keys, with RoPE at `seq + depth`. Acceptance walks from the root: take the target's argmax at the current node, look for a child with that token, descend, stop at the first miss. The same launch moves the accepted path's K/V rows into contiguous positions.

The tree is gated to batches that are entirely greedy, with no grammar and no logprobs. Since AgentX samples every request, the tree should not fire there (my inference). It was part of the contest entry, though the rules I read don't say whether the contest's requests were greedy. It serves greedy traffic, where the build's teacher-forced check is byte-identical to the contest build.

### 4.6 Mixed verify: one forward for two jobs

**Rule of thumb: an 8-token verify is just an 8-token prefill on top of existing KV.**

With chunked prefill, a step often contains both a prefill chunk for new requests and running decode requests. Without this change, the running requests' draft blocks need their own target forward: another full pass through every layer and every expert read of an 816B model.

![One forward's token row: a prefill chunk followed by three 8-token draft blocks, with the attention kernel and logits rows marked per region](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-13.webp)

The second and third rows of the figure show the whole trick: each region goes to its own attention kernel, and logits are read only from the cells that need them. The build staples every running request's draft block onto the prefill chunk already going through the model. Each draft block becomes an extend row of length 8 whose prefix is the committed sequence:

```python
# srt/speculative/dflash_worker_v2.py: _forward_mixed_verify
        step = copy.copy(batch)
        step.input_ids = torch.cat(
            [
                batch.input_ids[:n_ext_tok],
                draft.tokens.reshape(-1).to(batch.input_ids.dtype),
            ]
        )
        ...
        step.seq_lens = torch.cat(
            [batch.seq_lens[:n_ext], (committed + block_size).to(batch.seq_lens.dtype)]
        )
        ...
        step.extend_lens = ext_lens + [block_size] * n_dec
        step.prefix_lens = list(batch.prefix_lens[:n_ext]) + committed_cpu.tolist()
        step.extend_num_tokens = n_ext_tok + block_size * n_dec
        ...
        forward_batch.mixed_verify_rows = n_dec
        if draft.tree:
            forward_batch.mixed_verify_tree = (self._tree.anc, self._tree.depth)
```

The attention glue sends the prefill rows to the prefill kernel and the 8-row tails to the verify kernel. Logits are taken at the last row of each prefill request and all 8 rows of each tail. In the contest entry this path needs an all-greedy batch; otherwise SGLang's stock mixed step runs. From one set of logits, prefill rows get their next token and tails go through the same acceptance code as a normal verify. The scheduler counts `running_bs × 8` tokens against the mixed-chunk budget so the combined step stays inside its graph shapes.

### 4.7 The draft fast path

*Mostly added after the contest: only the sliding-window placement of the draft's KV cache, described last, is in the winning entry.*

The drafter itself got the same treatment as the target, in smaller pieces. Candidate top-k under TP gathers only `W × K` packed rows ("O(tp*K) instead of O(vocab) gather bandwidth") and re-selects the global top K with one warp per row, reproducing `torch.topk`'s tie order bit for bit so greedy outputs stay byte-identical. The draft's grouped two-tap convolution is fused with the residual add and RMSNorm, and its projection's all-gather is fused with the first convolution. An `kExact` mode keeps the stock reduction order "bitwise, 0.2-0.5 us slower". And when every draft layer only reads inside the target's sliding window, the draft's KV is stored in the target's smaller sliding-window pool instead of the full pool.

## Part 5. Memory and runtime: buying KV cache and removing stalls

The contest build was tuned for the judged settings (128K context, 32 running requests) and spent memory on speed. At AgentX settings (1M-token context, up to 128 requests, long agentic prompts averaging about 142K tokens) that memory belongs to the KV cache.

### 5.1 The long-context memory mode

*Added after the contest: this is the direct answer to the entry's failed AgentX run.*

**Rule of thumb: at long context, a byte of KV cache beats a byte of speed trick.**

![Per-GPU memory spent on speed in each mode, and the resulting full KV pool size for stock, the follow-up build and this build](/imgs/blogs/inside-winning-muse-spark-h200-serving-build-14.webp)

Compare the right-hand bars: the same 141 GB GPU holds a third more KV tokens than the follow-up build once the speed bytes on the left are released. The contest layout "spends ~17 GiB per GPU on speed": 9.2 GiB of static replica slots and 7.75 GiB of resident full o_proj weights. Above a 262,144-token context, the build flips both automatically:

```python
# srt/layers/muse_spark/muse_spark_memory_mode.py
def ep_replicas(default: int, max_position_embeddings: int) -> int:
    from sglang.srt.environ import envs
    ctx = _context(max_position_embeddings)
    if envs.SGLANG_MUSE_EP_REPLICAS.is_set():
        n = envs.SGLANG_MUSE_EP_REPLICAS.get()
    else:
        n = 0 if ctx > _LONG_CONTEXT else default
```

Together with BF12's 1.41 GB, the full KV pool at 48 users holds **6.10M tokens against the follow-up's 4.61M** (stock: 1.92M). The receipts show where that goes: 290M device-cached tokens served against 148M, and a cache-hit gauge of 0.822 against 0.700 (stock 0.529). At boot, every switch logs the GiB and KV tokens it freed, and a KV capacity check refuses to start if the pool is below `min(context, 4096)` tokens, listing what took the memory and which flag would free the most.

### 5.2 Runtime headroom: the 19 GiB creep

*Added after the contest: it guards long agentic runs.*

The build's own comment records the incident: "A 48-user agentic run grew the cache by ~19 GiB over 50 minutes, leaving ~1 GiB free." PyTorch's caching allocator keeps freed blocks for reuse; with constantly varying shapes, reserved memory creeps up until an allocation fails mid-serving. The fix is a guard that checks free memory every 64 steps, calls `empty_cache()` below a 5 GiB floor, and adds hysteresis so it does not thrash:

```python
# srt/model_executor/runner_utils/runtime_headroom.py: CacheGuard
        free = self._mem_get_info(self._device)[0]
        if free >= self._floor:
            self._blocked_below = None
            return
        reserved = self._memory_reserved(self._device)
        if (
            self._blocked_below is not None
            and reserved < self._blocked_below + self._retry
        ):
            return
        self._empty_cache()
```

At long context it also allocates `[max_bs, context]` page tables only for the forward mode each CUDA graph actually captures. One 128 × 1,048,576 int32 table is 512 MiB (my arithmetic), so this matters.

### 5.3 CUDA graphs: exact up to 32, padded above

*Added after the contest: with at most 32 requests, the contest never needed a graph above 32. The finer prefill buckets at the end of this section were in the entry.*

`--disable-cuda-graph-padding` used to capture every batch size from 1 to the maximum. With a decode maximum of 128 at 1M context, each exact graph keeps its own page table. The build captures 1 to 32 exactly (where padding waste is proportionally largest) and pads above:

```python
# srt/arg_groups/cuda_graph_hook.py
    if cfg.disable_cuda_graph_padding:
        exact_max = min(max_bs, CUDA_GRAPH_EXACT_BS_MAX)   # 32
        capture_bs = list(range(1, exact_max + 1)) + [
            bs for bs in capture_bs if bs > exact_max
        ]
```

A related switch adds finer prefill graph buckets (`range(528, 1280, 16)` and `range(1280, 2048, 64)`) for "less padding for mid-size extends". For background on why graphs matter at decode, see [CUDA graphs for the decode loop](/blog/machine-learning/inference-engineering/cuda-graphs-and-torch-compile-for-the-decode-loop).

### 5.4 HiCache: one copy per contiguous run

The fused attention kernels require `page_size = 1`, so the hierarchical cache's staged device-to-host write-back was issuing **one copy per token**. The fix, already in the contest entry and since upstreamed (#52465), merges runs of pages whose host destinations are contiguous into a single copy:

```cpp
// kernels/jit/csrc/kvcacheio/staged_write_back.cuh
template <typename F>
inline void for_each_contiguous_page_run(const int64_t* dst, int64_t num_pages, int64_t page_size, F&& f) {
  for (int64_t begin = 0, page = 1; page <= num_pages; ++page)
    if (page == num_pages || dst[page * page_size] != dst[(page - 1) * page_size] + page_size)
      f(begin, page - begin), begin = page;
}
```

With destinations `[100, 101, 102, 103, 250, 251, 7, 8, 9]`, that is three copies (`(100, 4)`, `(250, 2)`, `(7, 3)`) instead of nine. The staging chunk also became at least 4,096 tokens.

### 5.5 The prefill delayer, minus its idle costs

This section and the next describe code that was already in the contest entry. SGLang's prefill delayer holds back small prefills briefly so they can batch. The build removes two hidden costs. Without attention data parallelism every TP rank already has rank 0's view, so the negotiation skips its all-gather entirely (`if local_only: return local_info[None]`). And the delayer is consulted only when the pass would not prefill anything anyway: "once this pass prefills, holding the rest back saves no forward". A third change is a correctness fix: chunked prefill now never cuts a continuing chunk shorter than the sliding window, because "a continuing chunk shorter than the sliding window corrupts later chunks' sliding-window layers".

### 5.6 Tokenizing agentic prompts through a segment cache

Agentic traces resend enormous, mostly identical prompts (up to 758K tokens at 48 users). Re-tokenizing them every turn is pure CPU waste on the TTFT path. The build splits the rendered chat text at special-token boundaries and encodes segments through a cache (grown from 1M to 8M tokens). Because a segment-wise encode is not guaranteed to equal a whole encode for every tokenizer, it **verifies itself**: the first two prompts per tokenizer are also encoded whole and compared, and on any mismatch the cache is disabled for good:

```python
# srt/entrypoints/openai/parallel_prompt_encode.py
    ids = encode_prompt_segments(tokenizer, segments, encode_kwargs)
    checks = _rendered_checks(tokenizer)
    if checks is not False and checks < _RENDERED_PROMPT_CHECKS:
        expected = tokenizer.encode(text, **encode_kwargs)
        if list(ids) != list(expected):
            ...
            _set_rendered_checks(tokenizer, False)
            return expected
```

Finally, a warmup pass sends multi-request prefill rounds (1 request, an eighth of the slots, all slots) with prompt lengths "stepped by 37 so extends do not align", plus logprob probes, so the first JIT compiles of those shapes happen before traffic arrives rather than inside someone's TTFT.

## How exactness was proven

A build this aggressive is only credible if it shows it did not change the model. The published repository's `ARCHITECTURE.md` records these checks, all on the published build:

| Path | Check | Result |
| --- | --- | --- |
| Greedy | Teacher-forced logit dump at concurrency 1 on fixed OKC-style sequences | Byte-identical to the contest build plus BF12 alone |
| BF12 | Error against an FP64 reference, 92 shapes | Worst element 0.80 ulp versus 1.01 for the BF16 path it replaces |
| Copy drafts | Chi-square on sampled output distribution | Holm-adjusted minimum p = 0.93 |
| Calibration | Chi-square on sampled output distribution | p = 0.50 |

The kernels themselves are written to make these checks pass by construction: the fused norms reproduce the stock thread map and reduction order, the candidate top-k reproduces `torch.topk`'s tie order, and stream-K merges in a fixed tree.

## Case studies from the build

### 1. The contest winner that could not run AgentX

The contest entry was tuned for the judged settings: 128K context, 32 requests, an exact CUDA graph for every batch size, resident expert replicas and o_proj copies, a small sliding-window pool. The organizers then ran the AgentX sweep with no context limit and up to 128 requests. This entry did not finish: with the context set to 655,360 tokens it ran out of memory at boot, and with a shorter one it had too little KV cache for the longest trace. The author's explanation is that the speed tricks left no room for the KV cache. The fix, in the published build, was not to remove the tricks but to make them **depend on the context length**: the long-context memory mode above 262,144 tokens, exact graphs only up to 32, page tables only for captured modes. Lesson: a trade-off tuned for one operating point should be a function of the operating point, logged at boot.

### 2. Nineteen gigabytes in fifty minutes

A 48-user agentic run grew PyTorch's cached memory by about 19 GiB over 50 minutes, leaving about 1 GiB free. Nothing leaked; the caching allocator was holding freed blocks of shapes that varying agentic prompts never reused. A fixed `mem_fraction_static` cannot anticipate that. The fix was the `CacheGuard` above: check every 64 steps, release cached blocks below a 5 GiB floor, back off by 1 GiB to avoid thrashing. Lesson: long benchmark runs find allocator behaviour that short ones never see; budget runtime headroom explicitly.

### 3. The chunk shorter than the window

Chunked prefill splits long prompts into chunks. With sliding-window layers, a continuing chunk shorter than the window corrupts the sliding-window state that later chunks read, a silent quality bug rather than a crash. The build added a floor: the truncation limit is at least the retained window rounded up to the page size. Lesson: chunking and windowed attention interact, and the failure is numerical, not an exception.

### 4. A tokenizer cache that checks itself

Encoding chat prompts segment by segment is a big TTFT win on 100K-token agentic prompts, and it is *usually* identical to encoding the whole text. "Usually" is not good enough for a serving system. Rather than trusting it, the build compares the first two prompts per tokenizer against a whole encode and permanently falls back on any mismatch, logging an error. Lesson: when an optimization is only probably equivalent, make it prove equivalence on live data before relying on it.

## What to steal, and when to skip it

### Reach for these techniques when

- **You are bandwidth-bound on quantized weights without native tensor-core support.** XDEC-style bit placement plus an offline GF(2) pre-encoding turns dequant into shifts and masks.
- **You serve BF16 layers that dominate a step.** BF12-style shared-exponent storage cuts 22% of the bytes with bit-exact outputs.
- **A collective sits between two memory-bound kernels.** Fuse the consumer into the collective's epilogue and make the data its own arrival flag.
- **Your requests are sampled with a small top-k under vocabulary-parallel heads.** Exchange shard top-k candidates instead of logits.
- **Your traffic is agentic or repetitive.** History-based copy drafts verified against a point mass add acceptance with zero distribution risk.
- **Your benchmark reads you along a latency curve.** Find the one point that moves the most rungs.

### Skip them when

- **You serve many models.** Most of these kernels hard-code one shape (hidden 4096, top-k 8, 32 experts per rank, 16/2/64 heads) and one GPU; the generality cost is real.
- **Your sampling uses top-p, min-p or logit processors.** The sparse verify path is exact only under its narrow conditions and falls back otherwise.
- **You are not memory-constrained.** The memory mode exists because 1M context and 128 requests leave no slack; at 32K context the replica slots are pure win.
- **You cannot prove exactness.** Every trick here ships with a bit-identity or chi-square argument. Without that harness, fusions like these are how a model "quietly gets dumber".

## Further reading

- The contest entry: [pull request #2](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2), with the author's long technical notes.
- The published build: [DongyunZou/muse-spark-h200-serving](https://github.com/DongyunZou/muse-spark-h200-serving), especially `ARCHITECTURE.md` for the per-component upstream status.
- Upstream: [sgl-project/sglang#52182](https://github.com/sgl-project/sglang/pull/52182) (Hopper path), [#52465](https://github.com/sgl-project/sglang/pull/52465) (HiCache), [flashinfer-ai/flashinfer#9837](https://github.com/flashinfer-ai/flashinfer/pull/9837) (W4A16 MoE op).
- Block verification: Sun et al., "Block Verification Accelerates Speculative Decoding", arXiv 2403.10444.
- On this blog: [the challenge post-mortem](/blog/machine-learning/gpu-kernel-engineering/open-kernel-challenge-post-mortem), [Muse Spark Open for kernel engineers](/blog/machine-learning/gpu-kernel-engineering/muse-spark-open-for-kernel-engineers), [one layer on one H200](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go), [inside the judge](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking), and [FP8 and FP4 inference on real hardware](/blog/machine-learning/inference-engineering/fp8-and-fp4-inference-what-the-hardware-actually-gives-you).
