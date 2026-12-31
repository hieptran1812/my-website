---
title: "TP8/EP8 Communication on One H200 Node: Three Stops per Layer"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "What eight H200s say to each other while serving Muse Spark Open: the two all-reduces and one all-gather in every layer, how SGLang picks an algorithm by payload size, why the slowest GPU costs more than the wire, and which fusions stock left switched off on Hopper."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "nvlink", "all-reduce", "tensor-parallelism", "expert-parallelism", "sglang", "h200", "mixture-of-experts", "llm-inference"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 14
---

Every kernel problem in the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) ran on one GPU and carried the same line of small print: "each all-reduce and all-gather is the identity on this GPU's partial result, as if the other seven GPUs contributed nothing." The prizes, though, were paid on the serving track, and there the other seven GPUs were real. A kernel's output became an eighth of an answer, and somebody had to add up the rest.

Think of eight cooks plating one dish. Each cooks a part, and three times per dish everybody has to bring their part to the same counter. The walk to the counter is short. What hurts is waiting for the slowest cook, and putting the pan down each time.

![One decoder layer drawn as eight parallel GPU lanes, cut by two all-reduces and one all-gather](/imgs/blogs/tp8-ep8-communication-on-one-h200-node-1.webp)

The picture above is the mental model: one layer, eight lanes, and three walls that all lanes must reach before anyone passes. The serving track closed on 2026-11-19, so we can check the ideas against the build that won.

Nothing here is a benchmark we ran. Sizes come from the challenge's shapes and from SGLang's source at [`a55ab7d5`](https://github.com/sgl-project/sglang/tree/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f), the originally announced base. Times are bytes over link speed, so they are floors.

## 1. What crosses the wire in one layer

The launch arguments set `--tp-size 8 --ep-size 8`. **Tensor parallelism** (TP8) cuts each attention matrix into eight pieces. **Expert parallelism** (EP8) deals the 256 experts out, 32 per GPU. Between them, they fix where a GPU holds only part of the truth.

- **Wall A, after `o`.** The [output projection](/blog/machine-learning/gpu-kernel-engineering/muse-spark-open-for-kernel-engineers) is split by input. Each GPU produces a full 8,192-wide row that is only a partial sum. An **all-reduce** adds the eight versions and gives everyone the total. Payload: 8,192 BF16 values, 16 KB per token.
- **Wall B, after the experts.** Each GPU has run only the experts it owns. Another all-reduce adds the contributions, at the experts' narrower width of 4,096: 8 KB per token.
- **Wall C, after the unpooler, only for 8 tokens or fewer.** Each GPU computes one eighth of the output columns. An **all-gather** puts the slices side by side. Nothing is added up. Each GPU contributes 1,024 values, 2 KB per token.

There is no "send tokens to their experts" step on this list, unlike in [DeepEP](/blog/machine-learning/frontier-models/deepseek-open-infra-deepep-deepgemm-flashmla). Under TP8, wall A leaves every GPU holding every row. An expert's input is already on the GPU that owns the expert, so dispatch is free. The combine step is wall B.

Each H200 has [900 GB/s of NVLink](https://www.nvidia.com/en-us/data-center/h200/), which counts both directions: [18 links at 25 GB/s each way](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), so 450 GB/s out and 450 GB/s in. That is about a tenth of the 4.8 TB/s to its own memory. For the basics, see [our interconnect post](/blog/machine-learning/high-performance-computing/interconnects-nvlink-nvswitch-infiniband-and-rdma) and [the all-reduce primer](/blog/machine-learning/high-performance-computing/collective-communication-and-nccl-all-reduce-from-scratch).

## 2. One trip or two

SGLang does not call NCCL for these. It ships its own all-reduce, compiled at runtime, that writes directly into peer GPUs' memory. It has several algorithms, and the choice between them is one simple trade.

**One shot.** Every GPU sends its whole payload $S$ to the seven others. Each GPU then holds all eight versions and adds them itself. One trip, but $7S$ bytes leave each GPU.

**Two shots.** Cut the payload into eight chunks and make each GPU the owner of one. Trip one: send each owner your version of its chunk. The owner adds up. Trip two: the owner sends the finished chunk to everyone. Each trip moves $\frac{7}{8}S$, so $1.75S$ in total: four times fewer bytes, for one more round of waiting.

![GPU 0 sends all eight cells to seven peers in one shot, or one cell per peer in each of two trips](/imgs/blogs/tp8-ep8-communication-on-one-h200-node-2.webp)

A third option uses the switch. The NVSwitch chips inside the node can [add numbers and multicast in flight](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/). With that, one load returns a value already summed over eight GPUs, and one store lands on all eight. By our count, the ideal traffic drops to about $S$ per direction.

SGLang's table for eight Hopper GPUs, commented "Tuned on H200", picks among them by payload when running inside a CUDA graph:

| Payload | Algorithm | Attention tokens | Expert tokens |
| --- | --- | --- | --- |
| up to 128 KB | one-shot push | 1 to 8 | 1 to 16 |
| above 128 KB, below 512 KB | two-shot pull | 9 to 31 | 17 to 63 |
| 512 KB up to the 16 MB buffer | two-shot multicast | 32 to 1,024 | 64 to 2,048 |
| above 16 MB | falls back to NCCL | over 1,024 | over 2,048 |

Here are the challenge's loads through that table (illustrative arithmetic, output pasted unedited):

```python
# Per-GPU wire budget for one Muse Spark Open layer under TP8/EP8.
# Derived from tensor shapes and link rate: an ideal lower bound, not a benchmark.
W, LINK = 8, 450e9              # ranks; NVLink 4 bytes/s per direction per GPU
KB, MB = 1024, 1024 * 1024

def pick(nbytes):               # SGLang's SM90 / 8-rank row, CUDA-graph context
    if nbytes <= 128 * KB: return "1shot push", 7.0      # S to each of 7 peers
    if 512 * KB <= nbytes <= 16 * MB: return "2shot multicast", 1.0
    if nbytes <= 16 * MB: return "2shot pull", 2 * 7 / 8  # 1/8 to 7 peers, twice
    return "NCCL fallback", 2 * 7 / 8

print("    T  tensor      bytes  algorithm        egress   wire us")
for t in (1, 8, 16, 32, 256, 753, 16384):
    for name, width in (("attn", 8192), ("moe", 4096)):
        s = t * width * 2       # BF16
        algo, factor = pick(s)
        print(f"{t:5d}  {name:5s} {s:11,d}  {algo:15s} {factor:5.2f} S {factor * s / LINK * 1e6:8.2f}")

full, hbm = 8192 * 4096 * 2, 4.8e12
print(f"unpooler read: full {full / hbm * 1e6:.2f} us, 1/8 slice {full / W / hbm * 1e6:.2f} us")
```

```console
    T  tensor      bytes  algorithm        egress   wire us
    1  attn       16,384  1shot push       7.00 S     0.25
    1  moe         8,192  1shot push       7.00 S     0.13
    8  attn      131,072  1shot push       7.00 S     2.04
    8  moe        65,536  1shot push       7.00 S     1.02
   16  attn      262,144  2shot pull       1.75 S     1.02
   16  moe       131,072  1shot push       7.00 S     2.04
   32  attn      524,288  2shot multicast  1.00 S     1.17
   32  moe       262,144  2shot pull       1.75 S     1.02
  256  attn    4,194,304  2shot multicast  1.00 S     9.32
  256  moe     2,097,152  2shot multicast  1.00 S     4.66
  753  attn   12,337,152  2shot multicast  1.00 S    27.42
  753  moe     6,168,576  2shot multicast  1.00 S    13.71
16384  attn  268,435,456  NCCL fallback    1.75 S  1043.92
16384  moe   134,217,728  NCCL fallback    1.75 S   521.96
unpooler read: full 13.98 us, 1/8 slice 1.75 us
```

![Ideal wire time of the attention all-reduce against token count, with the line changing algorithm at 128 KB and 512 KB](/imgs/blogs/tp8-ep8-communication-on-one-h200-node-3.webp)

**Sixteen tokens use half the wire time of eight.** At 8 tokens, the default draft-check load at one request, the attention payload is exactly 131,072 bytes: the last size on the one-shot side of the fence. Two trips cost latency, so this may still be right, but it is the first threshold we would re-sweep.

**At decode, the wire is small.** Add the two all-reduces at 32 tokens and you get 2.2 µs, next to a [compute floor](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) of 84.5 µs for the same layer: 2.6%. For a single token it is about 1%.

**At prefill, it is not.** A 16,384-token chunk needs at least 1,566 µs of wire per layer, against a compute floor of 5,663 µs on a sliding layer. That is 28%, and it is where section 5 goes.

## 3. The wait is bigger than the wire

If the wire at decode is 1 to 5% of the layer, why does an all-reduce look so expensive in a profile? Because the profiler charges it for the time spent waiting for the last GPU to arrive.

Attention work is the same on all eight GPUs. Expert work is not. Routing is skewed, and at small batches luck alone is enough to make it uneven: 8 tokens times 8 routes is 64 routes spread over 256 experts, and each distinct expert a GPU has to run means reading 28.3 MB of weights, 5.9 µs at full memory speed.

This toy simulation makes the point. The popularity skew is an assumption of ours, not a measurement of the model, and it counts only weight reads:

```python
import random
random.seed(0)
EXPERT_US = 28.3e6 / 4.8e12 * 1e6      # one NVFP4 expert read from HBM
weights = [1 / (i + 1) ** 0.8 for i in range(256)]   # assumed popularity skew
random.shuffle(weights)

def top8():
    seen = set()
    while len(seen) < 8:
        seen.add(random.choices(range(256), weights)[0])
    return seen

for tokens in (1, 8, 32, 256):
    mean = worst = 0.0
    for _ in range(300):
        used = set().union(*(top8() for _ in range(tokens)))
        load = [sum(e // 32 == r for e in used) * EXPERT_US for r in range(8)]
        mean += sum(load) / 8 / 300
        worst += max(load) / 300
    print(f"T={tokens:3d}  mean rank {mean:6.1f} us  slowest {worst:6.1f} us  "
          f"average wait {worst - mean:5.1f} us")
```

```console
T=  1  mean rank    5.9 us  slowest   15.1 us  average wait   9.2 us
T=  8  mean rank   35.3 us  slowest   54.8 us  average wait  19.5 us
T= 32  mean rank   91.6 us  slowest  115.1 us  average wait  23.5 us
T=256  mean rank  183.9 us  slowest  188.6 us  average wait   4.8 us
```

At 8 tokens, the average GPU idles for about 19.5 µs before wall B. The wire at that wall is 1.0 µs. The wait is some twenty times larger.

![Eight GPU lanes with unequal expert work, each followed by a waiting gap that ends at the busiest GPU, then a one-microsecond wire sliver](/imgs/blogs/tp8-ep8-communication-on-one-h200-node-4.webp)

The gap closes at 256 tokens only because almost every expert gets used and everyone reads nearly everything. (The math, which this model leaves out, starts to matter there too.)

So before tuning a collective, record when each GPU *enters* the all-reduce, not only how long the call lasts. If arrival times are spread out, no all-reduce kernel will help: the fix lives in the [routed experts](/blog/machine-learning/gpu-kernel-engineering/grouped-gemm-under-skewed-routing) or in [the balance between GPUs](/blog/machine-learning/inference-engineering/moe-inference-routing-expert-parallel-and-the-load-imbalance-problem). The winning build did exactly that. It [kept spare copies](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) of some other GPUs' experts, and every GPU computed the same rebalancing plan on its own, so agreeing on it cost no message at all.

## 4. Paying the fixed costs once

Subtract the waiting and the bytes, and what remains is per-stop overhead: launching a kernel, crossing a barrier, writing a result to memory so the next kernel can read it back. This does not shrink with the payload. It is also paid often. With three stops in each of 62 layers, a step at 8 tokens makes 186 stops. Shave one microsecond from each and the step loses 186 µs, against a compute floor of 3,928 µs for that load (${46 \times 62.3 + 16 \times 66.4}$). That is 4.7% for one microsecond.

### Let the data be the doorbell

The obvious way to signal "my data has arrived" is a flag: write the data, then write the flag, then make sure nobody sees them in the wrong order. SGLang's push kernels skip the flag. The receive buffer starts out filled with positive zeros. A sender rewrites every real `+0.0` as `-0.0`, which is the same number with a different bit pattern. The receiver reads the slot itself until no positive zero is left. The data is its own doorbell, and the barrier disappears from the push path.

Two details follow. The receiver must reset the buffer to positive zeros after use, and the buffer needs two halves used in turn, so that the next all-reduce never lands on top of the current one. Get either wrong and the kernel hangs.

### Split a read, then gather

A collective can also *save* time. The unpooler is a replicated 8,192 × 4,096 matrix. At small batches, computing with it is a pure memory read: 67.1 MB, 14.0 µs per GPU, and all eight GPUs read the same bytes to get the same answer. Split the output columns eight ways and each reads 1.75 µs' worth. The price is wall C.

![A weight matrix read in full by every GPU, next to the same matrix cut into eight bands whose outputs are gathered](/imgs/blogs/tp8-ep8-communication-on-one-h200-node-5.webp)

The trade buys back 12.2 µs per layer, or 758 µs over 62 layers, for one multicast store and a poll. Stock did this for the unpooler on H200, up to 8 tokens.

The pooler has the same size, the same shape turned sideways, and the same 14.0 µs. Stock did *not* split it on H200. The check in the model file asks for device capability `(10, 3)`, a Blackwell part. The unpooler's limit rises from 8 to 512 tokens behind the same check. Yet the wire says the idea holds well beyond 8 tokens on Hopper too. At 32 tokens, each GPU would receive 7/8 of a 512 KB unpooler output, about 1.0 µs, to avoid the same 12.2 µs read.

### Fuse the stop with its neighbor

After wall A, the next operation is a [norm and a residual add](/blog/machine-learning/gpu-kernel-engineering/glue-kernels-norms-residuals-and-why-they-add-up). Run separately, the sum is written to memory, a kernel ends, another starts and reads the sum back. Whoever finishes a row could normalize it on the spot.

SGLang knew. That commit already contained fused collectives for this model. They were just not for this GPU:

![Three communication fusions as rows of toggle switches, all off on H200 and on for Blackwell parts](/imgs/blogs/tp8-ep8-communication-on-one-h200-node-6.webp)

- **Pooler split with all-gather:** requires `(10, 3)`.
- **Expert finalize with all-reduce:** requires major version 10. Otherwise it logs "requires Blackwell TP4/EP4 or TP8/EP8" and runs the two kernels separately.
- **All-gather with norm and residual:** requires major version 10 or higher, through a function named `_supports_clusters`.

That last one deserves a second look. [Thread-block clusters](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) are a Hopper feature. The gate says the fused path had not been enabled for Hopper, not that the hardware lacks it. The design was public, in the same repository, so the work was porting and tuning rather than inventing.

### Same bits everywhere

One constraint sits on top of all of this. Rows leaving a wall feed a [router that is replicated](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap) on every GPU, and all eight must pick the same experts. If two GPUs hold sums that differ in the last bit, one may run an expert the other thinks is someone else's job. Floating-point addition depends on order, so a one-shot kernel has to add the eight versions in the same rank order everywhere. A two-shot kernel is safer by design, because only one GPU computes each chunk.

## 5. Hiding communication under compute

There are three ways to do something else meanwhile, and they suit different loads.

**Overlap inside the launch queue.** [Programmatic dependent launch](/blog/machine-learning/gpu-kernel-engineering/launch-overhead-pdl-and-cuda-graphs) lets the next kernel start its setup before the current one ends. In the pinned all-reduce kernels, the "you may start" signal came after the main loop. The winner moved it to the first line. A collective is mostly idle, so the next kernel's launch cost can hide under the whole of it.

**Overlap on a second stream.** The router and the pooler both read the same finished row and do not need each other. Stock already ran the router on a side stream while the pooler ran on the main one.

**Two-batch overlap.** Split the batch in half, and run half B's compute while half A communicates. This is SGLang's best-known communication trick, and for this challenge it was a trap. Three reasons:

1. *It was not wired up.* The strategy file at that same commit covers DeepSeek V2 and V4, Qwen3 MoE and MiMo V2 layers. Anything else raises `NotImplementedError`.
2. *The authors measured it hurting at this scale.* In [the LMSYS write-up of the DeepSeek deployment](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/) (May 2025), decode gained 25.5% at 256 tokens per device, but the payoff needed a batch somewhere above 64 to 128 tokens, and at 32 tokens it was a 27% loss.
3. *Small batches here are memory reads.* Each half reads all the weights again.

![At eight tokens, one batch plus its communication ends before two overlapped half batches finish their reads](/imgs/blogs/tp8-ep8-communication-on-one-h200-node-7.webp)

Work the third one out for one request with an 8-token draft check. The whole layer's compute floor is 62.3 µs, and the two all-reduces add 3.1 µs of wire: 65.4 µs. Two halves of 4 tokens cannot beat 40.0 µs each, the floor for a single token, so 80.0 µs. Even with every communicated byte hidden for free, you are 14.6 µs behind.

### Prefill needs a different split

At 16,384 tokens, wall A alone is 256 MB, far beyond SGLang's 16 MB buffer, and the call goes to NCCL. The better question is why all eight GPUs hold all the tokens in the first place.

**Sequence parallelism** gives each GPU one eighth of the tokens between the walls. At wall A, stop the all-reduce after trip one and each GPU keeps the finished rows for its own tokens. SGLang had this in the tree for Muse Spark, off by default, and it demanded an expert runner other than the `marlin` one in the launch arguments.

Now tokens and experts really do live on different GPUs, so dispatch and combine appear. Count the bytes per GPU for $T$ tokens. Each GPU holds $T/8$ tokens, each needs 8 experts, and 7 in 8 of those are remote:

$$
\frac{T}{8} \times 8 \times \frac{7}{8} \times 8{,}192 = 7{,}168\,T \text{ bytes}
$$

That is one way. Dispatch plus combine is ${14{,}336\,T}$. The two-shot all-reduce it replaces sends ${1.75 \times 8{,}192\,T = 14{,}336\,T}$. The numbers are identical. Sequence parallelism does not save a byte at wall B. What it saves is repeated work: norms, pooler, router and unpooler each run on an eighth of the tokens instead of all of them.

## Case studies

**1. The all-reduce that did the norm.** The winner's fused kernel ran the all-reduce's own algorithm for each size, then fed each finished row directly into the norm. While waiting for peers, it fetched the residual into cache. The output was bit-identical to the separate kernels. It is [walked through with code](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) in the teardown.

**2. The kernel that measured itself out of a job.** The same build has a variant that spreads each row over several thread blocks at the FFN boundary. Its notes record a gain of 0.6 to 1.4 µs per call with 4 to 8 blocks per row, and a loss of 0.4 to 0.9 µs with one. The code therefore uses it only when a row gets at least 4 blocks. A fusion is a bet on a size.

**3. Weights that arrive while you work.** Sequence-parallel prefill needs the full `o` matrix on every GPU: about 7.75 GiB if kept resident for every layer. In its long-context mode, the winner kept one layer's copy plus two slots, and had the copy engine gather the next layer's weights from the seven peers during the current layer's experts. The copy uses no compute units, and there is a long kernel to hide under.

## When to work on communication, and when to leave it

Work on it when:

- **The batch is small and stops are many.** Fixed cost per stop is the target, and fusion is the tool.
- **Every GPU reads the same matrix.** A split plus a gather turns seven redundant reads into a few kilobytes of traffic.
- **You prefill long chunks.** That is the one place where bytes dominate.

Leave it alone when:

- **Arrival times are spread out.** You have a load-balance problem wearing a communication costume.
- **You only want to move fewer bytes at decode.** The wire is 1 to 5% of the layer's floor on small batches. Faster [expert kernels](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy) or [better drafting](/blog/machine-learning/gpu-kernel-engineering/prompt-lookup-and-ngram-drafting-for-agentic-coding) have far more room.

## On the board

> **Moves:** the serving track only. On all five kernel problems, communication was the identity. It shifts [throughput at fixed interactivity](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score) mostly at concurrency 1, where 186 stops per step weigh the most, and time to first token through prefill.
>
> **Lever:** split the pooler and gather it (12.2 µs of reads per layer), fuse wall A with its norm, signal the next launch at the start of the collective, and balance the experts before touching wall B. The plug-in points are in [the SGLang walkthrough](/blog/machine-learning/gpu-kernel-engineering/sglang-at-the-pinned-commit-from-scheduler-to-kernel).
>
> **Rule fence:** patches had to be lossless, so a quantized all-reduce was out. Extra memory was capped at 2 GB per GPU. Patches could not rebuild the `sgl-kernel` binaries, so a new collective had to compile at runtime from source files under `python/sglang/`.
