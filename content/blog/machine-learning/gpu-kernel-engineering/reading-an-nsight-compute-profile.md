---
title: "Reading an Nsight Compute Profile: A Checklist for Decode Kernels"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A fixed reading order for ncu reports on memory-bound decode kernels: memory throughput against the floor, occupancy, stall reasons, bank conflicts and tail effects, with the metric names and the arithmetic."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "nsight-compute", "profiling", "h200", "cuda", "decode", "memory-bandwidth", "occupancy"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 12
---

A full Nsight Compute report on one kernel runs to hundreds of metrics, and most of them are not your problem. The Open Kernel Challenge, which closed its two tracks on 4 and 19 November 2026, made that expensive: a kernel entrant had 10 scored runs and 20 check runs per problem per day, so a week spent optimizing the wrong section of a report was a week of budget gone. What works is a fixed reading order, where each step either names the limiter or rules one out.

![Five checks read in order: trust the capture, compare memory throughput with the floor, check occupancy, read stall reasons and bank conflicts, then look for the tail](/imgs/blogs/reading-an-nsight-compute-profile-1.webp)

The diagram above is the mental model: five questions, asked in order, each with one picture you can hold in your head. This post walks them for decode kernels, mostly the attention decode problem, where the work is reading a large FP8 KV cache and doing little math per byte.

One disclosure first. **No profile was captured for this post.** Every profile value below is illustrative, chosen to show how to reason. The arithmetic on problem shapes comes from the challenge's published task files, and metric names and their meanings are checked against NVIDIA's [Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) and [Compute Triage Guide](https://docs.nvidia.com/nsight-compute/ComputeTriage/index.html) (accessed 2026-12-31). For the general tour of the tool, see [the Nsight Compute deep dive](/blog/machine-learning/performance-engineering/nsight-compute-kernel-deep-dive); here we only apply it.

## 1. Step zero: decide whether to trust the capture

`ncu` does not observe your kernel in the wild. It collects counters in several passes, replaying the same launch each time, and by default it flushes GPU caches between passes and locks clocks. Both defaults change what you measure.

The cache flush happens to suit this challenge: the judge starts every timed replay with a cold L2. Clock locking matches nothing the judge documents. So treat `ncu` durations as relative, and check them against your own CUDA-graph replay timing. NVIDIA's triage guide says a divergence beyond about 2x warrants investigating clock control, cache control or replay mode before you read anything else.

```bash
# One attention launch, full sections. -k filters by kernel name, -c 1 stops after one.
ncu --set full -k regex:attn -c 1 -o attn_bs32 python3 bench.py --bs 32 --layer full

# The handful of numbers this post uses, for a quick before and after.
ncu -k regex:attn -c 1 --csv \
  --metrics gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed \
  --metrics dram__bytes.sum \
  --metrics sm__warps_active.avg.pct_of_peak_sustained_active \
  --metrics launch__waves_per_multiprocessor \
  --metrics l1tex__data_bank_conflicts_pipe_lsu.sum \
  --metrics group:smsp__pcsamp_warp_stall_reasons \
  python3 bench.py --bs 32 --layer full
```

The command is a template and has not been run here; `bench.py` stands for your own driver. Profile the kernel outside the graph, on fresh inputs, then confirm any win by timing a graph replay. The [lab setup post](/blog/machine-learning/gpu-kernel-engineering/setting-up-the-lab-okc-sglang-image-and-nsight) covers the container flags (`--cap-add=SYS_ADMIN` for the performance counters), and [the judge post](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking) covers what the graph timing does.

The second half of step zero: write down the floor **before** you open the report. A percentage from the tool tells you how busy a unit was. It cannot tell you whether the work was needed.

## 2. Memory throughput against the floor

Take the full-attention decode load at batch 32. Each request attends over a context of about 80,000 tokens, drawn from 80,000 plus or minus 7.5%, and the judge's lower bound uses 0.925 of 80,000, or 74,000. Each GPU holds 2 key/value heads of 64 dimensions, and FP8 stores one byte per dimension for K and one for V. So a token costs $2 \times (64 + 64) = 256$ bytes, and the batch needs $32 \times 74{,}000 \times 256 = 606.2$ MB. At the H200's 4.8 TB/s ([NVIDIA H200 spec](https://www.nvidia.com/en-us/data-center/h200/)) that is 126.3 µs. The task file prints 126.4 µs for this shape, so the hand calculation and the judge agree.

Now the split that organizes everything else. Kernel duration against the floor factors into two independent numbers:

$$\frac{t_\text{floor}}{t} = \underbrace{\frac{B_\text{moved}}{t \cdot 4.8\,\text{TB/s}}}_{\text{bus utilization}} \times \underbrace{\frac{B_\text{needed}}{B_\text{moved}}}_{\text{purity}}$$

Bus utilization is what `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` reports. $B_\text{moved}$ is `dram__bytes.sum`. $B_\text{needed}$ is your own arithmetic, and the tool will never compute it for you.

![Three illustrative profiles of the same 606 MB read, each split into bus utilization, purity and fraction of the floor](/imgs/blogs/reading-an-nsight-compute-profile-2.webp)

The bars show why both factors matter: profile B's bus is nearly full and it still delivers the same fraction of the floor as profile C. The script below is illustrative, with made-up durations and byte counts for the three profiles, but the arithmetic is exact and it runs:

```python
# Split a kernel's distance from its floor into two factors.
PEAK = 4.8e12          # H200 HBM3e, bytes/s (NVIDIA spec page)
ROW = 2 * (64 + 64)    # 2 KV heads, FP8 K (64 B) + FP8 V (64 B) per token

useful = 32 * 74_000 * ROW      # batch 32, 0.925 x 80,000 tokens (judge's bound)

def read(duration_us, dram_bytes):
    t = duration_us * 1e-6
    bus = dram_bytes / (t * PEAK)         # gpu__dram_throughput pct
    purity = useful / dram_bytes          # needed bytes / moved bytes
    return bus, purity, bus * purity      # product = floor / duration

print(f"useful bytes {useful/1e6:.1f} MB, floor {useful/PEAK*1e6:.1f} us")
print(f"{'profile (illustrative)':<24}{'bus':>6}{'purity':>8}{'of SOL':>8}")
for name, us, mb in [("A: starved bus", 300, 620),
                     ("B: busy, wasteful", 260, 1150),
                     ("C: both middling", 260, 842)]:
    b, p, s = read(us, mb * 1e6)
    print(f"{name:<24}{b:>6.0%}{p:>8.0%}{s:>8.0%}")
```

```console
useful bytes 606.2 MB, floor 126.3 us
profile (illustrative)     bus  purity  of SOL
A: starved bus             43%     98%     42%
B: busy, wasteful          92%     53%     49%
C: both middling           67%     72%     49%
```

The three profiles call for three different fixes:

| Profile | What it says | Where to look next |
| --- | --- | --- |
| Bus low, purity high | Not enough requests in flight, or something else is serial | Occupancy, then stall reasons |
| Bus high, purity low | The bytes are real but most are wasted | Re-reads across split-K slices, over-fetched tiles, spills, a second pass over the cache |
| Both middling | Two smaller problems | Fix purity first; it is deterministic and visible in byte counts |

Two cautions about the "Memory Throughput" line in the Speed-of-Light section. It is a maximum over memory units, so it can read high because of L2 or shared memory while DRAM idles; the triage guide tells you to expand `gpu__compute_memory_throughput` and find the dominant unit. And for a kernel that does write-heavy work near the end, check read and write bytes separately before blaming the reads.

Verify blocks change the ratio but not the method. With 8 query tokens per request, the same 606 MB serves 8 times the math, and the floor barely moves (126.8 µs). The [roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) has the intensity numbers: 16 FLOP per byte for decode, 127.5 for verify, both left of the ridge.

## 3. Occupancy and bytes in flight

A memory-latency-bound kernel is only fast if enough loads are outstanding at once. By Little's law, bytes in flight equal bandwidth times latency. NVIDIA does not publish a loaded HBM latency for the H200, so take 1 µs as an assumption purely to size the problem: $4.8\,\text{TB/s} \times 1\,\mu\text{s} = 4.8$ MB in flight, or about 36 KB per SM across 132 SMs.

![Two SMs with 64 warp slots each: fully filled at 568 bytes in flight per warp, half filled at 1,136 bytes per warp](/imgs/blogs/reading-an-nsight-compute-profile-3.webp)

The slot grids show the lever. With 64 resident warps, each warp must keep about 568 bytes outstanding. With 32, each must keep about 1,136. A warp that issues one 16-byte load per lane has $32 \times 16 = 512$ bytes out, so at half occupancy it falls short unless it issues several independent loads before consuming any of them.

Read two numbers and compare them:

- **Theoretical occupancy** is what your resource footprint allows. When it is low, the `launch__occupancy_limit_*` metrics name the culprit: registers, shared memory, blocks or barriers.
- **Achieved occupancy** is `sm__warps_active.avg.pct_of_peak_sustained_active`. The triage guide treats below 60% as low unless the kernel is dominated by Tensor Core work or a throughput is already high. A large gap under theoretical points to imbalance, a tail or scheduling overhead, which is step five.

If you use async copies (`cp.async` or TMA), warps are no longer the unit that holds the bytes, and the producer's copy depth plays the same role. A producer that issues one tile and waits for it has a tiny number of bytes in flight no matter what occupancy says. [Warp specialization pipelines](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines) covers that pattern, and [Hopper for kernel writers](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) covers the hardware behind it.

## 4. Stall reasons: what the warps are waiting on

Stall sampling answers "when a warp could not issue, why". The metrics are `smsp__pcsamp_warps_issue_stalled_<reason>`, and the Source Counters section maps samples to lines. Two traps come first. `selected` is not a stall, and `not_selected` is a scheduler state: the warp was ready and another was picked, which usually means you have plenty of warps. And samples land on the **consumer** instruction, so the line that glows is the one waiting, not the load that caused the wait.

![Illustrative stall breakdown in which long_scoreboard at 46 percent crosses a 30 percent flag line](/imgs/blogs/reading-an-nsight-compute-profile-5.webp)

The triage guide suggests flagging any single category above about 30% of stall cycles, which the dashed line marks. These are the reasons a decode kernel meets:

| Reason | Meaning | Decode-kernel reading |
| --- | --- | --- |
| `long_scoreboard` | Waiting on a global, local or texture load | Latency-bound: issue loads earlier, unroll, stage with async copies |
| `short_scoreboard` | Waiting on shared memory or special math | Check bank conflicts; `exp` and reciprocal in softmax also count |
| `lg_throttle` | Global/local instruction queue full | Too many narrow loads; widen them |
| `mio_throttle` | Shared-memory and special-math queue full | Fewer, wider shared-memory accesses |
| `barrier` | Waiting for sibling warps at a block barrier | Uneven work before the barrier; fix the region above it |
| `warpgroup_arrive` | Waiting on a WGMMA group | Skew across the four schedulers, often a late TMA tile |
| `math_pipe_throttle` | Arithmetic pipe oversubscribed | Compute-bound; rare in decode, so suspect wasted math |
| `drain` | Outstanding stores after exit | Heavy writes at kernel end; related to tail effects |

`long_scoreboard` dominating does not mean the kernel is bandwidth-bound. The guide draws that line explicitly: it is **latency**-bound, and the fix is to hide latency, not to move fewer bytes. Those are different profiles (A and B above) even though both stall on memory.

`warpgroup_arrive` deserves a note for anyone writing a WGMMA kernel. The guide calls frequent samples a sign of skew or mismatched TMA and MMA pipelining, not an inherent cost of WGMMA.

## 5. Bank conflicts: the cheap check that is often skipped

Shared memory has 32 banks, and successive 4-byte words go to successive banks. One warp's load is served in one pass if its 32 lanes hit distinct banks, or the same word (broadcast is free). Otherwise it takes as many wavefronts as the busiest bank has distinct words, and conflicts equal wavefronts minus one.

![Thirty-two lanes placed into 32 shared-memory banks: stride 4 fills one row, stride 64 stacks 16 rows in two banks, stride 132 lands one per bank](/imgs/blogs/reading-an-nsight-compute-profile-4.webp)

The grids make the rule visible, and a few lines of Python give the exact counts for any stride:

```python
# Wavefronts for one warp doing a 4-byte shared-memory load at a fixed stride.
def wavefronts(stride_bytes, base=0):
    banks = {}
    for lane in range(32):
        word = (base + lane * stride_bytes) // 4
        banks.setdefault(word % 32, set()).add(word)   # same word = broadcast
    return max(len(words) for words in banks.values())

print(f"{'stride B':>8}{'wavefronts':>12}{'conflicts':>11}")
for s in (0, 4, 8, 64, 128, 132):
    w = wavefronts(s)
    print(f"{s:>8}{w:>12}{w - 1:>11}")
```

```console
stride B  wavefronts  conflicts
       0           1          0
       4           1          0
       8           2          1
      64          16         15
     128          32         31
     132           1          0
```

A 64-byte stride is exactly one FP8 K row for one head, so a tile laid out as rows of 64 and read column-wise is the trap. Padding the row to 68 or 132 bytes, or swizzling, spreads the lanes back across banks. The layout algebra is the subject of [CuTe layouts](/blog/machine-learning/gpu-kernel-engineering/cute-layouts-the-mental-model).

In the report, `l1tex__data_bank_conflicts_pipe_lsu.sum` counts them, and the guide's symptom threshold is conflicts above roughly 10% of shared-memory wavefronts. The same guide warns that high `short_scoreboard` does not prove bank conflicts, so require both signals. Note also that loads wider than 4 bytes per lane need more than one wavefront even with no conflict, so compare against the ideal, not against one.

## 6. Tail effects: who finishes last

A kernel finishes when its last block does. In decode, work units are lumpy: request lengths differ, and the units are few compared with 132 SMs. At batch 32 with 2 KV heads there are only 64 natural (request, head) units, so a kernel that gives each unit one CTA cannot use more than 64 SMs, whatever else it does.

The script below is a **model, not a measurement**: it assumes cost proportional to tokens, one CTA per SM, and lengths drawn uniformly from 80,000 plus or minus 7.5%. Each new CTA goes to the SM that frees up first.

```python
# Model, not a measurement: greedy scheduling of equal-cost-per-token work on 132 SMs.
import heapq, random
SMS = 132
rng = random.Random(0)
lengths = [rng.randint(74_000, 86_000) for _ in range(32)]   # 80,000 +/- 7.5%

def efficiency(chunk):
    units = []
    for n in lengths:
        for _head in range(2):                     # 2 KV heads per GPU
            step = chunk or n
            units += [min(step, n - i) for i in range(0, n, step)]
    free = [0] * SMS
    for u in units:                                # next unit to first idle SM
        heapq.heappush(free, heapq.heappop(free) + u)
    return len(units), len(units) / SMS, sum(units) / (SMS * max(free))

print(f"{'chunk':>7}{'CTAs':>7}{'waves':>7}{'SM busy':>9}")
for c in (None, 16384, 8192, 4096, 2048, 1024):
    n, w, e = efficiency(c)
    print(f"{str(c or 'whole'):>7}{n:>7}{w:>7.2f}{e:>9.1%}")
```

```console
  chunk   CTAs  waves  SM busy
  whole     64   0.48    45.2%
  16384    342   2.59    79.0%
   8192    662   5.02    94.8%
   4096   1284   9.73    94.8%
   2048   2530  19.17    98.1%
   1024   5030  38.11    99.2%
```

![Schematic SM timelines and a bar chart: whole-request units leave SMs idle, smaller chunks reach nearly full use](/imgs/blogs/reading-an-nsight-compute-profile-6.webp)

The figure and table agree on the shape of the curve: 45.2% busy with whole requests, 98.1% at 2,048-token chunks. Halving the chunk again buys 1.1 points, and in a real kernel each chunk adds a partial softmax state to merge, which the model ignores. Notice also that 8,192 and 4,096 tie at 94.8%: what matters is how the waves divide, not the chunk size alone.

In the report, look at `launch__waves_per_multiprocessor` first; the Profiling Guide notes that partial waves can leave some SMs idle while others still have work. Then open the PM Sampling timeline (add `--section PmSampling`), where a tail appears as activity tapering before the end. `drain` stalls can point the same way when the last blocks are flushing stores.

## Three illustrative readings

These are constructed examples, not captured profiles. Each shows the order of reasoning.

### 1. The bus is idle and every warp is waiting

Profile A: 43% bus, 98% purity, `long_scoreboard` 46%, achieved occupancy 30%. Purity rules out wasted bytes. Low bus with a dominant long scoreboard and no saturated unit is the guide's "bytes in flight" symptom. The occupancy figure says warps are scarce, so check `launch__occupancy_limit_*` before adding loads. If shared memory is the limit, smaller tiles raise the block count; if registers are, unrolling would make it worse.

### 2. The bus is full and the kernel is still slow

Profile B: 92% bus, 53% purity. No latency trick helps, because there is no spare bandwidth to fill. The kernel moves 1,150 MB to deliver 606. In a split-K attention kernel, the first suspects are a tile that over-reads past each request's live length, and partial results spilled to global memory and read back. Fixing purity to 90% at the same bus rate would cut time by about 41%, since $1 - 0.53 / 0.90 = 0.41$.

### 3. Full-batch is fine, batch 1 is not

A single request at sliding window reads 524 KB, a 0.11 µs floor that no kernel reaches, because the ramp and the tail are the whole runtime. Here throughput percentages mislead and the question is launch structure. The winning serving-track build's answer for its 8-token verify step was to [split the keys across a thread-block cluster](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) so that one small query fills more of the machine, and to fuse the surrounding norm and cache-write kernels into the same launch.

## The checklist

| Order | Question | Metric or view | If yes |
| --- | --- | --- | --- |
| 0 | Does the duration match graph timing within about 2x? | Kernel duration | Trust it; else fix replay, clocks, cache |
| 1 | Is bus times purity near 1? | `gpu__dram_throughput`, `dram__bytes` against your count | Stop: redesign the algorithm or fuse neighbours |
| 2 | Is purity low? | Bytes moved over bytes needed | Fix re-reads and over-fetch |
| 3 | Is achieved occupancy under 60%? | `sm__warps_active`, `launch__occupancy_limit_*` | Raise it, or add loads in flight |
| 4 | One stall reason above 30%? | `smsp__pcsamp_warps_issue_stalled_*` | Apply the table in section 4 |
| 5 | Conflicts above about 10% of wavefronts? | `l1tex__data_bank_conflicts_pipe_lsu` | Pad, swizzle, or widen loads |
| 6 | Partial waves or a tapering timeline? | `launch__waves_per_multiprocessor`, PM Sampling | Chunk finer, merge partials |

Make one change, re-profile, and keep it only if the duration moved. A throughput percentage can fall while the kernel gets faster, simply because you removed work.

## When to open ncu, and when not to

Open it when one kernel is the wall and you can name the shape. Skip it when the gap is between kernels: launch overhead, host round trips and missing fusion are invisible inside a single launch, and Nsight Systems shows them. The [timeline post](/blog/machine-learning/performance-engineering/nsight-systems-for-ai-services) is the tool for that question. And if you have no H200, do not tune occupancy or tile sizes on a different architecture and expect them to transfer; [Triton, TileLang and CUDA on Hopper](/blog/machine-learning/gpu-kernel-engineering/triton-tilelang-cuda-on-hopper-when-each-wins) and [the CuTe DSL GEMM walkthrough](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) show what each tool lets you control once you know what to change.

> **On the board**
>
> **Moves:** mainly `muse_attention_decode`, and the same reading order applies to the decode layer and the dense projections.
>
> **Lever:** spend the daily check runs on the limiter that the profile names, using the split of bus utilization times purity, rather than on tile sizes chosen by guess.
>
> **Rule fence:** every key in the window or context must be attended. No sparse, top-k or block-skipping attention, and no skipping values by weight, so purity can be improved only by not re-reading, never by reading less than the task requires. The KV cache stays FP8, and timed calls must replay cleanly as a CUDA graph.
