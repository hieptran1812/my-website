---
title: "MoE Routing Kernels: Sigmoid, Top-k, Sort and Align"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How 256 router logits become per-expert token lists on the GPU: one warp per token for top-8, a block-aligned sort for 32 local experts, and fixed shapes that survive a CUDA graph."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "moe", "router", "top-k", "cuda", "cuda-graphs", "sglang", "marlin", "h200", "expert-parallelism"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 13
---

A router answers a question per token: which 8 of 256 experts should I visit? The expert kernel needs the opposite question answered: I am expert 24, which tokens are mine? Between the two sits a small, unglamorous step that multiplies nothing. It scores, picks, sorts and pads.

In the Open Kernel Challenge, that step ran before every one of the 60 mixture-of-experts layers in a decode step. A comment in SGLang's own source puts one version of the sort at about 4.4 µs. The floor for the whole expert block at one token was 11.4 µs. Bookkeeping that costs a third of the floor is not bookkeeping any more.

![Eight tokens with eight picks each on the left, 14 of them colored as local, and the same 14 picks gathered into eight per-expert bins on the right](/imgs/blogs/moe-routing-kernels-sigmoid-topk-sort-and-align-1.webp)

The diagram above is the mental model, drawn from one input of the challenge's own generator. Think of a restaurant pass. Waiters bring tickets sorted by table; each cook wants tickets sorted by dish. Someone has to re-sort the rail before any pan gets hot, and the pans are where the money is. Notice how grey the left side is: 50 of the 64 picks belong to cooks in other kitchens.

## What the challenge measured, and where

**Rule of thumb: know which half of the routing your problem hands you for free.**

| Problem | Routing you receive | Routing you do |
| --- | --- | --- |
| `muse_moe_w4a16` | `topk_ids` and `topk_weights` per token | keep local picks, build per-expert lists |
| `muse_decode_layer` | nothing | logits, sigmoid, biased top-8, renormalize, then the lists |

The experts problem starts after the router. Ids come in as an `int32` tensor of shape `[M, 8]` for $M$ tokens, and the timed GPU owns experts 0 to 31. The layer problem starts from raw hidden states, and its `local_start` arrives as a one-element GPU tensor, so even *which* 32 experts are yours is unknown to the host.

SGLang's baseline runs this sequence between the logits and the first GEMM:

1. `FusedMuseSparkRouting`: sigmoid, bias, top-8 and renormalize in one launch.
2. Three small PyTorch ops in the layer: subtract `local_start`, wrap modulo 256, then map ids outside 0 to 31 to −1.
3. `moe_align_block_size`: one or two launches that sort and pad.

Step 1 is already well fused. Steps 2 and 3 are where the slack was.

## Routing: one warp owns one token

**Rule of thumb: when a row fits in one warp's registers, give each warp a row and never touch shared memory.**

The math per token is short. With logits $z_e$ over 256 experts and a learned selection bias $b_e$:

$$s_e = \sigma(0.17678\, z_e), \qquad S = \mathrm{top8}(s_e + b_e), \qquad g_e = \frac{s_e}{\sum_{j \in S} s_j + 10^{-15}}.$$

The bias takes part in the choice and then disappears. The weights $g_e$ come from the unbiased scores.

At `a55ab7d5`, the originally announced base, [SGLang's `routing.cuh`](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/jit/csrc/muse_spark_v12/routing.cuh) has a design worth studying. A warp has 32 lanes, and 256 experts divided by 32 lanes is 8 scores each. One warp therefore holds the entire row in registers.

![A warp drawn as 32 columns of eight sorted scores, with the 32 heads outlined, one winning head moving to a tray of eight seats, and its column shifting up](/imgs/blogs/moe-routing-kernels-sigmoid-topk-sort-and-align-2.webp)

Each lane sorts its own 8 scores once. Then come 8 rounds. In each round only the 32 column heads compete: a warp-wide maximum finds the best key, a ballot finds the lane holding it, two shuffles broadcast the expert id and score, and the winning lane shifts its column up by one. A naive argmax loop would rescan all 256 scores every round.

Two details matter beyond speed:

- **The local sort must be stable, and ties go to the lowest expert id.** Under expert parallelism all eight GPUs compute the same routing separately. If two of them break a tie differently, one expert runs twice or never. [The router post](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap) covers how often scores tie.
- **You cannot shortcut to your own 32 experts.** Whether expert 5 is in the top 8 depends on the other 255 scores. Every GPU ranks all 256, then keeps its share.

## What moe_align_block_size builds

**Rule of thumb: sort indices, never activations.**

The expert GEMM, [Marlin's W4A16 kernel](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy), works on fixed-height blocks of rows that all belong to one expert. The align step produces exactly three things for it:

- `sorted_ids`: pair indices grouped by expert, each group padded to a full block.
- `expert_ids`: one owner per block.
- `num_tokens_post_padded`: how many slots are in use, as a value *on the GPU*.

![Twelve routing pairs in token order above three blocks of four slots, grouped by expert with padded empty slots, and the five remote pairs left behind](/imgs/blogs/moe-routing-kernels-sigmoid-topk-sort-and-align-3.webp)

Walk through the small case in the figure: 4 tokens, 3 picks each, 12 pairs. Five pairs are remote. The local ones count out as 2 for E0, 4 for E2 and 1 for E3. Padded to blocks of 4 those become 4, 4 and 4, so the prefix sum gives starting slots 0, 4 and 8. Seven real rows occupy 12 slots. E1 gets no block at all, and that is the point: no block means nobody reads its 28.3 MB of weights.

One list serves both GEMMs, read two ways. A pair index $p$ stands for token $\lfloor p/8 \rfloor$ and slot $p \bmod 8$. The first GEMM (`w13`) divides by 8 to find its input row, because eight pairs share one token's activation. The second (`w2`) uses $p$ directly, because each pair now has its own intermediate row. The post-norm sum uses the same local ids to skip remote rows; [the fused epilogue post](/blog/machine-learning/gpu-kernel-engineering/fusing-swiglu-post-expert-norm-and-weighted-sum) picks up there.

### Where the remote picks go

SGLang shifts every id by one, so −1 lands in bucket 0 like any other expert. Remote pairs are counted, padded, sorted and written out as blocks owned by "expert −1". Every thread block of the GEMM then scans `expert_ids` from the start, counts the −1 entries, and steps over them while looking for its own work.

That is correct but wasteful. At 256 tokens the remote pairs fill about 26 blocks of 64, as many as the real work does. Dropping them in the sort costs one comparison per pair.

## Block size decides how often you read the weights

**Rule of thumb: each block is one read of an expert's weights. Padding is free until about 58 rows, then it is not.**

Block size looks like a padding knob. In a memory-bound kernel it is a bandwidth knob, because an expert whose rows span three blocks has its weights walked three times.

To see real counts, I ran the challenge's input generator on a CPU, 200 seeds per load, and counted. `Block` is what SGLang's baseline picks: the smallest of 8, 16, 32, 48, 64 for which $8M / 32 / \text{block} \lt 0.9$.

| Tokens M | Block | Pairs | Local pairs | Experts touched | Largest expert | Blocks used | Slots holding a real row |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8 | 8 | 2.6 | 2.6 | 1.0 | 2.6 | 12% |
| 8 | 8 | 64 | 13.6 | 8.5 | 3.9 | 8.5 | 20% |
| 16 | 8 | 128 | 25.6 | 12.1 | 7.4 | 12.4 | 26% |
| 32 | 16 | 256 | 50.0 | 16.2 | 14.7 | 16.5 | 19% |
| 128 | 48 | 1,024 | 192.7 | 22.6 | 54.7 | 23.2 | 17% |
| 256 | 64 | 2,048 | 393.9 | 24.8 | 120.9 | 26.3 | 23% |

These are averages over my CPU seeds, not the judge's private inputs. They line up with its published floors, though: 0.75 × 2.6 experts at one token gives the 1.9 that [the roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) recovers from the 11.4 µs figure.

Now price a block. Its weights are $3 \times 4096^2 \times 0.5625 = 28.3$ MB, or 5.90 µs at the H200's 4.8 TB/s. One row through both GEMMs is $2 \times 3 \times 4096^2 = 100.7$ MFLOP, or 0.102 µs at 989 dense BF16 TFLOPS ([NVIDIA's spec page](https://www.nvidia.com/en-us/data-center/h200/) lists 1,979 with sparsity). The two meet at $5.90 / 0.102 \approx 58$ rows, if the kernel multiplies the whole tile, padding included.

![Paired bars for block sizes 8 to 64 at 256 tokens: weight reads fall from 363 to 155 microseconds while padded math rises from 50 to 171, and 48 has the lowest taller bar at 162](/imgs/blogs/moe-routing-kernels-sigmoid-topk-sort-and-align-4.webp)

Read the taller bar of each pair. Blocks of 8 would read weights 61.5 times for 24.8 experts, a 363 µs floor. Blocks of 64 nearly eliminate re-reads but push the padded math to 171 µs, past the bytes. Blocks of 48 land at 162 µs. The baseline picks 64 here, so this model gives 48 a 6% edge on paper. Re-reads that hit in L2 would help small sizes.

The better answer is to stop choosing one size. The align kernel already knows each expert's count. If it publishes counts instead of padded blocks, the GEMM can give an expert with 3 rows a small tile and an expert with 120 rows several full ones. That is the subject of [grouped GEMM under skewed routing](/blog/machine-learning/gpu-kernel-engineering/grouped-gemm-under-skewed-routing).

## Three code paths, and the 257th bucket

**Rule of thumb: size the histogram by the experts you own, not the experts that exist.**

At the same commit, [SGLang's wrapper](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py) chooses between three implementations:

| Path | Condition | Launches |
| --- | --- | --- |
| Small-batch CUDA | under 1,024 pairs *and* at most 64 buckets | 1 |
| Small-count Triton | at most 64 pairs, over 64 buckets | 1 |
| Generic align, then sort | everything else | 2 |

The baseline renames its experts to 0 to 31 and −1. Only 33 buckets can ever be non-empty. Yet it passes 256 as the expert count, which makes 257 buckets and closes the first row for every load.

![Map of pairs against bucket count: at 257 buckets loads of 16 tokens and up need two launches, while at 33 buckets the 16 and 32 token loads drop into the one-launch region](/imgs/blogs/moe-routing-kernels-sigmoid-topk-sort-and-align-5.webp)

Passing 32 moves the 16-token and 32-token loads to a single launch. The outputs describe the same blocks, since empty buckets take no slots. The 128-token load misses by the thinnest margin available: $128 \times 8$ is exactly 1,024, and the test is a strict less-than.

Why the 64-bucket limit? The small-batch kernel gives every thread a private histogram, so its shared memory grows with the square of the bucket count. For 33 buckets the source's formula gives $(34 \times 33 + 34) \times 4 = 4{,}624$ bytes. For 257 it gives 266,256 bytes, more than the 227 KB a Hopper thread block can request.

And why does the generic path need two launches? It fills the slot buffer with padding markers in one thread block while another builds the prefix sums. Then every pair does an atomic add on its expert's cursor and writes itself into place. Those writes must land *after* the fill, and thread blocks in one launch cannot wait for each other. The launch boundary is the barrier. Put the whole job in one thread block and `__syncthreads()` does the same thing without a second launch.

What is that worth? SGLang's comment on its single-token variant puts the two-kernel pair at about 4.4 µs and the one-warp replacement at about 1.5 µs. It names no GPU, so treat it as a scale rather than a promise. A saving of 2.9 µs across 60 layers is 174 µs per step.

## One lane per expert

**Rule of thumb: 32 local experts and 32 lanes is a gift. Use it.**

A sort specialized for this problem is smaller than any of the three. The bucket count equals the warp width, so the prefix sum is five shuffles in one warp, and there is no expert axis left to loop over. This sketch is illustrative and I have not compiled it:

```cpp
// Illustrative. One thread block of 256 threads; ids are global, 0..255.
template <int BLOCK>
__global__ void align_local(const int* ids, int n, const int* local_start,
                            int* slots, int* owner, int* n_blocks) {
  constexpr int LOCAL = 32;                       // lane i of warp 0 owns expert i
  __shared__ int cursor[LOCAL];
  const int t = threadIdx.x, base = *local_start; // read on the device, never on the host
  if (t < LOCAL) cursor[t] = 0;
  __syncthreads();

  for (int p = t; p < n; p += blockDim.x) {       // 1. histogram, remote pairs dropped
    int e = (ids[p] - base) & 255;
    if (e < LOCAL) atomicAdd(&cursor[e], 1);
  }
  __syncthreads();

  if (t < LOCAL) {                                // 2. pad, scan, publish
    int mine = (cursor[t] + BLOCK - 1) / BLOCK, end = mine;
    for (int d = 1; d < LOCAL; d <<= 1) {
      int left = __shfl_up_sync(0xffffffffu, end, d);
      if (t >= d) end += left;
    }
    for (int b = end - mine; b < end; ++b) {
      owner[b] = t;
      for (int i = 0; i < BLOCK; ++i) slots[b * BLOCK + i] = n;   // n marks padding
    }
    cursor[t] = (end - mine) * BLOCK;             // the count becomes a write cursor
    if (t == LOCAL - 1) *n_blocks = end;
  }
  __syncthreads();                                // fill lands before scatter

  for (int p = t; p < n; p += blockDim.x) {       // 3. scatter
    int e = (ids[p] - base) & 255;
    if (e < LOCAL) slots[atomicAdd(&cursor[e], 1)] = p;
  }
}
```

The three PyTorch ops for remapping vanish into one subtract and mask. The −1 bucket is gone, so the GEMM has nothing to skip. The two atomics run in shared memory instead of global memory.

Order inside a bucket still depends on which thread gets there first. That is harmless here, since every pair writes its own output row.

## Fixed grids, moving counts

**Rule of thumb: everything the host decides must come from shapes. Everything that depends on routing must stay on the GPU.**

A CUDA graph records launches: which kernels, how many thread blocks, which pointers. Replay repeats that recording with new data in the same buffers. The challenge timed replays on fresh inputs, so any routing-dependent choice made on the host during capture is frozen at whatever the first input happened to be.

The natural PyTorch code for this step breaks that rule at once. `(ids == e).nonzero()` returns a tensor whose *length* depends on values. PyTorch cannot size it without asking the GPU, and that question is a host sync. Below is a fixed-shape version of routing and alignment next to the obvious one. `FakeTensorMode` runs PyTorch ops with shapes but no values, which makes it a handy pre-check for graph safety on a machine with no GPU.

```python
# Illustrative, CPU only: routing and list building with fixed shapes throughout.
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

E, K, LOCAL, MULT = 256, 8, 32, 0.1767766952966369

def route(logits, bias):
    score = torch.sigmoid(logits * MULT)
    ids = (score + bias).topk(K, -1).indices             # the bias picks...
    w = score.gather(1, ids)                              # ...but never weighs
    return ids.int(), w / (w.sum(-1, keepdim=True) + 1e-15)   # all 8, remote ones too

def align(ids, local_start, block, buckets=LOCAL):
    """Fixed-size outputs: slots (pair index, or n for padding), expert per block, block count."""
    n = ids.numel()
    e = (ids.flatten().long() - local_start) % E          # local experts become 0..31
    e = torch.where(e < LOCAL, e, buckets)                # remote pairs share one last bucket
    count = torch.zeros(buckets + 1, dtype=torch.long).scatter_add_(0, e, torch.ones_like(e))
    padded = (count + block - 1) // block * block
    padded = torch.cat([padded[:buckets], padded.new_zeros(1)])    # drop the remote bucket
    start = padded.cumsum(0) - padded
    pair = torch.arange(n)
    rank = ((e[None] == e[:, None]) & (pair[None] < pair[:, None])).sum(1)
    cap = (min(n, buckets) * (block - 1) + n + block - 1) // block * block   # shape only
    pos = torch.where(e < buckets, start[e] + rank, cap)  # remote pairs go to a trash slot
    slots = torch.full((cap + 1,), n).scatter_(0, pos, pair)[:cap]
    first = torch.arange(cap // block) * block
    owner = torch.searchsorted(padded.cumsum(0), first, right=True)
    return slots, owner, padded.sum() // block

def dynamic(ids, local_start, block):                     # the obvious version
    e = (ids.flatten().long() - local_start) % E
    return [(x, (e == x).nonzero().flatten()) for x in e[e < LOCAL].unique().tolist()]

gen = torch.Generator().manual_seed(0)
logits, bias = 5 * torch.randn(33, E, generator=gen), 0.055 * torch.randn(E, generator=gen)
start = torch.tensor([64])                                # a device tensor in the layer problem
ids, w = route(logits, bias)

for buckets in (LOCAL, E):
    slots, owner, blocks = align(ids, start, 16, buckets)
    got = {}
    for b in range(int(blocks)):
        row = slots[16 * b: 16 * b + 16]
        got.setdefault(int(owner[b]), []).extend(row[row < ids.numel()].tolist())
    want = {x: t.tolist() for x, t in dynamic(ids, start, 16)}
    print(f"{buckets:3d} buckets: {int(blocks)} blocks used of {len(owner)} allocated, lists match: {got == want}")

for name, fn in (("fixed", align), ("dynamic", dynamic)):
    with FakeTensorMode(allow_non_fake_inputs=True) as mode:   # shapes only, no values: like a capture
        try:
            fn(mode.from_tensor(ids), mode.from_tensor(start), 16)
            print(f"{name:8s} traces without values")
        except Exception as err:
            print(f"{name:8s} {type(err).__name__}")
local = (ids - start) % E < LOCAL
print("local routes", int(local.sum()), "| weight they carry per token, mean", round(float((w * local).sum(1).mean()), 3))
```

Output on PyTorch 2.7.1 with `python3 -I route.py`:

```console
 32 buckets: 17 blocks used of 47 allocated, lists match: True
256 buckets: 17 blocks used of 257 allocated, lists match: True
fixed    traces without values
dynamic  DynamicOutputShapeException
local routes 35 | weight they carry per token, mean 0.133
```

Both bucket counts give identical lists, and only the allocation differs. The pre-check is necessary but not sufficient: it catches value-dependent shapes, not a stale pointer. [The CUDA graphs post](/blog/machine-learning/inference-engineering/cuda-graphs-and-torch-compile-for-the-decode-loop) covers the rest.

![Four memory strips to scale: 18,240 slots allocated for 257 buckets, 4,128 for 33 buckets, 1,683 used by local blocks, 394 real local pairs](/imgs/blogs/moe-routing-kernels-sigmoid-topk-sort-and-align-6.webp)

The strips show the price of freezing at 256 tokens. The buffer covers the worst case for the shape: 18,240 slots with 257 buckets, 4,128 with 33. Real pairs fill 394. The memory is trivial, 73 KB at most. The GEMM also starts with a fixed number of thread blocks, each reading the block count from GPU memory and deciding whether it has work. A thread block that finds none should exit on its first load.

## Three ways this step goes wrong

**1. Filtering before renormalizing.** Dropping remote picks early looks like a free saving. But the denominator $\sum s_j$ runs over all 8 picks, including the ones other GPUs own. In the run above local picks carried 13% of a token's weight on average. Normalize over those alone and that GPU's output comes out about seven times too large. Everything still has the right shape, and with one GPU owning all experts the bug disappears, so a single-device test passes.

**2. Reading `local_start` once.** The layer problem supplies it per input as a GPU tensor. Calling `.item()` on it is a forbidden sync. Caching the first value in Python is worse, because it survives capture and quietly selects the wrong 32 experts on the next input. Pass the pointer and subtract inside the kernel.

**3. Leaving the sort on the critical path.** In SGLang's layer the router and top-8 run on a side stream while the pooler GEMM runs on the main one. The pooler reads 67.1 MB, at least 14.0 µs, so routing hides behind it. The align step does not: it runs on the main stream after the two join. Nothing it needs comes from the pooler. Moved to the side stream, it could finish while the pooler is still reading weights, and its cost would mostly vanish from the timeline without the kernel getting any faster. The experts problem has no such cover, since its ids arrive as inputs.

## When to reach for each, and when not to

- **One warp per token** suits top-k over a few hundred candidates with small k. Past roughly a thousand candidates each lane holds 32 or more scores, the register sort grows, and a multi-warp design starts to pay.
- **A one-block sort** suits decode and verify loads: 2,048 pairs is 8 per thread. Prefill, with thousands of tokens, wants the parallel version.
- **No separate sort at all** is worth trying at one token. Eight distinct ids need no histogram. The GEMM can rank them itself in a few instructions, removing the launch entirely.
- **Leave it alone** if your expert GEMM is still far from its floor. At 256 tokens the experts need 109 µs at best, and a few microseconds of sorting will not decide that load.

## On the board

- **Problems:** `muse_moe_w4a16` (local filter and lists) and `muse_decode_layer` (the full chain from logits). The serving track, closed on 2026-11-19, ran the same steps inside SGLang.
- **Lever:** one launch in place of up to two aligners and three remap ops, no −1 blocks for the GEMM to skip, and tiles sized from real counts. It counts most at 1 to 32 tokens, where fixed microseconds are a large share of the time. Every load carried equal weight in the geometric mean.
- **Rule fence:** no host syncs and no allocating or branching on input values in the timed call, only on shapes and `config`. No caching anything derived from the inputs, so yesterday's routing cannot seed today's lists. In the layer problem you could not trim routes to lighten the load: each pick had to score within 0.05 of the reference's 8th best, and this GPU had to receive at least the reference's routes minus 8% and 4, and its distinct experts minus 15% and 2.
