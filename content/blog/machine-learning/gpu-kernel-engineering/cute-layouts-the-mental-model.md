---
title: "CuTe Layouts: The Mental Model for Reading Hopper Kernels"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Read CUTLASS 3 and CuTe code without fear: a layout is a shape and a stride, tiling and thread partitioning are layout algebra, and a swizzle is one XOR, all worked on the Open Kernel Challenge's real shapes."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "cute", "cutlass", "h200", "wgmma", "shared-memory", "tiling", "muse-spark-open"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 12
---

Open any CUTLASS 3 kernel and the first screen looks like a type error: `local_tile`, `partition_S`, `tCsA`, `Layout_K_SW128_Atom`, shapes nested three levels deep. It is tempting to conclude that CuTe is a template language you either learned years ago or never will. It is closer to the opposite. Almost the whole library is one idea, a function from coordinates to memory offsets, plus a few operations that build new functions from old ones. Once you can evaluate that function by hand, the names decode themselves.

![One logical 2 by 4 matrix stored in three memory orders, each chosen only by its layout](/imgs/blogs/cute-layouts-the-mental-model-1.webp)

The diagram above is the mental model: the same logical 2×4 matrix sits in memory in three different orders, and the only thing that changed is the layout (shape:stride). Code that asks for element `(m, n)` never notices.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) closed on November 19, 2026, but its five kernel problems remain a good place to practice, because the shapes are public and concrete. Every example below uses one of them. SM basics live in [inside the GPU](/blog/machine-learning/high-performance-computing/inside-the-gpu-sms-warps-and-the-simt-execution-model), and the Hopper instructions themselves in [Hopper SM90 for kernel writers](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters). This post is only about the addressing.

## 1. A layout is a function

A CuTe `Layout` is a pair written `Shape:Stride`. The shape says which coordinates exist. The stride says how far each step along a coordinate moves in memory. For a flat shape the whole function is a dot product:

$$\text{offset}(c_0, c_1, \dots) = \sum_i c_i \cdot d_i$$

where $c_i$ is the coordinate along mode $i$ and $d_i$ is that mode's stride. A 2×4 row-major matrix is `(2,4):(4,1)`. The column-major one is `(2,4):(1,2)`. Nothing else differs, so a transpose is free: swap the two entries of the shape and the two entries of the stride, and you have described the transposed matrix without moving a byte.

The part that surprises people is that a mode can itself be a tuple. `(2,(2,2)):(4,(2,1))` has two top-level modes, rows and columns, but the column mode is made of two smaller digits with strides 2 and 1. You can still index it with a single column number `n`: CuTe splits `n` into digits, leftmost digit fastest, and applies each digit's stride. That is how one object can be "a matrix" to the algorithm and "a tiled, interleaved thing" to the hardware at the same time.

Here is a minimal model of it. This is my illustrative Python, not CuTe's API, and it is the script behind every number in sections 1, 2, 4 and 5.

```python
def flat(t):
    return [t] if isinstance(t, int) else [x for s in t for x in flat(s)]

def index(shape, stride, coord):
    """coord is nested like shape; an int may stand for a whole nested mode."""
    if isinstance(shape, int):
        return coord * stride
    if isinstance(coord, int):          # 1-D coordinate, leftmost mode fastest
        out = 0
        for s, d in zip(flat(shape), flat(stride)):
            out, coord = out + (coord % s) * d, coord // s
        return out
    return sum(index(s, d, c) for s, d, c in zip(shape, stride, coord))

S, D = (2, (2, 2)), (4, (2, 1))
for m in range(2):
    print([index(S, D, (m, n)) for n in range(4)])
```

It prints:

```
[0, 2, 1, 3]
[4, 6, 5, 7]
```

That matches the `print2D` output for this layout in [CuTe's layout document](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/01_layout.md). Neither row-major nor column-major, and no special case needed.

A `Tensor` is then just a pointer plus a layout, `tensor(m, n) = ptr[layout(m, n)]`. The pointer may live in global memory, shared memory or registers. The algebra is identical in all three, which is the reason CuTe code can read the same from the HBM load down to the multiply.

One small thing you will meet constantly: `_8` is a compile-time 8 and a bare `8` is a runtime one. Static values let the compiler fold the index arithmetic into constants. In a challenge submission the shapes are fixed (branching on them is allowed, branching on input values is not), so nearly everything can be static.

## 2. Tiling: the same memory, one more level of nesting

Take the `qkv_gate` projection from the `muse_bf16_proj` problem. Its BF16 weight is `[2304, 8192]`, stored row-major, so as a layout it is `(2304, 8192):(8192, 1)` in elements.

A kernel cannot swallow that at once. It cuts the matrix into tiles, here 128 rows by 64 columns, which is $128 \times 64 \times 2 = 16{,}384$ bytes. CuTe calls this a divide. The `zipped_divide` form returns a layout with two top-level modes, "inside a tile" and "which tile":

`((128, 64), (18, 128)) : ((8192, 1), (1048576, 64))`

Read it from the outside in. There are 18 × 128 tiles. Stepping one tile down moves $128 \times 8192 = 1{,}048{,}576$ elements. Stepping one tile right moves 64. Inside a tile the strides are still 8192 and 1, because the tile is a window into the original matrix, not a copy of it.

![qkv_gate weights 2304 by 8192 cut into 18 by 128 tiles of 128 by 64, with one tile magnified](/imgs/blogs/cute-layouts-the-mental-model-2.webp)

The figure is to scale. The thing to notice is how small a tile is against the matrix: the kernel makes 2,304 of these trips. The script confirms the decomposition loses nothing: the last element of the last tile, `(127, 63)` of tile `(17, 127)`, lands at offset 18,874,367, which is $2304 \times 8192 - 1$.

The whole weight is $2304 \times 8192 \times 2 = 37{,}748{,}736$ bytes. At H200's [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/) that is 7.86 µs, the 7.9 µs floor the challenge printed next to this shape. Tiling cannot lower that number. What it decides is whether the SM gets the bytes in an order it can keep up with, which is the subject of [the decode roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops).

Hierarchical layouts also describe formats that are not merely tiles. The NVFP4 weights in the expert problems pack two 4-bit codes per byte and share one FP8 scale across every 16 elements. A row of 8,192 elements is therefore a `(16, 512)` shape: digit 0 picks the element in a block, digit 1 picks the block. The same split indexes both buffers: 4,096 bytes of codes and 512 bytes of scales per row. Get that split wrong by one and the kernel still runs, at full speed, producing noise.

## 3. Swap-AB is a stride swap

Here is where layouts stop being bookkeeping. Hopper's warpgroup matrix multiply, `wgmma`, has a fixed M dimension of 64 rows. N comes in steps of 8 up to 256, and K is 16 for BF16 ([PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)). The natural mapping for $C = xW^\top$ puts tokens on M. At one token per step (`m = 1` in the challenge's decode shapes), 63 of the 64 rows are padding.

Transpose the problem instead: $C^\top = Wx^\top$. Now the 2,304 outputs fill the M dimension, 36 full tiles of 64, and the single token sits in an N tile of width 8.

![At one token per step, putting tokens on the M axis uses 1 of 64 rows while swapping them onto the N axis uses 1 of 8 columns](/imgs/blogs/cute-layouts-the-mental-model-3.webp)

The bars show how many slots are computed per useful one: 64 on the M axis, 8 swapped onto N (useful fractions 1.6% and 12.5%). Nothing moved in memory to get there. The output buffer viewed as `(m, n):(n_out, 1)` is the same buffer viewed as `(n, m):(1, n_out)`, and the weight and input swap roles by swapping which tensor feeds operand A.

Should you care, given that decode is bandwidth-bound? Run the arithmetic. At `m = 1` the useful work is 1 FLOP per byte. Padding by 64× raises the executed work to 64 FLOP per byte, and padding by 8× to 8. Both sit under H200's ridge of $989 / 4.8 = 206$ FLOP per byte, so on paper neither is compute-bound. But the padded version needs $37.7 \text{ MFLOP} \times 64 = 2.4$ GFLOP, which is 2.4 µs even at the full 989 TFLOP/s, against a 7.86 µs memory floor. A small tile never reaches peak, so that margin is thinner than it looks. The swapped version needs 0.3 µs.

The serving-track winner did exactly this for its small-M GEMV, described in [the winning build teardown](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build), and [the CuTe DSL GEMM post](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) builds the unswapped version step by step.

## 4. Partitioning: threads are just another layout

The second operation that looks like magic is `partition`. In raw CUDA you write index math from `threadIdx` in every loop. In CuTe you describe, once, which elements each thread owns, and that description is a layout too: a map from `(thread, value)` to an element.

For the Hopper accumulator the hardware fixes it. A warpgroup is 128 threads, four warps. In [CuTe's MMA document](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/0t_mma_atom.md) the 64×8 FP16 core is

`CLayout = ((4, 8, 4), (2, 2)) : ((128, 1, 16), (64, 8))`

with the 64×8 block numbered column-major, offset = `m + 64n`. Left of the colon, the first group is the thread (four column pairs, eight lanes down, four warps) and the second is the four values each thread holds. A stride of 128 means "two columns over", 16 means "16 rows down", 64 means "next column", 8 means "8 rows down".

![The 64 by 8 accumulator block split among the 128 threads of a warpgroup, with each thread holding a two by two pattern of values eight rows apart](/imgs/blogs/cute-layouts-the-mental-model-4.webp)

Look at thread 0 in the figure: it holds rows 0 and 8 of columns 0 and 1, not a contiguous 2×2 block. Evaluating the layout confirms it:

```
bijection onto 512 slots: True
thread 0 [(0, 0), (0, 1), (8, 0), (8, 1)]
thread 1 [(0, 2), (0, 3), (8, 2), (8, 3)]
thread 4 [(1, 0), (1, 1), (9, 0), (9, 1)]
thread 32 [(16, 0), (16, 1), (24, 0), (24, 1)]
```

128 threads × 4 values covers all 512 slots exactly once. Each warp owns 16 consecutive rows, which is why thread 32, the first lane of warp 1, starts at row 16.

This matters the moment you do anything to the accumulator: a bias, a block scale, a SwiGLU gate, an epilogue that stores it. With raw intrinsics you must hard-code that scattered pattern. With CuTe you call `thr_mma.partition_C(gC)` and `make_fragment_C`, and the register tensor `tCrC(i, j)` lines up element for element with the global memory view `tCgC(i, j)`. The epilogue becomes a plain loop, and it stays correct if the tile's N changes from 8 to 256.

The A and B operands are different on Hopper. `wgmma` reads them straight from shared memory through a descriptor, so no thread "owns" any element of them. CuTe's document writes that as a layout with thread stride 0: every thread sees the whole tile. The consequence is that shared memory must be laid out in one of the few orders the descriptor accepts, and that brings us to swizzles.

## 5. Swizzles: one XOR against bank conflicts

Shared memory on an SM is split into 32 banks, each 4 bytes wide ([CUDA best practices guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)), so one 128-byte line spans every bank once. Put a K-major BF16 tile there with 128-byte rows, and read one 16-byte chunk position down 8 rows. Chunk position 0 lives in banks 0 to 3 in every row. Eight accesses pile onto the same four banks while 28 sit idle.

A swizzle fixes this by permuting chunks within each row, differently per row. CuTe defines `Swizzle<BBits, MBase, SShift>` as a function on the address: take `BBits` bits starting at bit `MBase + SShift`, shift them down by `SShift`, and XOR them in ([swizzle.hpp](https://github.com/NVIDIA/cutlass/blob/main/include/cute/swizzle.hpp)). For the 128-byte swizzle, `Swizzle<3,4,3>`:

- bits 0 to 3 of the byte address are the offset within a 16-byte chunk, left alone;
- bits 4 to 6 are the chunk number within the row;
- bits 7 to 9 are the row number modulo 8;
- the new chunk bits are `chunk XOR row`.

![Eight by eight grid of 16-byte chunks before and after the swizzle, showing logical chunk zero moving from one column to a diagonal](/imgs/blogs/cute-layouts-the-mental-model-5.webp)

Follow the highlighted logical chunk 0. Unswizzled it is a vertical stripe. Swizzled it is a diagonal, one bank group per row. The script checks both claims and that no two addresses collide:

```python
def swizzle(addr):                      # address bits 4-6 ^= bits 7-9
    return addr ^ ((addr & (0b111 << 7)) >> 3)

def banks(addr):                        # 16 bytes = four consecutive banks
    return {(addr // 4 + i) % 32 for i in range(4)}

for name, f in (("plain", lambda a: a), ("swizzled", swizzle)):
    hit = set()
    for row in range(8):
        hit |= banks(f(row * 128))
    print(name, "column 0 touches", len(hit), "banks")
print("row 3 chunk order:", [swizzle(3 * 128 + c * 16) % 128 // 16 for c in range(8)])
print("one-to-one:", sorted(map(swizzle, range(1024))) == list(range(1024)))
```

```
plain column 0 touches 4 banks
swizzled column 0 touches 32 banks
row 3 chunk order: [3, 2, 1, 0, 7, 6, 5, 4]
one-to-one: True
```

In CuTe the swizzle is composed onto the layout, so `Layout_K_SW128_Atom<T>` is literally `Swizzle<3,4,3>` applied over a `(8 rows, 1024 bits)` atom ([trait definition](https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm90_gmma.hpp)). `tile_to_shape` repeats the atom until it covers your `(BLK_M, BLK_K, PIPE)` buffer. You keep indexing `sA(m, k, p)` as if nothing happened.

Two traps follow from the XOR being on the address. First, the shared memory buffer has to be aligned to the swizzle period (1,024 bytes for this one), or the address bits no longer mean row and chunk. Second, both sides must agree: the TMA descriptor that writes the tile and the `wgmma` descriptor that reads it have to name the same swizzle mode. Do not count on a mismatch crashing. Expect wrong numbers, which the judge's reference check reports as a relative error with no hint of the cause.

## 6. Reading CUTLASS 3 code

Now the real thing. These lines are from NVIDIA's own tutorial, [`wgmma_sm90.cu`](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/hopper/wgmma_sm90.cu) (BSD-3), with its comments:

```cpp
auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);              // (m,n,k)
Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});  // (BLK_M,BLK_K,k)
Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X,_1,_1>{});  // (BLK_N,BLK_K,k)
Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});  // (BLK_M,BLK_N)
```

`local_tile` is section 2's divide, followed by picking the tile this thread block owns. `Step` with an `X` marks the mode that a given matrix does not have (A has no N). The `_` in the coordinate keeps a mode free, so `gA` has a trailing mode that walks the K tiles.

```cpp
Tensor tCsA = thr_mma.partition_A(sA);        // (MMA,MMA_M,MMA_K,PIPE)
Tensor tCsB = thr_mma.partition_B(sB);        // (MMA,MMA_N,MMA_K,PIPE)
Tensor tCgC = thr_mma.partition_C(gC);        // (MMA,MMA_M,MMA_N)
Tensor tCrA = thr_mma.make_fragment_A(tCsA);  // (MMA,MMA_M,MMA_K,PIPE)
```

Every name follows one scheme, and it is the single most useful thing to memorize.

![Anatomy of the CUTLASS tensor name tCrA and the chain of views of operand A, from global memory to the whole shared-memory tile that wgmma reads through descriptors](/imgs/blogs/cute-layouts-the-mental-model-6.webp)

Read `tCrA` as: the **t**hread's view (for `wgmma`, a set of shared-memory descriptors covering the whole tile rather than a private slice), partitioned the way **C** (the compute instruction) wants it, held in **r**egister fragments, of operand **A**. For a copy, `tAgA` is the thread's piece for the **A** copy, still in **g**lobal memory, and `tAsA` is the same elements in **s**hared memory. A copy is then `copy(copy_a, tAgA(_,_,_,k), tAsA(_,_,_,p))`: two tensors with congruent shapes and unrelated strides.

| You see | It means | What to check |
| --- | --- | --- |
| `(_2,_4):(_1,_2)` | shape, then stride | does stride × shape skip or overlap? |
| `local_tile(m, tiler, coord)` | divide, then select | which mode is left for the loop |
| `tile_to_shape(Atom{}, shape)` | repeat a hardware atom | K-major or MN-major, which swizzle |
| `partition_S` / `partition_D` | copy source and destination per thread | both use the same copy object |
| `partition_A/B/C` | the instruction's view per thread | MMA_M, MMA_N, MMA_K sizes agree |
| `make_fragment_A/B/C` | register storage with that shape | C fragments are what the epilogue edits |
| `coalesce(x)` | merge modes, same function | often only simplifies printing |

A practical habit: when a shape confuses you, call `print(layout)` or `print_latex` on the host. Layout construction is host code as well as device code, so you can print a tile's layout from a small host program before any kernel launches.

One warning about that tutorial: it fills shared memory with `cp.async`, not TMA, and it sets up separate swizzled shared memory atoms for the MN-major and K-major cases. The [TMA and warp specialization post](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines) covers the version you would ship.

## When to reach for CuTe layouts, and when not to

Reach for them when you write your own Hopper pipeline: a tile shape, a swizzled buffer, a fused epilogue that must address scattered accumulators. The layout algebra removes exactly the index math where silent bugs live.

Skip them when a higher level tool already expresses what you need. Triton and TileLang generate these layouts for you, and [the comparison post](/blog/machine-learning/gpu-kernel-engineering/triton-tilelang-cuda-on-hopper-when-each-wins) covers where each runs out. And a correct layout is not a fast one: whether your swizzle and pipeline actually deliver is a question for [an Nsight Compute profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile), not for the types.

Two failure patterns are worth carrying with you.

**The transposed descriptor.** K-major and MN-major atoms have mirrored shapes, `(8, 1024 bits)` against `(1024 bits, 8)`. Pick the wrong one and the types may still check while the multiply reads the tile sideways. Test first with an input whose rows are all distinct.

**The padding you did not see.** A tile of `(64, 128, 16)` accepts `m = 1` without complaint. Nothing in the layout code tells you that 63 rows are dead. Write the useful fraction next to every tile shape you choose.

## On the board

**Problems:** `muse_bf16_proj` most directly (tiling `[2304, 8192]` and friends, swap-AB at small m), and every NVFP4 problem (`muse_moe_w4a16`, `muse_decode_layer`, `muse_prefill_layer`) for block-scaled layouts and accumulator-side epilogues.

**Lever:** no speedup by itself. It lets you write the kernel that reaches the floor: full tensor core tiles instead of padded ones, conflict-free shared memory, fused epilogues.

**Rule fence:** weights may be repacked and reordered in `prepare()`, including into whatever tiled layout suits your kernel, but NVFP4 stays NVFP4 and BF16 stays BF16 or losslessly smaller. A layout is allowed to move values, never to change them. Kernels must be CUDA-graph capturable, so branch on shapes, never on data. CuTe DSL and CUTLASS were both available in the challenge's `lmsysorg/sglang:dev-muse-spark-open` image.
