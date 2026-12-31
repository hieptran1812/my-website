---
title: "CuTe DSL: building a Hopper GEMM in Python, one step at a time"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How to assemble a TMA plus WGMMA GEMM in CuTe DSL inside one Open Kernel Challenge submission file, and why one token breaks the textbook tiling."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "cute-dsl", "cutlass", "hopper", "wgmma", "tma", "gemm", "h200"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 11
---

The dense projections of Muse Spark Open are the plainest problem in the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded): compute `x @ W.T` in BF16, faster than SGLang's cuBLAS call, on one H200. That makes it the best place to learn CuTe DSL, the Python front end of CUTLASS, which lets you write a Hopper kernel with the same parts a C++ CUTLASS kernel uses and compile it from inside the submission file.

The challenge closed on 2026-11-19, so this is a study of a finished competition. It is also a build log without a build machine: I have no Hopper GPU here, so every kernel listing below is **illustrative and has not been run**. API names are checked against CUTLASS's `main` branch as of 2026-12-30, mainly its [`dense_gemm.py` Hopper example](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm.py). The CuTe DSL version inside the challenge image can be older.

![One CTA of the GEMM: TMA copies K tiles of x and W into a ring of shared memory stages, WGMMA accumulates in registers, and a TMA store writes the result](/imgs/blogs/cute-dsl-a-hopper-gemm-in-python-1.webp)

The figure is the whole mental model. Bytes move by TMA (the Tensor Memory Accelerator, a copy engine that fills shared memory without occupying your threads). Math runs in WGMMA (warpgroup matrix multiply-accumulate, an asynchronous instruction issued by 128 threads together). The accumulator stays in registers until the last K tile. If those three pieces are new, read [Hopper SM90 for kernel writers](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) first.

## 1. The job, with its numbers

The task file for `muse_bf16_proj` gives the contract. `x` is `[m, k]` BF16, the weight is `[n, k]`, the output is `[m, n]`. The router is the exception: its weight is FP32 and so is its output. Errors are relative L2 against FP64: at most 1% for the BF16 layers, 0.01% for the router.

| Layer | n | k | Weight dtype | Bytes floor at one token |
|---|---|---|---|---|
| qkv_gate | 2,304 | 8,192 | BF16 | 7.9 µs |
| o | 8,192 | 1,024 | BF16 | 3.5 µs |
| pooler | 4,096 | 8,192 | BF16 | 14.0 µs |
| unpooler | 1,024 (up to 8 tokens), else 8,192 | 4,096 | BF16 | 1.7 µs, 14.0 µs above 8 |
| router | 256 | 8,192 | FP32 | 1.8 µs |

The floor is weight bytes over the 4.8 TB/s of the [H200](https://www.nvidia.com/en-us/data-center/h200/): for qkv_gate, $2304 \times 8192 \times 2 = 37.7$ MB, which is 7.9 µs. The scored token counts are 1, 16 and 32 for decode and 8, 128 and 256 for verify blocks, and the floor barely moves across them, because the weight is read once however many rows multiply it. The full reasoning is in [the roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops).

So a winning kernel is a weight streaming kernel. Keep that in mind, because the textbook GEMM is designed to keep the math units busy, not the memory bus.

## 2. One file: compile in prepare, launch in kernel_fn

A submission is a single Python file. `prepare(weights)` runs once, untimed, with up to 300 s. `kernel_fn(data, state)` is the timed call, captured as a CUDA graph and replayed. Compilation counts against the run's time limit, not the score.

![The submission file as a timeline: an untimed prepare that repacks and compiles once, an untimed capture of kernel_fn once per shape, then a timed region that only replays the CUDA graph](/imgs/blogs/cute-dsl-a-hopper-gemm-in-python-6.webp)

That split maps onto CuTe DSL's explicit compile step. `@cute.jit` marks a host function, `@cute.kernel` marks a device function, and `cute.compile(fn, *args)` returns a callable executor. The CUTLASS docs note that `cute.compile` bypasses the DSL's own cache and recommend holding on to the executor yourself for the lowest launch latency. Here is the wrapper around the `gemm` object we build below.

```python
# Illustrative, not run. The first line of a real file is the okc problem tag.
import torch
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda

def as_cute(t):
    # [rows, cols] row-major torch tensor seen as (rows, cols, batch=1),
    # with the stride left dynamic so one binary serves every shape
    return from_dlpack(t.unsqueeze(2), assumed_align=16).mark_layout_dynamic(leading_dim=1)

def prepare(weights):
    W = {name: w.contiguous() for name, w in weights.items() if name != "router"}
    # router (FP32 hi + lo) gets its own executor, omitted here
    gemm = HopperProjection(tile_mn=(64, 256))           # section 3 onward
    x = torch.zeros(1, 8192, dtype=torch.bfloat16, device="cuda")
    c = torch.empty(1, 2304, dtype=torch.bfloat16, device="cuda")
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    run = cute.compile(gemm, as_cute(x), as_cute(W["qkv_gate"]), as_cute(c), stream)
    return {"W": W, "run": run}

def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    W = state["W"][cfg["layer"]][: cfg["n"]]
    out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    state["run"](as_cute(x), as_cute(W), as_cute(out), stream)
    return out
```

Three details matter. The stream must be PyTorch's current stream, or the launch lands outside the graph being captured. `mark_layout_dynamic` turns shapes and strides into runtime values, so the same executor handles every `m`, `n` and `k` of the four BF16 layers; only dtype, tile and cluster shape are baked in. And the router needs a second compile, because its operand handling differs (section 6).

Note that the file contains no `torch.cuda.synchronize()` and no branch on a tensor value. The task file bans both inside `kernel_fn`. It also rejects submissions that start processes or edit loaded modules, so a check run was the way to confirm that the JIT in the image passed the gate.

## 3. Step one: tensors, tiles and the grid

The C++ reflex is to write index arithmetic. The CuTe way is to describe each matrix as a layout and then slice it, which [the CuTe layouts post](/blog/machine-learning/gpu-kernel-engineering/cute-layouts-the-mental-model) covers. The kernel follows CUTLASS's convention: A is `[m, k]`, B is `[n, k]`, C is `[m, n]`. Our problem is already in that shape, since `x @ W.T` contracts over the last axis of both.

A CTA (thread block) owns one `(64, 256)` block of the output and walks all of K in tiles of 64. One bf16 WGMMA instruction covers K = 16, and the example packs four of them per tile.

```python
# Illustrative, not run. Device side, inside @cute.kernel.
pid_m, pid_n, _ = cute.arch.block_idx()
coord = (pid_m, pid_n, None, 0)
tile = (64, 256, 64)

gA = cute.local_tile(mA, tile, coord, proj=(1, None, 1))   # (64, RestK) of x
gB = cute.local_tile(mB, tile, coord, proj=(None, 1, 1))   # (256, RestK) of W
gC = cute.local_tile(mC, tile, coord, proj=(1, 1, None))   # (64, 256) of out
```

`proj` says which of the (M, N, K) tile coordinates each operand sees; `None` in K leaves a dimension of K tiles to loop over. The host computes the grid by dividing C into tiles with `cute.zipped_divide` and `cute.ceil_div`, so the CTA count is $\lceil m/64 \rceil \times \lceil n/256 \rceil$.

That formula is where the challenge bites. At one token the first factor is 1.

![Three grids of 132 SMs showing how many CTAs a 64 by 256 tiling creates at one token: 1 for the router, 9 for qkv_gate, 32 for o](/imgs/blogs/cute-dsl-a-hopper-gemm-in-python-2.webp)

qkv_gate gets 9 CTAs, so 9 of 132 SMs must pull 37.7 MB. The router gets 1. The textbook tiling is built for square-ish matrices where thousands of tiles cover the chip many times over. Section 6 fixes this; first finish the kernel.

## 4. Step two: TMA loads into a ring

TMA copies are described once on the host and issued by a single thread on the device. `make_tiled_tma_atom` takes the global tensor and the shared memory tile, and produces an atom (the descriptor) plus a tensor view in TMA coordinates.

```python
# Illustrative, not run. Host side.
a_smem = sm90_utils.make_smem_layout_a(a_major, tile, cutlass.BFloat16, stages)
tma_a, tens_a = cute.nvgpu.cpasync.make_tiled_tma_atom(
    cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
    mA, cute.slice_(a_smem, (None, None, 0)), (64, 64),
)
```

`sm90_utils` is `cutlass.utils.hopper_helpers`, and `a_major` comes from `utils.LayoutEnum.from_tensor`. B is the same call with the `(256, 64)` tile. On the device, `tma_partition` splits the shared memory and global views so that each copy is one indexed line.

Out-of-bounds handling comes with it. When `m = 1` the A tile is 64 rows tall but the tensor has one. The TMA unit zero fills the missing elements on load and drops them on store, so the tail needs no special code. It does cost math on 63 rows of zeros, which section 6 prices.

The A and B buffers form a multi-stage ring guarded by `mbarrier` objects. `pipeline.PipelineTmaAsync` wraps them: `producer_acquire` waits for a free stage and arms its barrier with the expected byte count, `cute.copy(..., tma_bar_ptr=...)` fires the TMA, and the consumer waits on the same barrier.

The stage count is a memory budget. The example divides the 227 KB of shared memory a Hopper block can claim, minus 1 KB for barriers, by the bytes of one A plus B tile:

| Tile (M, N, K) | Bytes per stage | Stages |
|---|---|---|
| (64, 256, 64) | 40 KB | 5 |
| (128, 256, 64) | 48 KB | 4 |
| (64, 64, 64) | 16 KB | 14 |

At 5 stages and 9 CTAs the chip has at most $9 \times 5 \times 40 = 1{,}800$ KB in flight. More stages help only until the loads in flight cover memory latency; past that the CTA count is the limit, not the depth.

## 5. Step three and four: the WGMMA loop and the epilogue

The tiled MMA object decides which instruction runs and how 128 threads share it. The helper `make_trivial_tiled_mma` picks the BF16 op from the dtypes and leading dimensions. One warning from reading the example: its class only checks that A and B are both 16 bit, but the script's `is_valid_dtypes` list names FP16, FP8 and 8-bit integers, not BF16. Drop the script, keep the class.

![Three frames of the shared memory ring: prefetch fills every stage, steady state multiplies one stage while another refills, and the tail drains](/imgs/blogs/cute-dsl-a-hopper-gemm-in-python-4.webp)

The producer and the consumers are different warps of the same CTA, the pattern in [warp specialization](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines). Warp 0 is the only one issuing TMA; all four warps issue WGMMA.

```python
# Illustrative, not run. Mainloop, abridged from the CUTLASS Hopper example.
thr_mma = tiled_mma.get_slice(warp_group_layout(warp_group_idx))
tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA))   # smem descriptors
tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB))
acc = cute.make_rmem_tensor(thr_mma.partition_C(gC).shape, cutlass.Float32)
tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)  # first MMA overwrites

for k_tile in cutlass.range(k_tile_cnt):
    pipe.consumer_wait(read_state)                 # TMA for this stage landed
    cute.nvgpu.warpgroup.fence()
    for kb in cutlass.range(4, unroll_full=True):  # 4 x K16 = one K64 tile
        c = (None, None, kb, read_state.index)
        cute.gemm(tiled_mma, acc, tCrA[c], tCrB[c], acc)
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
    cute.nvgpu.warpgroup.commit_group()
    cute.nvgpu.warpgroup.wait_group(1)             # previous group is done
    if k_tile > 0:
        pipe.consumer_release(release_state)       # its stage is free again
        release_state.advance()
    read_state.advance()
    if warp_idx == 0 and write_state.count < k_tile_cnt:
        load_next_stage(write_state)               # acquire, copy A and B, advance

cute.nvgpu.warpgroup.wait_group(0)
```

The one ordering rule to internalise: WGMMA returns before it has read shared memory. `wait_group(1)` says at most one issued group may still be pending, so the stage from the previous iteration is safe to hand back while the current one is still being read. Release the current stage instead and the producer overwrites data the MMA has not consumed, which shows up as an intermittent wrong answer, not a crash. The real example unrolls a prologue iteration so that the first release needs no `if`; do that too once the kernel is correct.

The epilogue converts the FP32 accumulator to BF16, moves it from registers to shared memory with `stmatrix`, and TMA stores it. In CuTe that is a register-to-shared tiled copy built with `sm90_get_smem_store_op`, `cute.nvgpu.warp.StMatrix8x8x16bOp` and `make_tiled_copy_S`, then `acc_vec.to(cutlass.BFloat16)` per subtile, an `async.shared` proxy fence, a thread sync, and the store. It reuses the A buffer for output staging, so a `sync_threads` must precede it. Copy this part from the example and do not improvise: the fence and the two barriers around the store are what make the bytes visible to the copy engine.

## 6. Step five: the skinny case is the real kernel

Everything so far is a correct GEMM, and at one token it is slow. Price one CTA. It multiplies a padded 64 rows by 256 columns by 8,192: $2 \times 64 \times 256 \times 8192 = 268$ MFLOP. One SM's share of 989 TFLOPS is 7.5 TFLOPS, so that is 35.8 µs, against a 7.9 µs byte floor. I computed the other layers with the same formula.

![Bars comparing the byte floor with the padded math time per CTA for each layer: padding makes math the slower side everywhere](/imgs/blogs/cute-dsl-a-hopper-gemm-in-python-3.webp)

The router is the worst: one CTA, two BF16 passes over its hi and lo weight halves, 71.7 µs against 1.8 µs. These are lower bounds for this tiling at peak rate, not measurements.

**Swap the operands.** The WGMMA instruction requires M = 64 but takes N anywhere from 8 to 256 in steps of 8. Put 64 weight rows in M and the tokens in N, padded to 16. The call becomes `gemm(W, x, out)` with `out` seen as `[n, m]`, contiguous along `n`. qkv_gate now has $2304/64 = 36$ CTAs, and each does $2 \times 64 \times 16 \times 8192$ operations, about 2.2 µs at peak.

![The padded tile with tokens in M next to the swapped tile with weights in M: the swap shrinks the padded work 16-fold and creates four times more CTAs](/imgs/blogs/cute-dsl-a-hopper-gemm-in-python-5.webp)

Two things in the stock class block this. It asserts that tile N is 64, 128 or 256, and it is written for the output layout of the unswapped case. Relax the assert to the instruction's real range and check the store path for an m-major C, which the helpers support through `is_m_major_c()`. The [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) uses the same swap, weights in M and tokens in N, in its dequantizing expert kernel.

36 CTAs is still only 36 of 132 SMs. The next lever is **split-K**: give each CTA a quarter of K (2,048 wide), so qkv_gate has 144 CTAs, then add the partial FP32 results. The adding costs a second kernel or an atomic pass, so it pays only where the CTA count is the bottleneck: the router and the 1,024-row unpooler slice before anything else. With larger `m` the problem fades. At 256 tokens the M direction alone has 4 tiles, so keep the stock orientation there and branch on shape, which the rules allow.

The router also has a neat property in this design. SGLang splits its FP32 weight into BF16 `hi` and `lo` and runs two GEMMs. Inside one CTA both are the same loop: accumulate `x @ hi` and then `x @ lo` into one FP32 accumulator without resetting it. The task file says the split passes the 0.01% bound and that BF16 weights alone do not, and it also says the one-hot test rows must be within 0.1%.

## The failures you meet on the way

| Symptom | Usual cause | Check |
|---|---|---|
| Wrong values, different each run | Stage released before `wait_group` covers it | Set the stage count to 1 and compare |
| Correct at m = 64, wrong at m = 1 | Contiguous dimension or alignment assumption | BF16 contiguous dim must be a multiple of 8 |
| Hangs | Barrier expects more bytes than TMA sends | `tx_count` must equal A plus B bytes per stage |
| Correct eagerly, slow under graph | Tuned on eager calls | Time graph replays, as the task file advises |
| Recompiles on every call | Shapes are static in the layout | `mark_layout_dynamic` |

Whether CuTe DSL is the right tool at all depends on how much of this control you need, which [the Triton, TileLang and CUDA comparison](/blog/machine-learning/gpu-kernel-engineering/triton-tilelang-cuda-on-hopper-when-each-wins) weighs. After the kernel runs, [the Nsight profile checklist](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile) tells you whether the SMs or the bus is idle.

## On the board

- **Problem:** `muse_bf16_proj` (SGLang 4,830.8 µs per decode step against a floor near 2,391 µs, per [the layer breakdown](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go)). The same skeleton is the base of the dense parts of the two layer problems.
- **Lever:** own the tiling. At one token the stock tiling makes only 1 to 32 CTAs. Swap-AB and split-K raise that so the whole chip can stream weights.
- **Rule fence:** BF16 weights and activations stay BF16; the router's FP32 weights may only become a hi plus lo pair with FP32 accumulation. No host sync, no branching on values, nothing derived from `data` cached between calls, and compile time sits inside the 10 minute run limit.
