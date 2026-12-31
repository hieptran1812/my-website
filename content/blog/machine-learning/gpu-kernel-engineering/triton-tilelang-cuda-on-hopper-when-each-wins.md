---
title: "Triton, TileLang or CUDA on Hopper: When Each Wins"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "The same GPU kernel in three tools: what Triton, TileLang and hand CUDA or CuTe DSL let you control on Hopper, how load_inline works, and which to reach for on each Open Kernel Challenge problem."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "triton", "tilelang", "cuda", "cute-dsl", "hopper", "load-inline", "warp-specialization", "h200"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 12
---

The Open Kernel Challenge let you write a kernel in almost anything. A submission was one Python file, and the judge's image already held Triton, TileLang, CuTe DSL, CUTLASS, DeepGEMM, FlashInfer and a C++ toolchain that `load_inline` could call. The competition is over (the kernel track closed on November 4, 2026 and the serving track on November 19), but the question it forced is permanent: when you sit down to speed up a kernel on an H200, which language should you type?

The usual answer is a ranking, with Triton for convenience, CUDA for speed and TileLang somewhere in between. That ranking hides the useful part. All three can reach the tensor cores, and what differs is **which decisions the compiler keeps for itself**.

![A matrix of five Hopper features against Triton, TileLang and CUDA or CuTe DSL, showing who decides each one](/imgs/blogs/triton-tilelang-cuda-on-hopper-when-each-wins-1.webp)

The diagram above is the mental model: read each row as a piece of the Hopper machine and move right to own more of it. A tool wins when the row that limits your kernel is one it lets you write. It loses when you have to fight the compiler for that row, or when you spend a week writing rows that were never the bottleneck.

This post writes the same kernel in the three tools, shows what each one exposes, walks through `load_inline`, and ends with a decision table for the five kernel problems. No Hopper GPU was available while writing it, so **every GPU snippet is illustrative and has not been compiled or run**. API names were checked against the projects' sources and documentation in December 2026.

## Why the tool question is different here

| Assumption | Naive view | What Hopper does to it |
| --- | --- | --- |
| Higher level means slower | Triton loses to CUDA by construction | For a plain tiled loop, all three can end at the same `wgmma` instructions |
| CUDA means full control, so start there | Hand code is always the ceiling | Hopper's asynchronous machinery takes real work to write correctly before it runs fast |
| Pick one tool per project | A codebase has a language | The serving build that won chose per kernel |
| The image version is a detail | APIs are stable | Warp specialization flags and caching behavior moved between releases |

The hardware itself (warpgroup MMA, the Tensor Memory Accelerator, thread-block clusters) is covered in [Hopper for kernel writers](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters). Here we only ask who gets to drive it.

## 1. The same GEMM, three times

The test kernel is `C = A @ B` in BF16 with FP32 accumulation, one tile of 128 by 256 outputs, walking K in blocks of 64.

### Triton: you write the tile, the compiler writes the threads

```python
# Illustrative. Not compiled or run.
import torch
import triton
import triton.language as tl

@triton.jit
def gemm(a, b, c, M, N, K,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BK), warp_specialize=True):
        x = tl.load(a + rm[:, None] * K + (k * BK + rk)[None, :],
                    mask=(rm[:, None] < M) & ((k * BK + rk)[None, :] < K), other=0.0)
        w = tl.load(b + (k * BK + rk)[:, None] * N + rn[None, :],
                    mask=((k * BK + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(x, w, acc)
    tl.store(c + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16),
             mask=(rm[:, None] < M) & (rn[None, :] < N))

def run(a, b):
    M, K, N = a.shape[0], a.shape[1], b.shape[1]
    c = torch.empty((M, N), dtype=a.dtype, device=a.device)
    grid = (triton.cdiv(M, 128), triton.cdiv(N, 256))
    gemm[grid](a, b, c, M, N, K, BM=128, BN=256, BK=64, num_warps=8, num_stages=3)
    return c
```

There are no threads, no shared-memory allocation and no barrier. You describe one tile, and the compiler decides how 256 threads share it, where the buffers live and how loads overlap. The [Triton for inference post](/blog/machine-learning/inference-engineering/triton-for-inference-kernels-and-when-to-stop-writing-cuda) takes this model much further.

### TileLang: you write the dataflow, with the memory spaces named

```python
# Illustrative, after TileLang's GEMM example. Not compiled or run here.
import tilelang
import tilelang.language as T

@tilelang.jit
def gemm(A, B, BM=128, BN=256, BK=64):
    M, N, K = T.const("M, N, K")
    A: T.Tensor((M, K), T.bfloat16)
    B: T.Tensor((K, N), T.bfloat16)
    C = T.empty((M, N), T.bfloat16)
    with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
        a_s = T.alloc_shared((BM, BK), T.bfloat16)
        b_s = T.alloc_shared((BK, BN), T.bfloat16)
        acc = T.alloc_fragment((BM, BN), T.float32)
        T.clear(acc)
        for k in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
            T.copy(A[by * BM, k * BK], a_s)
            T.copy(B[k * BK, bx * BN], b_s)
            T.gemm(a_s, b_s, acc)
        T.copy(acc, C[by * BM, bx * BN])
    return C
```

The structure matches, but the memory hierarchy is now in your hands: which buffers sit in shared memory, which in registers, how many threads, how deep the pipeline. `T.copy` and `T.gemm` are tile operations that the backend lowers for the target. When you need to know what it emitted, the compiled kernel returns its source through `get_kernel_source()`.

### CUDA and CuTe DSL: you write the schedule

The hand version is too long to print, so here is its skeleton. You allocate shared memory with a swizzled layout, build a TMA descriptor per operand, set up mbarriers, issue `cp.async.bulk`, fence, issue `wgmma.mma_async`, commit, wait, then run an epilogue that stores through TMA. CuTe DSL expresses the same steps in Python: the [WGMMA guide](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/guides/mma/wgmma_programming.html) uses `make_tiled_mma`, `tma_partition`, `copy`, and `warpgroup.fence`, `commit_group` and `wait_group`. [A Hopper GEMM in CuTe DSL](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) builds it line by line, and [CuTe layouts](/blog/machine-learning/gpu-kernel-engineering/cute-layouts-the-mental-model) explains the algebra underneath.

## 2. What each tool exposes

**Senior rule of thumb: name the hardware resource that limits the kernel before you pick the language.** If you cannot, write the Triton version first and profile it with the [Nsight checklist](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile).

### TMA

TMA is a copy engine that moves whole tiles from global to shared memory while the warps do something else. It reaches you differently in each tool.

In Triton it is a descriptor object: `tl.make_tensor_descriptor(base, shape, strides, block_shape)` returns something with `.load` and `.store`. The docstring states two constraints that bite: the base pointer must be 16-byte aligned, and leading strides must be multiples of 16 bytes. Triton 3.9 also fixed wrong results when per-stage TMA buffers were not 128-byte aligned, a reason to check your version before trusting an unusual block shape.

In TileLang, `T.copy` from a global tensor to a shared buffer can lower to TMA without you asking, and `T.tma_copy` with a barrier makes it explicit. Per the project's release notes, TMA with swizzled layouts landed in June 2026 and `T.copy_cluster` for multicast in May 2026, both before the 0.1.12 release of July 8 that SGLang pinned.

In CUDA you issue `cp.async.bulk.tensor` or use the CuTe descriptor, and you own the barrier's expected byte count. A wrong count usually shows up as a hang.

### Warp specialization

In a uniform kernel every warp runs the same instruction stream, so issuing the next load waits its turn behind the math. Warp specialization gives loading its own warps.

![Schematic lanes: uniform warps alternate load and MMA with gaps, specialized producer and consumer warps overlap them](/imgs/blogs/triton-tilelang-cuda-on-hopper-when-each-wins-2.webp)

The lanes are schematic, not measured. The thing to notice is the bottom panel: the producer is one tile ahead, so the consumer never waits for a load it could have had already. [Warp specialization pipelines](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines) covers the barrier ring that makes this safe.

**Triton** asks you to mark the loop with `warp_specialize=True`. The compiler splits memory, MMA and vector work into partitions, and since 3.5 the feature needs at least 4 warps. Two warnings. First, the [2025 PyTorch write-up](https://pytorch.org/blog/warp-specialization/) enabled it with `num_consumer_groups` and `num_buffers_warp_spec` configs, and the current autotuner `Config` signature has neither. Old snippets will mislead you. Second, the docstring of `tl.range` on the main branch still says the option is supported only on Blackwell and only for simple matmul loops, while the 3.8 release notes list Hopper `wgmma` synchronization fixes inside warp-specialized regions. Do not assume it took effect on SM90. Dump the generated PTX and look for the producer branch.

**TileLang** lets you assign roles yourself. The repository's warp specialization example, present in v0.1.12, has this core:

```python
# Fragment of TileLang's example_warp_specialize_gemm_copy_1_gemm_0.py pattern.
for ko in T.Pipelined(T.ceildiv(K, BK), num_stages=2):
    with T.ws(1):   # producer warp group
        T.barrier_wait(compute_is_done, (ko + 1) % 2)
        T.tma_copy(A[by * BM, ko * BK], a_s, barrier=data_is_ready)
        T.tma_copy(B[ko * BK, bx * BN], b_s, barrier=data_is_ready)
        T.barrier_arrive(data_is_ready)
    with T.ws(0):   # consumer warp group
        T.barrier_wait(data_is_ready, ko % 2)
        T.gemm(a_s, b_s, acc)
        T.barrier_arrive(compute_is_done)
```

It also specializes automatically for some pipelines, and `tl.disable_warp_specialized` turns that off so you can measure what it bought.

**CUDA** is a branch on `threadIdx.x / 32`. Any role split is possible, including ones no pass would find, such as a single producer warp, eight consumers and three epilogue warps.

### Layouts and the shared-memory budget

Shared memory is where the tools separate most. Hopper allows [227 KB per thread block](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html), and pipelining multiplies your buffers: each stage needs its own copy of the tiles. This arithmetic is plain Python, and the output below is its real output under `python3 -I`:

```python
BM, BN, BK, BYTES = 128, 256, 64, 2
LIMIT = 227 * 1024                      # Hopper: 227 KB per thread block

stage = BM * BK * BYTES + BK * BN * BYTES
for stages in (2, 3, 4, 5):
    used = stages * stage
    verdict = "fits" if used <= LIMIT else "over the limit"
    print(f"num_stages={stages}: {used // 1024:3d} KiB  ({100 * used / LIMIT:5.1f}%)  {verdict}")
```

```console
num_stages=2:  96 KiB  ( 42.3%)  fits
num_stages=3: 144 KiB  ( 63.4%)  fits
num_stages=4: 192 KiB  ( 84.6%)  fits
num_stages=5: 240 KiB  (105.7%)  over the limit
```

![Stacked bars of shared memory used by 2 to 5 pipeline stages of a 128 by 256 by 64 BF16 tile against the 227 KB limit](/imgs/blogs/triton-tilelang-cuda-on-hopper-when-each-wins-3.webp)

Five stages of this tile do not fit, so depth trades directly against tile size. Triton turns `num_stages` into buffers and picks their layout itself. TileLang lets you set the layout with `annotate_layout` and `make_swizzled_layout`, the pattern its DeepSeek MLA example uses. In CUDA and CuTe you write the layout, which is the only route when the *order of bytes* is the optimization, for example when packed weights must land in exactly the fragment order the MMA wants.

Triton has a lower-level dialect, Gluon, that gained Hopper `wgmma` support in 3.5. It gives back layout control while staying in Python, so check it before leaving Triton altogether.

### Clusters

Splitting a reduction across blocks normally round-trips through HBM. A cluster can push partial sums straight into one block's shared memory. Triton exposes `num_ctas` in its config but does not let you script that exchange at the `tl` level. TileLang has cluster copies, and CUDA has `st.async.shared::cluster`.

## 3. load_inline: compiling CUDA inside one file

The challenge allowed one file, so native CUDA had to arrive as a string. [`torch.utils.cpp_extension.load_inline`](https://docs.pytorch.org/docs/stable/cpp_extension.html) does that. From its source:

1. `cpp_sources` are concatenated into `main.cpp`, with `torch/extension.h` prepended and pybind bindings generated for the names in `functions`.
2. `cuda_sources` go into `cuda.cu`, with `torch/types.h`, `cuda.h` and `cuda_runtime.h` prepended, and are compiled by `nvcc`.
3. No bindings are generated for `cuda_sources`. You expose a C++ function there and declare it in `cpp_sources`.
4. The build lands under `TORCH_EXTENSIONS_DIR` or a default cache directory.

Here is a complete wrapper for a small kernel from the problem set's shape of work, an RMSNorm over each head times a sigmoid gate. It uses no Hopper features, which keeps the mechanics visible.

```python
# Illustrative. Not compiled or run: no CUDA toolchain was available.
from torch.utils.cpp_extension import load_inline

DECL = "at::Tensor gate_norm(const at::Tensor& a, const at::Tensor& g, double eps);"

CUDA = r"""
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void gate_norm_kernel(const __nv_bfloat16* a, const __nv_bfloat16* g,
                                 __nv_bfloat16* out, int rows, int d, float eps) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;   // one warp per row
  const long row = (long)blockIdx.x * (blockDim.x / 32) + warp;
  if (row >= rows) return;
  float ss = 0.f;
  for (int i = lane; i < d; i += 32) {
    const float v = __bfloat162float(a[row * d + i]);
    ss += v * v;
  }
  for (int s = 16; s; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
  const float scale = rsqrtf(ss / d + eps);
  for (int i = lane; i < d; i += 32) {
    const float gate = 1.f / (1.f + expf(-__bfloat162float(g[row * d + i])));
    out[row * d + i] =
        __float2bfloat16(__bfloat162float(a[row * d + i]) * scale * gate);
  }
}

at::Tensor gate_norm(const at::Tensor& a, const at::Tensor& g, double eps) {
  auto out = at::empty_like(a);
  const int d = a.size(-1), rows = a.numel() / d;   // contiguous inputs assumed
  gate_norm_kernel<<<(rows + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      rows, d, (float)eps);
  return out;
}
"""

native = load_inline(name="okc_gate_norm", cpp_sources=DECL, cuda_sources=CUDA,
                     functions=["gate_norm"], extra_cuda_cflags=["-O3"])
```

Three details decide whether this works under the judge.

**The stream.** The launch goes to `getCurrentCUDAStream()`. A launch on the default stream can run fine eagerly and then be missing from the captured CUDA graph, which the rules required.

**The architecture.** `wgmma` instructions require the `sm_90a` target, not plain `sm_90`. A Hopper kernel needs something like `-gencode=arch=compute_90a,code=sm_90a` in `extra_cuda_cflags`, and the failure otherwise is an assembler error about the instruction.

**The clock.** Put `load_inline` at module level. Compile time did not count toward your score, but it did count toward the run's time limit.

![Timeline of a submission: compile at import, repack in prepare, capture kernel_fn as a CUDA graph, then timed graph replays](/imgs/blogs/triton-tilelang-cuda-on-hopper-when-each-wins-4.webp)

Only the last segment was scored. The same logic applies to the other tools' JITs: Triton autotune, TileLang specialization and CuTe compilation should all have happened before graph capture. CuTe DSL has a particular trap: the image's source pinned `nvidia-cutlass-dsl` 4.8.0, and open CUTLASS issues ([#3398](https://github.com/NVIDIA/cutlass/issues/3398), [#3880](https://github.com/NVIDIA/cutlass/issues/3880)) report that `cute.compile` bypasses the on-disk cache. Hold on to the returned executor and do not recompile per call.

### Second-order: versions are part of the program

SGLang at `a55ab7d5`, the originally announced base, pinned `tilelang==0.1.12` and `torch==2.14.1` in its `pyproject.toml`. TileLang had released 0.1.16 by late November 2026, so a kernel written against current documentation could use an API the image lacked. Print the versions inside the container, as in the [lab setup post](/blog/machine-learning/gpu-kernel-engineering/setting-up-the-lab-okc-sglang-image-and-nsight), before writing against them.

## 4. A decision table per problem

**Senior rule of thumb: start at the highest level that exposes the binding row, and move down only with a profile that names the reason.** The ceilings below are SGLang's time divided by the speed-of-light floor, derived in [the roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops). The tool column is a judgment, not a measurement.

![Bars of the maximum possible speedup over SGLang for the five kernel problems, each tagged with a first tool](/imgs/blogs/triton-tilelang-cuda-on-hopper-when-each-wins-5.webp)

| Problem | Ceiling | What limits it | First tool | Escalate when |
| --- | --- | --- | --- | --- |
| `muse_bf16_proj` | 2.02× | Streaming weights at 1 to 128 tokens | TileLang | Cluster reduce or swapped operands need control it will not give |
| `muse_attention_decode` | 6.73× | Parallelism over an 80K context with 2 KV heads | CUDA or CuTe | From the start if you want to fuse QK-norm, cache write and attention |
| `muse_moe_w4a16` | 4.40× | Packed-weight byte order and in-register dequant | CUDA or CuTe | From the start: layout is the whole problem |
| `muse_decode_layer` | 3.87× | Glue launches plus all of the above | Mix | Fuse small ops in Triton or CUDA once the big kernels are settled |
| `muse_prefill_layer` | 3.18× | Tensor-core GEMM efficiency | TileLang | The profile shows the MMA pipe underused |

Two cautions on the ordering. A high ceiling is not a cheap one: attention's 6.73× sits partly in shapes whose floors no real launch can reach. And the baselines were already mixed. SGLang's decode path used a Triton QK-norm, cuBLAS projections, hand-written FlashAttention-3 and Marlin kernels, and small JIT CUDA glue. You replace one of these only when your tool can beat that specific kernel.

| Reach for | Good at | Gives up |
| --- | --- | --- |
| Triton | Elementwise fusion, norms, routing, first GEMM | Explicit layouts, custom role splits, cluster exchange |
| TileLang | Tiled GEMMs with a chosen pipeline and warp roles | Some byte-level control; newer features need a newer version |
| CUDA or CuTe | Packed formats, fused attention, unusual schedules | Time, and every synchronization bug is yours |

## Case studies from the winning serving build

The serving track was won by one patch to SGLang, dissected in [inside the winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build). It is the clearest evidence that the tool choice is per kernel. These are facts about that patch; the reading of why is mine.

### 1. The expert kernel: hand CUDA

The NVFP4 expert GEMM is CUDA (`moe_w4a16.cuh`) with one producer warp, eight consumers and three epilogue warps. It puts dequantized weights in the MMA's M slot, uses `m64nNk16` shapes, and repacks weights so each thread's loads are conflict-free. Every one of those is a row from the figure at the top that only the right-hand column lets you write. The lesson: when the data format is the problem, you need the bytes.

### 2. The small-M projection: TileLang

The dense projections and the router see 1 to 256 tokens, where the build's authors note cuBLAS wastes most of the MMA M dimension. Their replacement, `hopper_bf16_small_m_gemv.py`, is TileLang, with a single TMA producer thread and split-K across a cluster of up to 8 blocks, the partial sums pushed with `st.async.shared::cluster`. The lesson: a structured GEMM does not need hand CUDA, even an unusual one.

### 3. The fused attention: CUDA compiled at runtime

Stock SGLang ran QK-norm, RoPE, FP8 quantize, cache write, FlashAttention-3, output norm and gate as separate kernels. The build's `attn_srv.py` does all of it in one kernel compiled at runtime with NVRTC. A serving patch could not rebuild the prebuilt `sgl-kernel` binaries, so runtime compilation was the route, just as `load_inline` was for kernel submissions.

The same patch still ships Triton for smaller jobs such as draft verification. Nobody rewrote what was not slow.

## When to reach for each, and when not

**Reach for Triton when** the kernel is elementwise or a fused chain of norms, gates and reductions, you want a working GPU version in an hour, or you are still learning where the time goes.

**Reach for TileLang when** the kernel is a tiled GEMM whose pipeline depth, operand order or warp roles you want to choose, and the pinned version has the features you need.

**Reach for CUDA or CuTe when** the byte layout of an input is the optimization, when you fuse across what would be several kernels, or when you need a cluster-level protocol.

**Skip the lower level when** you cannot name the stall you are fixing, when the kernel is a small share of the step, or when the last graph launch and not the kernel body is the cost.

> Pick the tool by the row you must write, not by the speed you hope for.

> **On the board**
>
> **Problem / track:** all five kernel problems; the same kernels carried into the serving track through runtime compilation.
>
> **Lever:** match the tool to the binding resource. Layout-bound and fused kernels (experts, attention) justified CUDA or CuTe; structured GEMMs (projections, prefill) suited TileLang; glue suited Triton.
>
> **Rule fence:** the tool never changed the rules. Kernels had to be capturable in a CUDA graph, weights kept their precision, the KV cache stayed FP8 and attention read every key. Runtime-compiled code was allowed; anything computed outside the timed call to dodge work was not.
