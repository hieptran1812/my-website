---
title: "Shipping JIT Kernels into SGLang Without Rebuilding sgl-kernel"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How to put a fast GPU kernel into SGLang as plain source text: which folders are really compiled, how to spend a 400 KB patch, what load_jit does with eight processes and a cold cache, and how to warm up before the CUDA graphs freeze."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "sglang", "jit-compilation", "cuda", "triton", "nvrtc", "cuda-graphs", "h200", "llm-serving", "muse-spark-open"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 12
---

You have a fast kernel in a single Python file. You want it inside a server that thousands of requests go through. The usual route is to add it to the project's compiled package, build a new wheel and install it. Now imagine that route is closed. You may send a text diff, and nothing else.

That was the serving track of the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded). Entries were patches to SGLang, and SGLang's precompiled kernel package, `sgl-kernel`, was never rebuilt. Every new kernel had to arrive as source and turn into machine code while the server booted. This is called just-in-time compilation, or **JIT**.

![Map of the SGLang tree as rooms: kernels/jit and kernels/ops are compiled at boot, kernels/aot is accepted but never built, model_loader is refused, and the prebuilt package sits outside](/imgs/blogs/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel-1.webp)

The diagram above is the mental model. Think of a restaurant that accepts recipes but not cooked food. Your recipe is welcome in most rooms. In one room, nobody cooks at all.

The track closed on November 19, 2026, so this post looks back. The skill outlives the contest, because adding a kernel without a new binary release is also the easy way to land one upstream. SGLang file names below are from commit [`297e54fd`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90), the v0.5.23 release the final track used. This is source reading. I did not run the server.

## What a diff may carry

The [final serving spec](https://openkernelchallenge.dev/api/v1/serving) (read 2026-12-31) is short:

| Rule | What it means for a kernel |
| --- | --- |
| Only files under `python/sglang/`, not `srt/model_loader/` | No tests, docs or Dockerfile in the diff |
| Only `.py .cu .cuh .h .hpp .c .cc .cpp .json` | A file named `NOTICE` is refused. Put license text in the header comment |
| No renames, mode changes, symlinks, binaries, empty new files | Move code by adding and deleting |
| At most 400 KB, no added line over 400 characters | No giant lookup tables on one line |
| No compressed, encoded or obfuscated code | Generated code is fine if the template is readable |
| Lossless, at most 2 GB more memory per GPU | The kernel's scratch space counts too |

Two of these limits moved. When the track was announced, the base commit was `a55ab7d5` and the cap was 720 KB.

There is also a trap that no rule mentions. The source of `sgl-kernel` lives **inside** the allowed folder, at `kernels/aot/`. You can edit `aot/csrc/moe/moe_sum.cu`, the suffix is legal, and the diff passes every check. Then nothing happens. The folder's own README says it is the source tree of the ahead-of-time package. The server loads the installed copy, `sglang-kernel==0.4.10`, and your edit is a text file nobody compiles.

A small checker catches all of this before you spend a run:

```python
# lint_patch.py: check a diff against the published serving patch rules.
import re, sys

PREFIX, NO_GO = "python/sglang/", "python/sglang/srt/model_loader/"
SUFFIXES = (".py", ".cu", ".cuh", ".h", ".hpp", ".c", ".cc", ".cpp", ".json")
MAX_BYTES, MAX_LINE = 409_600, 400
NEVER_BUILT = "python/sglang/kernels/aot/"          # my addition, not a judge rule
BANNED = ("rename from", "old mode", "GIT binary patch", "new file mode 120000")

def lint(diff):
    out = []
    size = len(diff.encode())
    if size > MAX_BYTES:
        out.append(f"FAIL size {size} > {MAX_BYTES}")
    for part in re.split(r"(?m)^(?=diff --git )", diff)[1:]:
        head, _, body = part.partition("\n@@")
        path = re.search(r" b/(\S+)", head).group(1)
        if not path.startswith(PREFIX) or path.startswith(NO_GO):
            out.append(f"FAIL path   {path}")
        if not path.endswith(SUFFIXES):
            out.append(f"FAIL suffix {path}")
        out += [f"FAIL {b!r} {path}" for b in BANNED if b in head]
        long = sum(l.startswith("+") and len(l) - 1 > MAX_LINE for l in body.split("\n"))
        if long:
            out.append(f"FAIL {long} line(s) over {MAX_LINE} chars in {path}")
        if path.startswith(NEVER_BUILT):
            out.append(f"WARN never compiled: {path}")
    return out or ["OK"]

if __name__ == "__main__":
    print(*lint(open(sys.argv[1]).read()), sep="\n")
```

I ran it on a made-up diff with six new files. Two are fine, and four each break something:

```console
$ python3 -I lint_patch.py demo.diff
FAIL suffix python/sglang/kernels/jit/csrc/my_ops/NOTICE
FAIL 1 line(s) over 400 chars in python/sglang/kernels/ops/moe/my_table.py
WARN never compiled: python/sglang/kernels/aot/csrc/moe/moe_sum.cu
FAIL path   test/kernels/test_my_glue.py
```

It is not the judge's code. It covers only the mechanical rules. The API refused such a patch without using up the day's run, so the `WARN` line is the valuable one: that patch would have been accepted, queued and scored as if you had done nothing.

## 400 KB is the scarce resource

Is 400 KB a lot? It sounds like plenty for a few kernels. The public record says otherwise.

After the track closed, each participant's best patch was published as a [pull request](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pulls). I downloaded the 30 with the highest provisional scores and counted the bytes of the lines they add.

![Thirty columns of added source text from 288 to 378 KB, all close under a red line at 400 KB](/imgs/blogs/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel-2.webp)

The smallest adds 288 KB and the largest 378 KB, with a median of 345 KB. That is 72% to 94% of the cap, before counting the context lines a diff also carries. Everyone near the top was writing against the limit.

So plan the budget early. What eats it is copies:

- **Vendored kernels.** Pasting a whole attention kernel to change ten lines costs the whole kernel. Subclass or template the existing one if you can.
- **Two versions of everything.** One kernel for small batches and one for large is often right. Share the headers between them.
- **Context lines.** A one-line edit in ten places of a big file costs more diff than one hook called once.
- **Dead experiments.** Delete the loser of each comparison.

## Six doors into the server

Which tool should the kernel be written in? For a boot-time compile, each tool is a different door, with its own cache and its own habits. I searched the added lines of the same 30 patches to see which doors people used.

![Dot matrix of thirty patches against seven routes: cuh headers and Triton are nearly full rows, load_jit covers 21, the others are sparse](/imgs/blogs/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel-3.webp)

The search is by text, so read it as a rough count. Two rows are almost full. 29 of 30 add or edit a `.cuh` CUDA header, and 29 of 30 contain Triton code. New calls to `load_jit`, SGLang's own compile helper, appear in 21. Everything else is rare, and no patch touched `kernels/aot/`.

| Door | Who compiles it | Where the result is kept | Good for |
| --- | --- | --- | --- |
| `load_jit` + `.cuh` | `nvcc`, driven by SGLang | `~/.cache/sglang/jit` | CUDA with templates and CUTLASS |
| Triton | Triton's own compiler | `~/.cache/sglang/triton` | Fused glue, small reductions |
| TileLang | TileLang | `~/.cache/sglang/tilelang` | Matrix kernels with explicit tiles |
| CuTe DSL | CUTLASS's Python compiler | In memory; on disk through SGLang's `cute_aot` helper | CUTLASS-style kernels in Python |
| NVRTC | NVIDIA's runtime compiler library | Nowhere, unless you add it | Generated CUDA, full launch control |
| `load_inline` | `nvcc`, driven by PyTorch | PyTorch's own build folder | Reusing a kernel-track file as it is |

The dependencies were already in the release: it pins `tilelang==0.1.12`, `nvidia-cutlass-dsl==4.8.0`, and `cuda-python`, which carries the NVRTC bindings. How the languages differ on this GPU is covered in [when Triton, TileLang or CUDA wins](/blog/machine-learning/gpu-kernel-engineering/triton-tilelang-cuda-on-hopper-when-each-wins).

If the kernel already exists as `load_inline` source, moving it to `load_jit` is mostly renaming. The device code goes into a header:

```cpp
// kernels/jit/csrc/my_ops/scaled_add.cuh  (illustrative, not compiled)
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

namespace sglang {

template <typename T>
__global__ void scaled_add_kernel(T* y, const T* x, float a, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = static_cast<T>(float(y[i]) + a * float(x[i]));
}

template <typename T>
void scaled_add(tvm::ffi::TensorView y, tvm::ffi::TensorView x, float a) {
  using namespace host;
  SymbolicSize N = {"n"};
  SymbolicDevice dev;
  TensorMatcher({N}).with_dtype<T>().with_device<kDLCUDA>(dev).verify(y).verify(x);
  size_t n = N.unwrap();
  LaunchKernel(div_ceil(n, size_t(256)), 256, dev.unwrap())(
      scaled_add_kernel<T>, static_cast<T*>(y.data_ptr()),
      static_cast<const T*>(x.data_ptr()), a, n);
}

}  // namespace sglang
```

And a thin Python function asks for it:

```python
# kernels/ops/elementwise/scaled_add.py  (illustrative, not run)
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

@cache_once
def _module(dtype):
    args = make_cpp_args(dtype)
    return load_jit(
        "scaled_add", *args,                       # name of this variant
        cuda_files=["my_ops/scaled_add.cuh"],      # relative to jit/csrc/
        cuda_wrappers=[("run", f"scaled_add<{args}>")],
    )

def scaled_add(y, x, a):
    _module(y.dtype).run(y, x, float(a))
    return y
```

Notice what you did not write: a compiler flag. The helper asks PyTorch which GPU is present and adds the matching target, which on an H200 is `sm_90a`, the one that unlocks the Hopper instructions.

## What happens at boot: one build, eight ranks

The server runs one process per GPU, so eight. On a cold cache, all eight want the same kernel at the same moment. Compiling it eight times is wasteful, and it is slow too, because the eight compilers fight over the CPU.

![Two stacked lane charts on one time axis: eight compiles ending at 14.0 seconds, and one compile with seven waiting lanes ending at 9.0 seconds](/imgs/blogs/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel-4.webp)

A comment in [`loader.py`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/kernels/jit/utils/compile/loader.py) gives the measured cost: 14.0 s when 8 ranks each compile, 9.0 s when one compiles and seven wait. The recipe has two parts. A file lock lets one process build. Then the finished folder is **renamed** into place, so another process sees either nothing or a complete file, never half of one.

Here is a toy version you can run without a GPU. The compiler is a half-second sleep:

```python
# Toy model of SGLang's JIT build lock: 8 ranks, one cold cache, a 0.5 s "nvcc".
import fcntl, hashlib, os, pathlib, sys, tempfile, time, uuid
from multiprocessing import get_context

def load(root, source, use_lock):
    scope = root / hashlib.sha256(source.encode()).hexdigest()[:16]
    lib = scope / "leaf" / "kernel.so"
    scope.mkdir(parents=True, exist_ok=True)
    if lib.exists():
        return "hit"                                   # fast path takes no lock
    with open(scope / ".lock", "w") as handle:
        if use_lock:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if lib.exists():                           # someone built it while we waited
                return "waited"
        staging = scope / f".staging-{uuid.uuid4().hex}"
        staging.mkdir()
        time.sleep(0.5)                                # the compiler
        (staging / "kernel.so").write_text("machine code")
        try:
            os.rename(staging, scope / "leaf")         # all or nothing
        except OSError:
            pass                                       # another rank published first
        return "built"

if __name__ == "__main__":
    pool = get_context("spawn").Pool(8)
    pool.map(abs, range(64))                           # start all ranks first
    root = pathlib.Path(tempfile.mkdtemp())
    for label, source, lock in [("no lock, cold", "v1", False), ("lock, cold", "v2", True),
                                ("lock, warm", "v2", True), ("lock, edited", "v3", True)]:
        got = pool.starmap(load, [(root, source, lock)] * 8, chunksize=1)
        print(f"{label:14s} built={got.count('built')} waited={got.count('waited')} hit={got.count('hit')}")
```

```console
no lock, cold  built=8 waited=0 hit=0
lock, cold     built=1 waited=7 hit=0
lock, warm     built=0 waited=0 hit=8
lock, edited   built=1 waited=7 hit=0
```

Look at the check after taking the lock. Without it, seven processes would wait politely and then compile anyway.

If you use NVRTC or `load_inline` instead, this safety is yours to write. For example, the NVRTC helper that landed upstream compiles straight into memory, so each rank does its own build on each boot. For a couple of kernels that can be acceptable. For forty variants it isn't.

### Edits: why the cache does not lie

A cache for compiled code has one way to hurt you: you fix a bug, restart, and it loads the old binary. SGLang's cache guards against that with two keys.

![Three frames of one build folder: first boot adds a leaf, editing a header adds a second leaf in the same folder, undoing the edit reuses the first leaf](/imgs/blogs/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel-5.webp)

The **build key** is a hash of what is known before compiling: the main source file, the flags, the exported names, the compiler versions and the GPU target. It picks a folder. The **deps key** is a hash of every header the compiler reported reading. It picks a file inside. So a change in a header three includes deep still causes a rebuild, and undoing the change is an instant hit.

The memory of a running process is another matter. File hashes are remembered for as long as it lives, so an edit needs a restart.

The one part you name yourself is the list of arguments after `load_jit(`. Encode everything the template depends on there. The same goes for the `@cache_once` function around it. If a value changes the generated code but isn't an argument, the first caller decides for everyone.

## Warm up, then freeze

SGLang records its decode steps as CUDA graphs. A graph is a fixed list of launches that is replayed later without Python. The compile has to happen before the recording.

![Boot timeline: load weights, repack, build variants, two warm-up passes, capture, then a server-ready line after which one request is stretched by a compile](/imgs/blogs/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel-6.webp)

For decode, the server already handles this. Before each capture, [`full_cuda_graph_backend.py`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py) runs the model twice, with the comment "Two warmups so kernels are loaded and one-time setup is paid before capture." A lazy `load_jit` inside your layer compiles in the first of those passes. All ranks meet at a barrier before each pass, so the slowest compile sets the pace.

That works, but the builds happen one after another. Suppose your kernel has a variant per row count and there are 20 captured sizes, as in [this server's configuration](/blog/machine-learning/gpu-kernel-engineering/sglang-at-the-pinned-commit-from-scheduler-to-kernel). At 9 s per build, taking the figure above as a stand-in, that is ${20 \times 9 = 180}$ s. A check run had 40 minutes in total, so three of them go to one kernel. There are two cures.

**Have fewer variants.** Make the row count a runtime argument, and compile only for the few tile sizes that matter. If 20 sizes fall into 4 buckets, the bill is ${4 \times 9 = 36}$ s.

**Build them together.** SGLang ships `parallel_compile` for exactly this, and its docstring suggests calling it "before CUDA graph capture":

```python
# Illustrative, not run: call from the model's pre-capture hook.
from functools import partial
from sglang.kernels.jit.utils.compile.parallel import parallel_compile

def build_all_variants():
    parallel_compile([partial(_verify_module, tile) for tile in (8, 16, 32, 64)])
```

**Prefill is where it goes wrong.** Prompt lengths vary, some kernels run outside any graph, and a length nobody tried at boot may need a variant nobody built. Then the compile runs while a user waits for the first token. The contest capped time to first token at 2× stock, so one unlucky compile could matter. Stock has an opt-in warm-up, `--warmups prefill_shapes`, which sends 18 single requests, at powers of two and points between, up to 32,768 tokens. It never sends four requests at once. If your code takes a different path for a batch, warm that path as well. [The winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) registered its own warm-up with multiple prompts of uneven length for this reason.

Two switches turn a silent stall into a loud failure on your own machine:

- `SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY=1` raises if Triton loads any kernel once the server is ready.
- `SGLANG_CRASH_ON_JIT_COMPILE=1` raises if `load_jit` misses its cache. Boot once to fill the cache, then boot again with this set and send real traffic.

The first is the better test. The second also catches a key that changes from boot to boot.

One more rule about graphs: a recorded launch points at loaded code. Keep the compiled module alive for as long as the graph. `@cache_once` does that by never forgetting. A compiled object held in a local variable does not.

## Gate it, and keep the old road open

The spec asked for a patch "written like an SGLang pull request", with nothing that breaks other models or GPUs. That turns into three habits.

**Choose on facts all ranks share.** Your kernel is for Hopper, so test the GPU generation, the data types and the shapes, and otherwise fall through to the stock path. Never decide on something local, such as the free memory of one GPU or whether a compile succeeded there. If seven ranks take the new path and one doesn't, the next [all-reduce](/blog/machine-learning/gpu-kernel-engineering/tp8-ep8-communication-on-one-h200-node) waits forever.

**Leave a switch.** The Hopper path that was [merged upstream](https://github.com/sgl-project/sglang/pull/52182) on December 3 is on by default, and `SGLANG_MUSE_SPARK_HOPPER_KERNELS=0` restores the original. The same server can then produce both answers, which makes the lossless claim testable. Make the default the fast one, though. Participants could send launch flags with a patch, not environment variables.

**Prove others are untouched.** That pull request says that for twelve module configurations of the shared norm kernels, the machine code generated for Blackwell is identical to before. Comparing compiled output is a stronger argument than "tests pass", and it needs no benchmark.

## Four ways to get exactly 1.00

A score of 1.00 means "as fast as stock". These failures follow from the code above. None raises an error in the log you are reading.

**1. The edit nobody compiles.** You improve a kernel under `kernels/aot/`. The test: put a syntax error in your file and boot. If the server starts, your code isn't in it.

**2. The fallback that always fires.** Your eligibility check compares a data type or a stride, and the real tensor differs. The stock path runs, correctly and at the old speed. Log once per process which path was picked, and why.

**3. The Blackwell guard.** You reuse one of SGLang's fused kernels and it never runs. Take the [CuTe router kernel](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py): its eligibility function ends by asking for generation 10, and an H200 is generation 9. Removing the guard isn't enough. Its thread counts came from a sweep on a GB300, so tune them again.

**4. The benchmark that includes the compiler.** The opposite mistake: a good kernel looks bad because the first call built it. Warm up twice, then time, and time inside a graph. [The judge did the same](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking).

## Which door to take

| Situation | Take |
| --- | --- |
| Changing a kernel that already lives in `jit/csrc/` | Edit the `.cuh`. The caller stays the same |
| New CUDA or CUTLASS kernel | `load_jit` |
| Fusing small steps such as a norm, a gate and a sum | Triton. Fewest bytes, no compiler flags |
| Matrix kernel where you want control of tiles, without C++ | TileLang or [CuTe DSL](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) |
| Source text built by a program at boot | NVRTC. Write your own cache and lock |
| A kernel-track file, tried in the server this afternoon | `load_inline` first, `load_jit` before you submit |
| A kernel that cannot be shipped as readable source | None. It could not enter |

My default would be `load_jit`. It already solves the two dull problems, eight processes and stale binaries, and it is what reviewers see everywhere else in the tree.

Don't take any door if the kernel isn't on the busy path. Check [where the microseconds go](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) first. Shipping is the last step.

## On the board

> **Problem / track:** the serving track, 8×H200. It is also the bridge from all five kernel problems: each winner there was a Python file, and only its source could move into the server.
>
> **Lever:** kernels as text, compiled at boot, built before capture and warmed for the shapes traffic will bring. The byte budget was a lever as well, since the leading patches used most of it.
>
> **Rule fence:** source files under `python/sglang/` only, nothing in `model_loader/`, at most 400 KB and 400 characters per added line. No binaries, no encoded blobs, no renames. Lossless, at most 2 GB more memory per GPU, time to first token within 2× of stock at each load, and nothing special-cased to the judged loads. Warming up general shapes was fine. Building only for 1, 4, 16 and 32 users was not.
