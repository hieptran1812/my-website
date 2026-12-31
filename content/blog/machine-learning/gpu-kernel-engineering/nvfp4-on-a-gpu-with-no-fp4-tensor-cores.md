---
title: "NVFP4 on a GPU with no FP4 tensor cores"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How Hopper runs NVFP4 weights it cannot multiply natively: what the format stores, which steps are exact, and what each 4-byte word costs to unpack."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "nvfp4", "quantization", "dequantization", "hopper", "h200", "moe", "marlin", "bf16"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded), which closed on 2026-11-19, asked people to speed up a model whose experts are stored in a format its GPU cannot multiply. Muse Spark Open ships its routed experts in NVFP4, a format NVIDIA [introduced with Blackwell](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). The challenge ran on H200, which is Hopper. No Hopper instruction accepts a 4-bit float.

So why ship 4-bit weights to it at all? Because decode is limited by bytes. Think of flat-pack furniture: the truck is the bottleneck, so you ship flat boxes and assemble at the door. The plan only fails if assembly is slower than the truck, or if somebody loads the assembled furniture back onto it.

![One NVFP4 block drawn to scale: 16 four-bit codes and one scale byte, 9 bytes in total, expand to 32 bytes of BF16 in registers](/imgs/blogs/nvfp4-on-a-gpu-with-no-fp4-tensor-cores-1.webp)

The diagram above is the mental model. Nine bytes arrive from HBM, 32 bytes of BF16 appear in registers, the tensor cores consume them, and nothing wide ever travels back. This post covers the format, which of its steps are exact, what the unpacking costs per word, and where the unpacked weights should sit. The general pattern is in [dequant-fused GEMM](/blog/machine-learning/inference-engineering/dequant-fused-gemm-int4-weights-on-the-fly); here we apply it to one format on one chip.

Everything numeric below is derived from the challenge's published files, from SGLang's source at `a55ab7d5`, the originally announced base, or from a CPU script shown here. There are no GPU timings of my own.

## 1. What the nine bytes say

The challenge's `nvfp4.py` helper defines the format in one line: a value is a 4-bit code, times a scale shared by its block, times a scale shared by its tensor.

$$w = \text{code}_{\text{E2M1}} \times s_{\text{block}} \times s_{\text{global}}$$

- **The code is E2M1**: one sign bit, two exponent bits, one mantissa bit. The eight magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Two codes share a byte, with element $2i$ in the low nibble.
- **The block scale is FP8 E4M3**, one byte per 16 consecutive weights along the input dimension, up to 448.
- **The global scale is one FP32 number.** In the experts problem each expert has one for its gate and up matrix and one for its down matrix.

![Three number lines: the eight E2M1 magnitudes, then the same points stretched by a block scale of 1.5 and by a block scale of 4](/imgs/blogs/nvfp4-on-a-gpu-with-no-fp4-tensor-cores-2.webp)

Read the number lines from top to bottom. The codes never change; the block scale slides the same eight points over whatever range those 16 weights need. That is why a format with eight magnitudes works at all, and why the scale needs fractional steps rather than powers of two.

The storage cost is 8 bytes of codes plus 1 of scale per 16 weights, so 0.5625 bytes per weight. One Muse Spark expert has a gate and up matrix of 8192 × 4096 and a down matrix of 4096 × 4096:

$$3 \times 4096^2 \times 0.5625 = 28.3\ \text{MB}, \qquad 28.3\ \text{MB} / 4.8\ \text{TB/s} = 5.90\ \mu\text{s}$$

In BF16 the same expert is 100.7 MB and 20.97 µs. That 3.56× is the entire prize. For a wider tour of small floats, see [what the hardware gives you with FP8 and FP4](/blog/machine-learning/inference-engineering/fp8-and-fp4-inference-what-the-hardware-actually-gives-you).

## 2. Why Hopper has to unpack

This is a statement about an instruction table. NVIDIA's [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) lists the element types each matrix instruction accepts. For Hopper's `wgmma` the floating-point rows are `.f16`, `.bf16`, `.tf32`, and `.e4m3` or `.e5m2`. There is no `.e2m1`. The FP4 kinds, including the one named `mxf4nvf4`, belong to `tcgen05`, the fifth-generation tensor core instructions that arrived with Blackwell. There, hardware applies the block scale for you.

On Hopper there are four candidate routes, and only one is both legal and fast.

| Option | HBM bytes per expert | Verdict |
| --- | --- | --- |
| Expand to BF16 once in `prepare()` | 100.7 MB | Forbidden: NVFP4 weights must stay NVFP4 |
| Dequantize kernel writes BF16 to HBM, GEMM reads it | 28.3 + 100.7 + 100.7 = 229.6 MB | Legal, 47.8 µs of traffic |
| Use FP8 tensor cores | 28.3 MB | Forbidden in effect, see below |
| Dequantize to BF16 in registers, multiply at once | 28.3 MB | Legal, 5.90 µs of traffic |

![Bars to scale for one expert: 5.9 microseconds with in-register dequant, 21.0 stored as BF16, 47.8 for a separate dequant kernel that writes BF16 back to HBM](/imgs/blogs/nvfp4-on-a-gpu-with-no-fp4-tensor-cores-4.webp)

The second row is the longest bar, and it is what a clean-looking implementation does by default. The challenge's own starter file expands each expert with `dequantize(...).to(torch.bfloat16)` on every call, then multiplies.

The third row deserves a word because it is tempting. Every E2M1 value is also an E4M3 value, so you could widen each code to FP8 with no loss and use tensor cores that run twice as fast as BF16. But `wgmma` wants both operands in FP8, and the tokens are BF16. The rules say activations stay BF16 wherever SGLang keeps BF16. Rounding them to FP8 is a precision change, not a kernel trick.

The rules are explicit on the weights too: repack them, compress them losslessly, but "NVFP4 weights stay NVFP4". Dequantizing inside the kernel is called out as fine.

## 3. Which step loses precision

Here is the pleasant surprise. Two of the three factors multiply together with no rounding at all in BF16.

BF16 keeps 8 significant bits, counting the implicit leading one. An E2M1 code has 2. An E4M3 scale has 4. The product of a 2-bit and a 4-bit significand needs at most 6. The FP32 global scale has 24, and that is what cannot fit.

![Significand widths as cells against the 8-bit BF16 limit: code 2 bits, block scale 4 bits, their product at most 6 bits, global scale 24 bits crossing the line](/imgs/blogs/nvfp4-on-a-gpu-with-no-fp4-tensor-cores-3.webp)

The space is small enough to check by brute force, so there is no need to trust the argument. This script runs on a CPU:

```python
"""Is E2M1 x E4M3 exact in BF16? Enumerate every product. CPU only."""
import torch

grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])      # E2M1 magnitudes
sf = torch.arange(1, 127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
prod = grid[:, None] * sf[None, :]                                  # FP32, exact
bf16 = prod.to(torch.bfloat16).float()
print("block scales:", len(sf), "from", sf.min().item(), "to", sf.max().item())
print("products not exact in BF16:", int((bf16 != prod).sum()), "of", prod.numel())

# Now multiply in the FP32 global scale before rounding to BF16, as the starter does.
k = 4096
mean_sq = 4.0 ** 7 * torch.exp(torch.tensor(2 * (0.4 * 0.6931471805599453) ** 2)).item()
gs = torch.tensor(1.0 / (8.6 * mean_sq * k) ** 0.5)
full = prod[1:] * gs
err = ((full.to(torch.bfloat16).float() - full) / full).abs()
print("inexact once gs is included:", int((err > 0).sum()), "of", full.numel(),
      f"max rel err {err.max().item():.2%}")
print(f"gs rounded to BF16: rel err {abs(gs.to(torch.bfloat16).float() - gs).item() / gs.item():.3%}")
```

```console
block scales: 126 from 0.001953125 to 448.0
products not exact in BF16: 0 of 1008
inexact once gs is included: 882 of 882 max rel err 0.33%
gs rounded to BF16: rel err 0.203%
```

All 1,008 products are exact. Fold the global scale in, using the value the challenge's weight generator computes, and every nonzero product is rounded.

**Rule of thumb: multiply code and block scale in BF16, and keep the global scale out of the weights.** It is a constant for the whole matrix, so it factors out of the dot product. Apply it once per output, to the FP32 accumulator:

$$\sum_k x_k w_k = s_{\text{global}} \sum_k x_k\,(\text{code}_k \times s_{\text{block}(k)})$$

That is cheaper as well as more accurate: one multiply per output instead of one per weight.

### How much does it matter here?

To size it, I ran the expert formula on a CPU with one expert of weights from the judge's `random_weights` (seed 0) and 16 random tokens, all sums in FP32. Each row changes one thing, and the error is relative L2 against the full-precision result.

| What is rounded | Error in gate/up output | Error after the post-expert norm |
| --- | --- | --- |
| Nothing: exact weights, FP32 global scales on the sums | 1.1e-6 | 2.2e-6 |
| Only the down matrix's global scale, to BF16 | 1.1e-6 | 2.2e-6 |
| Both global scales, to BF16 | 2.0e-3 | 5.8e-4 |
| Each weight, after folding the global scale in | 2.0e-3 | 3.5e-3 |

The judge allows 1.5% (1.5e-2), so none of these fails. They spend margin at different rates, though, and BF16 activations spend some as well, which [the post on tolerance budgets](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets) takes up.

The second row looks odd until you remember the RMSNorm. It divides the expert's output by its own root mean square, so any constant multiplier on the down matrix cancels, apart from a tiny epsilon. The down matrix's global scale has almost no effect on the answer. You cannot say the same of the gate matrix, whose scale passes through a SiLU.

## 4. What unpacking costs per word

Free on paper is not free on the chip. We can put a number on it by asking how many instructions an SM may issue for each word it receives at full bandwidth.

Take H200's 132 SMs. A BF16 tensor core rate of 989 TFLOPS at 4,096 FLOP per clock per SM implies a clock of about 1.83 GHz. (NVIDIA's [spec page](https://www.nvidia.com/en-us/data-center/h200/) prints 1,979 with sparsity; the judge uses the dense 989.) Then:

- HBM delivers $4.8 \times 10^{12} / 1.83 \times 10^{9} / 132 \approx 19.9$ bytes per clock per SM.
- Eight ninths of those are codes, which is 4.42 words of 32 bits, or 35.3 weights.
- An SM issues up to 128 thread-instructions per clock, so each word gets a budget of $128 / 4.42 \approx 29$.

Twenty-nine instructions per 8 weights, for everything: loads, unpacking, matrix instructions, loop control. How do real kernels spend them?

![Two rulers of 29 issue slots per 32-bit word: Marlin's source fills about 28.5, the contest winner's decode about 15](/imgs/blogs/nvfp4-on-a-gpu-with-no-fp4-tensor-cores-5.webp)

Counting operators in the source gives the picture above. In [SGLang's Marlin code](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/jit/csrc/gemm/marlin/dequant.h) at the challenge's commit, one word needs a shift plus two unpack calls of nine operators each, so 19. Decoding eight block scales takes 22 operators and serves four words, so 5.5 more. Multiplying 8 weights by their scales takes 4 paired BF16 multiplies. The total is 28.5.

Treat that as an upper bound. The compiler fuses several logical operators into one three-input `LOP3`, and I have not disassembled the result. There is a caveat in the other direction: NVIDIA's [Hopper overview](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) lists 64 INT32 cores per SM against 128 FP32 cores. If the bit operations were confined to those, their budget would be 14.5 per word, not 29. Either way the conclusion holds: at one token, unpacking competes for the same time as the bytes.

### Bit placement does the conversion

Neither kernel converts anything numerically. An E2M1 code, dropped into BF16's sign bit, two lowest exponent bits and top mantissa bit, reads as the right value times $2^{-126}$. The leftover power of two is a constant, so Marlin multiplies it into the global scale at load. The unpack is then only shifts and masks, and one multiply applies the block scale.

The contest's winning serving patch pushed this further. Its decode, XDEC, stores the codes in a pre-scrambled order so that each shifted view of a word exposes two codes already in position. From the published source I count about 9 operators to unpack a word, 2 for scales and 4 multiplies. The [teardown of that build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) shows how the scrambling is solved. For us the lesson is where the work went: `prepare()` is untimed, and any bijection of the bits is lossless, so the rearranging can be paid for before the clock starts. [The post on lossless repacking](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare) covers that freedom in full.

## 5. Dequant is a tax per tile

The other half of the cost model is how often you pay. Weights are unpacked once per tile of tokens, so the cost is flat in the tile's token count. Tensor core work grows with it: 0.102 µs per token per expert at the BF16 peak ($2 \times 3 \times 4096^2$ FLOPs over 989 TFLOPS).

![Microseconds per expert against tokens in the tile: HBM flat at 5.90, compact dequant flat at 3.05, tensor math rising and crossing HBM at 58 tokens](/imgs/blogs/nvfp4-on-a-gpu-with-no-fp4-tensor-cores-7.webp)

The lines meet at 58 tokens. Below that, streaming and unpacking dominate, and a shorter decode is worth real time. Every decode and verify shape in the experts problem lives there: at 256 tokens the busiest GPU sees [about 14 tokens per touched expert](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops).

Prefill is where the tax gets collected twice. A 16K-token chunk sends about $16384 \times 8 / 256 = 512$ tokens to an average expert. Cut that into 64-token tiles and you unpack the same expert eight times. Each tile then does 6.5 µs of tensor work, but at 15 slots per word it also spends 3.05 µs of the chip's issue capacity on unpacking, and up to 5.80 µs at 28.5. Make the tile 256 tokens wide and the same unpack is spread over 26 µs of math. **If you are compute-bound on NVFP4, widen the token side of the tile before you optimize the decode.**

## 6. Where the unpacked weights should live

On Ampere-style kernels the answer was automatic. `mma.sync` takes both operands from registers, so you unpack into registers and multiply. Hopper's `wgmma` changes this: operand B must come from shared memory, while operand A may come from either.

![Two SM panels: weights in slot B force 17.1 terabytes per second of BF16 back into shared memory, weights in slot A go straight from registers to the tensor cores](/imgs/blogs/nvfp4-on-a-gpu-with-no-fp4-tensor-cores-6.webp)

Textbook GEMM puts weights in B. With NVFP4 that means loading codes, unpacking them in registers, storing BF16 back into shared memory, fencing, and only then multiplying. At full bandwidth the chip-wide write-back is

$$\frac{4.8\ \text{TB/s}}{0.5625} \times 2 \approx 17.1\ \text{TB/s},$$

followed by an equal read by the tensor cores. The stores also take issue slots we just showed are scarce.

Transposing the product fixes it. Put weights in A, which can stay in registers, and tokens in B. This suits decode for a second reason: `wgmma` fixes the A side at 64 rows, and we have thousands of weight rows but few tokens. The winning build does this, and drops to `mma.sync` for tiles under 17 tokens. The instruction's rules are in [Hopper SM90 for kernel writers](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters).

The price is register pressure. Unpacked weights, tokens' accumulators and the next block's codes all compete for the same file, which is one reason to load and unpack in small steps that overlap with the matrix instructions.

## Case studies

### 1. The starter that is correct and slow

The file `okc init` wrote is a faithful reading of the spec. It loops over all 32 local experts, dequantizes each to a BF16 tensor in HBM, and multiplies. It makes the second-row mistake above at 229.6 MB per expert. It also touches every expert, when the judge's floor credits only 1.9 at one token. It passes the correctness checks, which is its job. **Lesson: correctness tells you nothing about where the intermediate lives.**

### 2. Marlin's scale byte that is no longer E4M3

SGLang's loader rewrites each block scale. It converts the byte to FP16, multiplies by $2^7$, shifts out the sign bit and keeps the top 8 bits: five exponent bits and three mantissa bits. Still one byte, and a cheaper decode. Is it lossless? I replayed the bit operations on a CPU for all 126 positive scales, with the BF16 decode path. The 119 normal values come back exactly. The seven subnormals, $2^{-9}$ to $7 \times 2^{-9}$, collapse to values below $10^{-35}$, which is zero for practical purposes.

The scored weights never go there: the generator clamps scales to between 8 and 448. **Lesson: a repack can be lossless on the data you have without being lossless on the format.** Know which one you are claiming.

### 3. The winner that checks before it trims

The winning build trims its scale to six bits, which takes storage from 4.5 to 4.375 bits per weight. That works only if every scale is zero or at least 2. So it verifies the condition at load, across all ranks, and falls back otherwise. **Lesson: a value-dependent encoding is fine when a check proves it and a fallback exists.** Under the rules it is lossless compression, since every weight decodes to the same number.

### 4. The global scale that rides on the accumulator

The baseline does keep the global scale out of the weights, but it converts it to BF16 first, a 0.2% error on this data. The winner keeps it in FP32 and folds it into the SwiGLU formula. In our simulation the baseline's choice costs 5.8e-4 after the norm, far inside the tolerance. **Lesson: when two routes cost the same, take the one that leaves margin,** because you will want that margin for something that buys speed.

## When to fuse the dequant, and when not to

Unpack in registers when tiles hold fewer tokens than the crossover, which covers all decode on this model. Keep fusing at prefill too, but amortize it with wide tiles.

Do not port the design to Blackwell unchanged. There the tensor cores take the codes and scales directly, and a hand-written unpack is wasted work. Do not reach for it on BF16 projections either; they have nothing to unpack. And if your scales can be arbitrary E4M3 bytes, test the subnormals before you borrow anyone's bit trick.

## On the board

- **Problems:** `muse_moe_w4a16` first (SGLang at 13,448.5 µs per decode step), then the expert part of `muse_decode_layer` and `muse_prefill_layer`. The serving track ran the same experts.
- **Lever:** fewer instructions per 4-byte word, weights in the register operand, global scale on the FP32 sums, and wide token tiles at prefill.
- **Rule fence:** NVFP4 weights stay NVFP4, or smaller, losslessly. Repacking in `prepare()` is allowed and untimed; storing the weights as BF16 or rounding activations to FP8 is not. Output must stay within 1.5% relative L2 of the FP32 reference, and no single row may exceed 5× that.
