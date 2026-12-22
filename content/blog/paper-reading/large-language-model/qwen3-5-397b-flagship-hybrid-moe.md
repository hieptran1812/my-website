---
title: "Qwen3.5-397B-A17B: the hybrid MoE flagship, read from its config up"
date: "2026-12-22"
publishDate: "2026-12-22"
description: "How Qwen3.5-397B-A17B combines Gated DeltaNet, sparse MoE, early-fusion vision and large-scale RL, with the memory and parameter arithmetic worked out from the released config."
tags: ["paper-reading", "qwen3-5", "large-language-model", "mixture-of-experts", "hybrid-attention", "gated-deltanet", "multimodal", "long-context", "agentic-rl"]
category: "paper-reading"
subcategory: "Large Language Model"
author: "Hiep Tran"
featured: true
readTime: 20
paper:
  title: "Qwen3.5: Towards Native Multimodal Agents"
  authors: "Qwen Team"
  venue: "Qwen blog and model card, February 2026"
  url: "https://qwen.ai/blog?id=qwen3.5"
---

> [!tldr] TL;DR
> - **What it is.** Qwen3.5-397B-A17B is an open-weight (Apache 2.0) vision-language model: 397B parameters in total, 17B activated per token, 60 layers, released in February 2026.
> - **The backbone.** Three Gated DeltaNet linear-attention layers for every one gated full-attention layer, each followed by a 512-expert MoE block. It is the Qwen3-Next layout, made wider and deeper.
> - **The headline speed claim.** Decoding throughput is reported at 8.6x (32k context) and 19.0x (256k) that of Qwen3-Max, and 3.5x and 7.2x that of Qwen3-235B-A22B. Hardware and batch size are not given.
> - **The quality claim.** On the vendor's own tables it beats Qwen3-VL on every vision row and Qwen3-Max-Thinking on most language rows, but trails GPT-5.2, Claude 4.5 Opus and Gemini-3 Pro on most language rows.
> - **Where it is thin.** There is no technical report. The announcement says one is upcoming. The fusion recipe, data mix and RL algorithm are described in a few sentences each.

Most Qwen releases through 2025 tested one large idea at a time. [Qwen3](/blog/machine-learning/frontier-models/qwen3-technical-report) put thinking and non-thinking behaviour into one model. [Qwen3-Next](/blog/machine-learning/frontier-models/qwen3-next-hybrid-attention-ultra-sparse-moe) replaced most full attention with linear attention and made the mixture-of-experts far sparser. [Qwen3-Omni](/blog/machine-learning/frontier-models/qwen3-omni-technical-report) carried several modalities in one model. Qwen3.5 is where several of those lines meet in a flagship.

That makes it an integration release. This post asks what is in the model, what the hybrid layout buys in memory, where 397 billion parameters sit, and which of the announcement's claims its own tables support.

A note on sources before anything else. There is no paper PDF. Everything here comes from four primary artifacts: the Qwen team's announcement (read through its [Alibaba Cloud Community republication](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894)), the [Hugging Face model card](https://huggingface.co/Qwen/Qwen3.5-397B-A17B), the released `config.json`, and the LICENSE file. Numbers I derive myself are labelled as estimates.

## What Qwen3.5 inherits

The clearest way to place the model is to list what arrived from where.

| Ingredient | Where the family tried it first | What Qwen3.5 does with it |
| --- | --- | --- |
| Thinking on by default, switchable off | Qwen3 | Emits a `<think>` block unless `enable_thinking` is false |
| 3:1 linear to full attention | Qwen3-Next | Same ratio, 60 layers instead of 48 |
| 512 experts, 10 routed plus 1 shared | Qwen3-Next | Same routing, experts twice as wide |
| Multi-token prediction | Qwen3-Next | One extra MTP layer, trained over multiple steps |
| Vision | Qwen3-VL, as a separate model line | Fused into the main model from pretraining |
| Agent-oriented RL | Qwen3-Coder and others | Scaled on an asynchronous RL framework |

The new part is not any single row but that all of them must work in one set of weights. An ultra-sparse MoE gives each expert a thin slice of the data, vision tokens compete with text inside that slice, and linear-attention layers keep a summary instead of every past token, which could hurt exact recall. That is why the benchmark tables below matter more than any architectural diagram.

## The hybrid backbone

The model has 60 decoder layers with hidden size 4096. The `layer_types` list in `config.json` repeats the pattern `linear_attention` three times and then `full_attention`, fifteen times over. So there are 45 linear-attention layers and 15 full-attention layers, and every one of the 60 is followed by an MoE feed-forward block.

![The 60-layer stack drawn as 15 repeats of three Gated DeltaNet cells and one gated attention cell](/imgs/blogs/qwen3-5-397b-flagship-hybrid-moe-1.webp)

Compared with the 80B Qwen3-Next, the released configs show that Qwen3.5 doubled the hidden size (2048 to 4096), doubled the full-attention query heads (16 to 32), doubled the linear-attention value heads (32 to 64), and doubled the expert width (512 to 1024). The number of experts, the routing count, the two key-value heads and the 3:1 ratio did not move.

### Gated DeltaNet: a fixed-size memory you write into

**The problem.** Full attention keeps a key and a value for every past token. At 256k tokens of context, that cache is large and every new token has to read all of it.

**The idea.** Keep a matrix of fixed size instead. Each new token writes a key-value association into it. The next query reads from it by a single matrix-vector product. The cost of a step no longer depends on how long the history is.

**The mechanism.** A plain linear attention only adds associations, so old ones pile up and interfere. The delta rule first erases what the matrix currently predicts for this key, then writes the new value. A decay gate also lets the whole memory fade. The update in the [Gated Delta Networks paper](https://arxiv.org/abs/2412.06464) is:

$$
S_t = \alpha_t\, S_{t-1}\left(I - \beta_t\, k_t k_t^{\top}\right) + \beta_t\, v_t k_t^{\top}, \qquad o_t = S_t\, q_t
$$

Here $k_t, q_t \in \mathbb{R}^{d_k}$ are the key and query for token $t$, $v_t \in \mathbb{R}^{d_v}$ is the value, $S_t \in \mathbb{R}^{d_v \times d_k}$ is the memory, $\alpha_t \in (0,1)$ is the decay gate, and $\beta_t \in (0,1)$ is the write strength. The term $I - \beta_t k_t k_t^{\top}$ removes a fraction $\beta_t$ of whatever was stored along direction $k_t$.

**A tiny example.** Take $d_k = 2$, $d_v = 1$, and unit key $k = (1, 0)$. Suppose the memory currently returns 5 for that key, so $S = (5, 0)$. A new value 9 arrives under the same key, with $\alpha = 1$ and $\beta = 1$. The erase step turns $S$ into $(0, 0)$ and the write step gives $(9, 0)$. Querying with $(1,0)$ returns 9. A purely additive memory would have returned 14, a blend of the old fact and the new one. With $\beta = 0.5$ the delta rule returns 7, halfway between.

**In Qwen3.5's numbers.** The config gives $d_k = 128$ and $d_v = 128$, with 64 value heads and 16 key heads, so four value heads share each key head. The linear-attention layers also carry a short convolution of kernel size 4 over the inputs.

**When it breaks.** The memory has a fixed capacity. A long context holds more distinct facts than a $128 \times 128$ matrix per head can keep separate, so exact retrieval of an arbitrary earlier token is not guaranteed. That is the job of the fourth layer.

### Gated attention: the exact-recall layer

Every fourth layer is ordinary scaled dot-product attention with one addition, an output gate (`attn_output_gate: true` in the config), following the [gated attention paper](https://arxiv.org/abs/2505.06708):

$$
y_t = W_o\left[\sigma\!\left(W_g x_t\right) \odot \sum_{j \le t} \operatorname{softmax}_j\!\left(\frac{q_t^{\top} k_j}{\sqrt{d}}\right) v_j\right]
$$

$x_t$ is the layer input, $W_g$ is the gate projection, $\sigma$ is the sigmoid, $\odot$ is elementwise multiplication, $W_o$ is the output projection, and $d = 256$ is the head dimension. The gate lets the layer turn its own output down per channel and per token. Softmax attention always returns a full weighted average, even when nothing in the history is relevant. The gate gives the layer a way to say "nothing here".

Qwen3.5 uses 32 query heads and only 2 key-value heads, so groups of 16 query heads share one key-value head. Rotary position embedding covers a quarter of each head (`partial_rotary_factor: 0.25`, or 64 of 256 dimensions), and it is the multimodal interleaved variant with sections of 11, 11 and 10 for the three position axes.

The division of labour follows from the two costs. Linear layers carry a running summary cheaply. The periodic attention layer pays the quadratic price to fetch exact details the summary lost. Our [hybrid KV cache manager](/blog/machine-learning/model-serving/hybrid-kv-cache-manager) post covers what this mix asks of a serving engine, since it now has two kinds of state with different shapes.

### What this saves in memory

Here is the arithmetic for one sequence, using the config and assuming a BF16 key-value cache and FP32 linear-attention state (`mamba_ssm_dtype: float32`). It is my estimate, not a vendor figure, and it ignores the small convolution buffers, allocator paging and any replication across GPUs.

A full-attention layer stores, per token, keys and values for 2 heads of 256 dimensions: $2 \times 256 \times 2 = 1024$ numbers, or 2 KiB.

A Gated DeltaNet layer stores, per sequence, one $128 \times 128$ matrix for each of 64 value heads: $64 \times 128 \times 128 = 1{,}048{,}576$ numbers, or 4 MiB, no matter how long the sequence is.

So the total for $L$ tokens is:

$$
M_{\text{hybrid}}(L) = \underbrace{45 \times 4\ \text{MiB}}_{180\ \text{MiB}} + 15 \times 2\ \text{KiB} \times L, \qquad M_{\text{all-attn}}(L) = 60 \times 2\ \text{KiB} \times L
$$

![Per-sequence attention memory for all-attention versus the hybrid stack at 8K, 32K, 128K and 256K tokens](/imgs/blogs/qwen3-5-397b-flagship-hybrid-moe-3.webp)

At 256k tokens the hybrid needs about 7.7 GiB against 30 GiB for an all-attention stack of the same head shapes, close to a 4x saving. At 8k the saving is only about 2.3x, because the fixed 180 MiB is a large share of a small cache. A single linear layer is cheaper than a single attention layer only past 2,048 tokens. Below that, the fixed state is the more expensive choice.

This is also a hint about where the speed claims come from. The longer the context, the more the hybrid layout matters.

## The MoE: where 397 billion parameters live

Each feed-forward block is a mixture of 512 experts plus one shared expert. A router picks 10 experts per token, and the shared expert runs for every token:

$$
\text{MoE}(x) = E_{\text{shared}}(x) + \sum_{i \in \text{Top10}(g(x))} \tilde{g}_i(x)\, E_i(x)
$$

$g(x) \in \mathbb{R}^{512}$ is the vector of router scores, $\tilde g_i$ are the normalised weights over the selected experts, and each $E_i$ is a gated (SwiGLU-style, with SiLU activation) two-layer network of intermediate width 1024. The shared expert covers a specific problem: a routed expert sees on average about $10/512 \approx 2\%$ of tokens, so knowledge every token needs would otherwise be relearned many times.

The card states 397B total and 17B activated. Both can be reconstructed from the config, which is a useful check that the description is internally consistent. One expert has three matrices of $4096 \times 1024$, or about 12.6M parameters.

$$
P_{\text{experts}} = 60 \times 513 \times 3 \times 4096 \times 1024 \approx 387\text{B}, \qquad P_{\text{active}} = 60 \times 11 \times 3 \times 4096 \times 1024 \approx 8.3\text{B}
$$

The attention and linear-attention projections add about 6.9B more (this assumes the projection shapes used by Qwen3-Next), and the untied embedding and output head add about 2.0B. The vision tower is roughly another 0.5B.

![Parameter ledger: total versus per-token active parameters split into experts, token mixers and embeddings](/imgs/blogs/qwen3-5-397b-flagship-hybrid-moe-2.webp)

The estimate lands near 396B total and 17B active, matching the card. It also shows something the two headline numbers hide. Experts are about 97% of the stored parameters but only about half of the active ones. The dense parts, mostly the 60 token mixers, run on every token and make up most of the rest. Making the expert pool larger costs memory and almost no compute. Making the model wider costs both.

The sparsity trend across the family is easy to check from configs:

| Model | Layers | Experts, routed + shared | Active / total | Active share |
| --- | --- | --- | --- | --- |
| Qwen3-235B-A22B | 94 | 128, 8 + 0 | 22B / 235B | 9.4% |
| Qwen3-Next-80B-A3B | 48 | 512, 10 + 1 | 3B / 80B | 3.75% |
| Qwen3.5-397B-A17B | 60 | 512, 10 + 1 | 17B / 397B | 4.3% |

Every expert has to be resident, because any token may route to any of them. At BF16, 397B parameters are about 794 GB of weights. The card's serving commands for both vLLM and SGLang use tensor parallelism across 8 GPUs, which works out to roughly 99 GB of weights per GPU before any cache. The card does not name a GPU. The economics are those of every large MoE: cheap to run per token, expensive to hold. [Serving MoE models at scale](/blog/machine-learning/model-serving/serving-moe-models-at-scale) goes through the trade-offs.

## Native multimodality by early fusion

Qwen3-VL was a separate model line built around a language model. Qwen3.5 is described as natively multimodal: the announcement says it uses early text-vision fusion with expanded visual, STEM and video data, and the card calls it early fusion training on multimodal tokens.

The released config shows how pixels become tokens. The vision tower is a 27-layer ViT with width 1152 and 16 heads. It cuts an image into 16-pixel patches, merges each $2 \times 2$ block of patch features into one, and projects the result to width 4096, the same width as a text token embedding. For video, two consecutive frames are grouped by the temporal patch size of 2.

![A 1024 pixel image becoming a 64 by 64 patch grid, then a 32 by 32 grid of vision tokens in the same sequence as text](/imgs/blogs/qwen3-5-397b-flagship-hybrid-moe-5.webp)

Work one case through. A $1024 \times 1024$ image becomes a $64 \times 64$ grid of patches, or 4,096 patches. Merging $2 \times 2$ leaves $32 \times 32 = 1024$ vision tokens. Each covers a $32 \times 32$ pixel square. From that point the 60-layer stack treats them like any other position in the sequence. The preprocessor limits an image to between 65,536 and 16,777,216 pixels, which is 64 to 16,384 vision tokens.

Two details are worth noticing. First, `deepstack_visual_indexes` is empty, so intermediate ViT features are not injected into later language layers, as the DeepStack mechanism would do. Second, a single large image can cost as many tokens as a long document, so the linear layers' fixed-size memory is absorbing visual detail too.

Why would early fusion help? A model that learns language first and attaches vision later must map images into a representation space that was shaped without them. Training both from the start lets the two shape that space together. That is the standard argument, and it is plausible. The announcement does not offer an ablation that isolates it. It reports the combined result, which also includes more data, a different backbone and a new tokenizer.

On that tokenizer: the vocabulary grew from about 150k to about 250k entries (151,936 in Qwen3-Next, 248,320 padded here), alongside coverage rising from 119 to 201 languages and dialects. The announcement says the larger vocabulary improves encoding and decoding efficiency by 10 to 60% across most languages, meaning fewer tokens for the same text. That is a real saving for non-English workloads and it is separate from any model speed-up.

## How fast is it, and why

The announcement's sentence is specific. At 32k and 256k context, decoding throughput is 8.6x and 19.0x that of Qwen3-Max, with comparable performance. Against Qwen3-235B-A22B it is 3.5x and 7.2x.

![Reported decode throughput multiples against Qwen3-Max and Qwen3-235B-A22B at 32k and 256k context](/imgs/blogs/qwen3-5-397b-flagship-hybrid-moe-4.webp)

These are two points at two context lengths, not a range you can interpolate with confidence. No hardware, batch size, precision or speculative-decoding setting is attached to them.

The second comparison is the more informative one, because Qwen3-235B-A22B is a model with published shapes. Active parameters fall from 22B to 17B, a factor of only about 1.3. That leaves roughly 2.7x at 32k and 5.6x at 256k to be explained by everything else: linear attention in three layers out of four, far fewer key-value heads, multi-token prediction and engineering in the serving stack. The decomposition is crude, since throughput is not proportional to active parameters, but it says that most of the gain does not come from the sparser MoE. The growth with context length points at the attention design.

Multi-token prediction deserves a sentence. The model carries an extra prediction layer that drafts tokens ahead, which the main model then verifies, a form of speculative decoding with no separate draft model. The card's vLLM command uses 2 speculative tokens and the SGLang command uses 3 steps. The gain depends on how often drafts are accepted, which varies by workload, and the card publishes no acceptance rate.

For a deployment built to push this further, see the [TokenSpeed record on this model](/blog/machine-learning/inference-frameworks/tokenspeed-580-tps-qwen3-5-hybrid-mamba-blackwell).

Context length is 262,144 tokens natively and extensible to 1,010,000 with RoPE scaling such as YaRN. The hosted Qwen3.5-Plus ships with 1M by default. The card also advises keeping at least 128K of context to preserve thinking quality.

## Training infrastructure and RL

This is where the announcement says the most about method, and it is still brief.

**Multimodal pretraining.** The team decouples the parallelism strategy for the vision and language parts and overlaps computation across them, using the sparse activations. The result is near 100% training throughput compared with a pure-text baseline on mixed text, image and video data. Read that carefully: it is a statement about speed of training, that adding vision did not slow the pipeline down. It says nothing about whether vision tokens cost language quality per token.

**FP8 training.** Activations, MoE routing and matrix multiplications run in FP8, with runtime monitoring that keeps sensitive layers in BF16. The reported effect is about 50% lower activation memory and more than 10% speed-up. The announcement says the pipeline scales stably to tens of trillions of tokens. It does not state the total pretraining token count.

**Asynchronous RL.** Agent rollouts spend much of their time waiting on tools, so a synchronous loop leaves training GPUs idle. The framework fully disaggregates training from inference, and lists FP8 end to end, rollout router replay, speculative decoding and multi-turn rollout locking. Rollout router replay is the interesting one for an MoE: replaying the router's choices from the rollout at training time keeps the training forward pass on the same experts the sample was generated with. The stated outcome is a 3x to 5x end-to-end speed-up, with support for million-scale agent scaffolds and environments.

**What the RL targeted.** The team writes that post-training gains over Qwen3 come mainly from scaling up RL tasks and environments, raising their difficulty and generality rather than optimising particular metrics. The supporting plot averages each model's rank over five agent benchmarks: BFCL-V4, VITA-Bench, DeepPlanning, Tool Decathlon and MCP-Mark. The reward design, environment mix and algorithm are not given, and detailed scaling results are deferred to the upcoming report.

## Results

### Base model

The most useful table for judging the architecture is the base-model one, because post-training recipes are not mixed into it. These are vendor-run numbers.

| Benchmark (base models) | Qwen3-235B-A22B | DeepSeek-V3.2 | K2 | Qwen3.5-397B-A17B |
| --- | --- | --- | --- | --- |
| MMLU-Pro | 67.73 | 62.82 | 67.64 | 76.01 |
| SuperGPQA | 42.84 | 43.46 | 44.86 | 57.96 |
| GPQA | 47.47 | 44.16 | 46.78 | 54.64 |
| GSM8K | 91.17 | 89.12 | 92.12 | 93.71 |
| MultiPL-E | 65.94 | 61.88 | 70.64 | 79.39 |
| SWE-agentless | 31.77 | 34.67 | 28.54 | 43.26 |
| C-Eval | 91.82 | 90.48 | 91.82 | 91.82 |

The gains are large on knowledge-heavy and coding rows and vanish on saturated ones. The announcement adds that the model matches the Qwen3-Max base model, which has more than 1T parameters, but that comparison is not in the table. This table cannot say how much of the gain is architecture and how much is data, since both changed.

### Post-trained model

![Official model card benchmark chart for Qwen3.5-397B-A17B](/imgs/blogs/qwen3-5-397b-flagship-hybrid-moe-fig1.webp)

*Benchmark chart linked from the Qwen3.5-397B-A17B model card (credit: Qwen Team; the card is released under Apache 2.0). Downscaled, otherwise unchanged.*

| Benchmark | Qwen3-Max-Thinking | Claude 4.5 Opus | Gemini-3 Pro | GPT-5.2 | Qwen3.5-397B-A17B |
| --- | --- | --- | --- | --- | --- |
| MMLU-Pro | 85.7 | 89.5 | 89.8 | 87.4 | 87.8 |
| HLE | 30.2 | 30.8 | 37.5 | 35.5 | 28.7 |
| LiveCodeBench v6 | 85.9 | 84.8 | 90.7 | 87.7 | 83.6 |
| SWE-bench Verified | 75.3 | 80.9 | 76.2 | 80.0 | 76.4 |
| Terminal-Bench 2 | 22.5 | 59.3 | 54.2 | 54.0 | 52.5 |
| TAU2-Bench | 84.6 | 91.6 | 85.4 | 87.1 | 86.7 |

| Vision benchmark | Qwen3-VL-235B-A22B | Gemini-3 Pro | GPT-5.2 | Qwen3.5-397B-A17B |
| --- | --- | --- | --- | --- |
| MMMU-Pro | 69.3 | 81.0 | 79.5 | 79.0 |
| MathVision | 74.6 | 86.6 | 83.0 | 88.6 |
| OCRBench | 87.5 | 90.4 | 80.7 | 93.1 |
| OSWorld-Verified | 38.1 | n/a | 38.2 | 62.2 |
| VideoMMMU | 80.0 | 87.6 | 85.9 | 84.7 |

I counted wins and losses across every row of the card's two tables that has both numbers, using the first value where a cell lists two.

| Qwen3.5 against | Language: wins / losses / ties | Vision: wins / losses / ties |
| --- | --- | --- |
| Previous Qwen (Max-Thinking, VL) | 28 / 9 / 3 | 44 / 0 / 0 |
| Kimi K2.5 | 25 / 12 / 0 | 29 / 7 / 0 |
| Claude 4.5 Opus | 13 / 27 / 0 | 34 / 3 / 0 |
| Gemini-3 Pro | 17 / 23 / 0 | 23 / 15 / 1 |
| GPT-5.2 | 15 / 25 / 0 | 26 / 9 / 0 |

This supports a narrower and more useful statement than "best at everything". The vision claim against Qwen3-VL holds on every listed row. "Parity with Qwen3" in language mostly holds, with losses concentrated in competition maths (HMMT, AIME26, IMOAnswerBench), HLE and LiveCodeBench, where it is below Qwen3-Max-Thinking. Against the closed frontier models it is competitive but usually behind on language, and usually ahead on the vision rows.

Three footnotes change how to read particular cells.

- **BrowseComp is 69.0 or 78.6.** The first uses simple context folding at 256k. The second uses the discard-all strategy that DeepSeek-V3.2 and Kimi K2.5 use. A nearly 10-point gap from context management alone shows that an agent score belongs to the model plus its harness.
- **Code interpreter.** BabyVision (52.3) and V* (95.8) are reported with a code interpreter enabled. Without it they are 43.3 and 91.1.
- **MathVision prompting.** Qwen3.5 uses a fixed prompt, while other models get the higher of two formats.

The two primary sources also disagree on one point: for Qwen3-VL on SLAKE and PMC-VQA the card lists 72.5 and 56.1, the announcement republication 54.7 and 41.2. I used the card, and Qwen3.5 wins those rows either way.

## The smaller siblings

The same design was released at smaller sizes: 122B-A10B, 35B-A3B and a dense 27B on 2026-02-24, then dense 9B, 4B, 2B and 0.8B on 2026-03-02.

![Official model card benchmark chart for the Qwen3.5 122B, 35B and 27B models](/imgs/blogs/qwen3-5-397b-flagship-hybrid-moe-fig2.webp)

*Benchmark chart for the mid-size Qwen3.5 models, linked from their model cards (credit: Qwen Team; the cards are released under Apache 2.0). Downscaled, otherwise unchanged.*

For most teams these are the practical entry point, since the flagship's weight footprint rules out small deployments. The [Qwen family timeline](/blog/machine-learning/frontier-models/qwen-model-family-timeline) places all of them, and [Inside Qwen3.8-Next](/blog/paper-reading/large-language-model/qwen3-8-next-architecture-design) covers where the architecture went afterwards, including a replacement for the quadratic fourth layer.

## Critique

**What is strong.** The release is unusually checkable for a flagship. The weights and config are public under Apache 2.0, the card states the layer layout in one line, and the parameter counts reconstruct from the config. The base-model table is a fair thing to publish and shows large gains over comparable open base models. The integration did not visibly break anything: a model with 45 linear-attention layers and a sparse MoE posts strong vision, long-context and agent rows. The infrastructure section is concrete about what made it affordable.

**What is weak.**

- **No ablations.** Nothing isolates early fusion from extra data, or the 3:1 ratio from other ratios. The ratio is inherited from Qwen3-Next, and the depth and width change with it here.
- **The speed claim lacks conditions.** Two multiples without hardware, batch size or MTP setting cannot be reproduced. Measure your own.
- **Long context is not clearly better.** On AA-LCR, Qwen3.5 scores 68.7, equal to Qwen3-Max-Thinking and below Claude 4.5 Opus at 74.0. LongBench v2 is 63.2, above Qwen3-Max-Thinking (60.6) and below Gemini-3 Pro (68.2). Cheaper long context is shown. Better long context recall is not.
- **The efficiency sentence is easy to over-read.** Near 100% is training throughput, not a measured claim of zero quality cost from multimodality.
- **RL is a description, not a method.** "Million-scale" environments says nothing about what they are or how reward is computed.
- **All numbers are vendor-run.** Competitor scores may come from different harnesses and settings.

**What is load-bearing and might not transfer.** The speed advantage depends on an inference engine with good Gated DeltaNet kernels and hybrid cache handling. The agent scores depend on context strategy and tool setup. The memory advantage is real only when contexts are long. On short, bursty traffic, the 794 GB of weights dominates everything else.

**What would change my mind.** I currently read Qwen3.5 as strong evidence that these ideas compose, and weak evidence about which of them produced the gains. A technical report with an ablation that holds data fixed and compares early fusion against a vision tower attached after pretraining would settle the fusion question. In the other direction, if independent long-document recall tests showed the hybrid falling clearly behind a dense-attention model of similar active size, I would stop treating 3:1 as free.

## What I would do with it

1. **Benchmark at your own context length.** Run 8k, 64k and 256k on your hardware with MTP on and off.
2. **Probe exact recall.** Bury identifiers, table cells and image details deep in long inputs and ask for them verbatim.
3. **Treat context pruning as a tunable.** The BrowseComp gap shows how much it matters for agents.
4. **Switch thinking per request.** Set `enable_thinking` to false for extraction and lookup, and do not carry earlier thinking blocks in multi-turn history.
5. **Choose the size honestly.** If you cannot keep eight large GPUs busy, start with 35B-A3B or 27B, or use the hosted API.

## References

- Qwen Team, [Qwen3.5: Towards Native Multimodal Agents](https://qwen.ai/blog?id=qwen3.5), February 2026. Text read from the [Alibaba Cloud Community republication](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894).
- [Qwen3.5-397B-A17B model card, config and LICENSE](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) (Apache 2.0).
- [Qwen repository on GitHub](https://github.com/QwenLM/Qwen3.5) for release dates of the series.
- Yang, Kautz and Hatamizadeh, [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464).
- Qiu et al., [Gated Attention for Large Language Models](https://arxiv.org/abs/2505.06708).
- Related on this blog:
  - [Qwen3-Next: hybrid attention and ultra-sparse MoE](/blog/machine-learning/frontier-models/qwen3-next-hybrid-attention-ultra-sparse-moe)
  - [Qwen3 technical report](/blog/machine-learning/frontier-models/qwen3-technical-report)
  - [Inside Qwen3.8-Next](/blog/paper-reading/large-language-model/qwen3-8-next-architecture-design)
