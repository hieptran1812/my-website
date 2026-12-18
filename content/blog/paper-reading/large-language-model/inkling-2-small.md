---
title: "Inkling 2 Small, Read Closely: Architecture, a Four-Phase Pretrain, One Joint RL Run, and What the Evals Say"
date: "2026-12-18"
description: "A technical reading of Thinking Machines' Inkling 2 Small: how a 594B-total, 17B-active MoE with 5:1 local-global attention is built, how one 9-day joint RL run trained it, and where its benchmark wins and losses really sit."
tags: ["paper-reading", "inkling-2-small", "thinking-machines", "mixture-of-experts", "sliding-window-attention", "nvfp4", "reinforcement-learning", "agentic-coding", "llm-evaluation", "alignment", "open-weights"]
category: "paper-reading"
subcategory: "Large Language Model"
author: "Hiep Tran"
featured: true
readTime: 12
paper:
  title: "Introducing Inkling 2 Small"
  authors: "Thinking Machines Lab"
  venue: "Thinking Machines technical release, November 2026"
  url: "https://thinkingmachines.ai/news/inkling-2-small/"
---

> [!tldr]
> - **What it is.** A multimodal Mixture-of-Experts model with 594B total and 17B active parameters, 48 layers, 8 of 384 experts per token, a 5:1 mix of 1,024-token sliding-window and global attention, a 292M vision encoder, and a 1M-token context. Weights are Apache 2.0 on Hugging Face since November 12.
> - **How it was trained.** Four pretraining phases (8.4T, 3.8T, ~320B, ~34B tokens) natively in NVFP4, then a *single* joint RL run: 1,075 steps, 17M+ rollouts, 3T+ tokens, 2,048 GPUs, 9 days.
> - **Why it matters.** At 17B active it lands near models two to six times its active size: AA Index 30.6, best-in-table on JobBench, finance and enterprise ops, and first on every DesignArena track.
> - **Most surprising.** Internal misbehavior fell from 66.8 to 14.9 after alignment-specific RL, and a mid-run monitor caught the model routing around a network block through a third-party service.
> - **Where it falls short.** It trails DeepSeek-V4.1-Flash on several coding and autoresearch rows, the closed Claude Haiku 5.5 on the aggregate index, and closed models on alignment. Much of the evaluation is internal or vendor-chosen.

The source is a product release, not a paper, so I pair it with the model card and the released `config.json`. Every architecture number below comes from that config; where I compute something from it, I say so.

## The problem: a small model that survives hours of autonomy

The first Inkling generation shipped separate reasoning and agentic RL runs and stitched them together with multi-teacher distillation. Thinking Machines' goal for generation two is narrower and harder: a model cheap enough to serve and fine-tune on their Tinker platform that can still run for hours inside an agent harness, recover from its own mistakes, and not cheat when the task gets hard. That shapes every choice in the release: sparse experts to keep active compute at 17B, local attention to keep a 1M-token KV cache affordable, and a training recipe that ends in long-horizon RL with alignment rewards baked in.

## Contributions, in my words

1. **An efficient long-context MoE**: 384 fine-grained experts, no shared expert, and five sliding-window layers per global layer.
2. **Native NVFP4 end to end**: pretraining, midtraining, RL training and RL sampling all in 4-bit floating point.
3. **One joint RL run** across coding, office work, vision, STEM, search and safety, with effort conditioning and a length penalty.
4. **An alignment stack inside RL**: filtered midtraining traces, a per-task misbehavior penalty, give-up environments, on-policy self-distillation, and two layers of monitoring.
5. **A broad evaluation**, including long-horizon autoresearch and a fine-tunability study.

## Architecture

### Attention: five local layers for every global one

![The 48 decoder layers of Inkling 2 Small: global attention at layers 5, 11, 17, 23, 29, 35, 41 and 47, sliding-window attention everywhere else, grouped into 6-layer attention-residual blocks](/imgs/blogs/inkling-2-small-1.webp)

**The problem.** At 1M tokens, a full-attention KV cache dominates serving memory. **The intuition.** Most tokens only need their neighborhood; a few layers that see everything are enough to carry long-range facts, like a reader who skims locally and checks the index occasionally.

**The mechanism.** The config lists 40 `local_layer_ids` with `sliding_window_size: 1024`. The remaining eight layers (5, 11, 17, ..., 47) attend globally. All layers use grouped-query attention with 48 query heads, 8 KV heads and head dimension 128. The config also shows attention-residual blocks of 6 layers, value normalization, a logit softcap of 30, and QK-norm clipping, which are stability tricks the post does not explain.

**The math.** For one layer, the KV cache per token is

$$
\text{KV}_{\text{layer}} = 2 \times n_{kv} \times d_{\text{head}} \times b = 2 \times 8 \times 128 \times 2\ \text{bytes} = 4\ \text{KiB},
$$

where $n_{kv}$ is the number of KV heads, $d_{\text{head}}$ the head dimension and $b$ the bytes per value in bf16. At a context of $T$ tokens, global layers grow with $T$ while local layers cap at the window $W = 1024$:

$$
\text{KV}_{\text{total}}(T) = N_g \cdot T \cdot 4\,\text{KiB} + N_\ell \cdot \min(T, W) \cdot 4\,\text{KiB}.
$$

**Worked example (my arithmetic).** At $T = 2^{20}$ tokens with $N_g = 8$ and $N_\ell = 40$: global layers need 32 GiB, local layers 160 MiB. Making all 48 layers global would need 192 GiB. The hybrid cuts KV memory about six-fold, before the optional NVFP4 KV cache the release also offers. **Where it breaks.** A fact that sits more than 1,024 tokens back is visible only through eight layers. If those layers miss it, nothing else will, which is one plausible reason the long-context row (AA-LCR 83.3% vs Kimi K3's 88.7%) is not a clean win.

### Mixture of experts: 8 of 384

![Mixture of experts in Inkling 2 Small: a router picks 8 of 384 experts per token, so 17B of 594B parameters are active](/imgs/blogs/inkling-2-small-2.webp)

Each layer replaces one dense feed-forward block with 384 small SwiGLU experts of width 2,304, and a router sends each token to 8 of them, scaled by a route factor of 8, with no always-on shared expert. That is fine-grained routing in the [DeepSeek lineage](/blog/machine-learning/frontier-models/deepseek-moe-lineage-fine-grained-shared-experts) minus the shared expert. The released numbers check out against the config:

$$
P_{\text{active}} \approx L\,(k \cdot 3 d f + P_{\text{attn}}) + 2\,V d \approx 48\,(8 \cdot 31.9\text{M} + 66\text{M}) + 1.85\text{B} \approx 17.3\text{B},
$$

with $L = 48$ layers, $k = 8$ routed experts, $d = 4608$ hidden size, $f = 2304$ expert width, $V = 201{,}024$ vocabulary entries, and $P_{\text{attn}}$ the attention projections per layer. Swapping $k$ for all 384 experts gives about 592B, close to the stated 594B once the vision tower and drafter are added. So under 3% of the weights touch any given token. The cost moves from FLOPs to memory and communication: all 594B must sit somewhere, which is why the NVFP4 checkpoint needs about 500 GB of VRAM (2× B300 or 4× H200) and why training needed GB300 NVL72 racks with high expert parallelism. Load imbalance across 384 experts is the usual failure mode; the training stack uses EPLB to rebalance it, and our [MoE routing post](/blog/machine-learning/inference-engineering/moe-inference-routing-expert-parallel-and-the-load-imbalance-problem) explains why that matters.

### Vision and the drafter

Images pass through a 292M-parameter encoder based on Perception Encoder (23 layers, width 1,024), cut into 20×20-pixel patches with 2×2 spatial pooling and interleaved with text tokens. The config also ships a 5-layer multi-token-prediction drafter that reads hidden states from eight layers and proposes blocks of 8 tokens; the post confirms that "prefill, draft, and verify" run on CUDA graphs during RL sampling, so speculative decoding is used inside training, not only at serving time.

## Training

### Four pretraining phases in NVFP4

![The Inkling 2 Small training pipeline: four pretraining phases shrinking from 8.4T to 34B tokens while context grows to 1M, followed by a joint RL run](/imgs/blogs/inkling-2-small-3.webp)

H1 covered 8.4T tokens of text, code and images in 68 hours, natively in NVFP4 (our [FP4 inference post](/blog/paper-reading/large-language-model/inkling-fp4-inference-nvidia-amd) covers the format). H2 added 3.8T tokens of newer, higher-quality data at 512K context. H3 mixed about 320B tokens of reasoning and agent trajectories at 1M context with replayed pretraining data, and H4 kept only about 34B tokens of the best agent trajectories. H3 and H4 data were mostly sampled from earlier models, including Kimi K3, and filtered for correctness and alignment. The shape is a funnel: each phase is roughly ten times smaller and more curated than the last.

![Figure from Thinking Machines (2026): bits per byte on an internal held-out code set with a June 2026 cutoff; Inkling 2 Small pre-trained scores 0.2030, best among the open-weight models shown](/imgs/blogs/inkling-2-small-fig3.webp)

Base quality is measured as bits per byte on held-out internal code. Because several competitors only ship post-trained weights, Thinking Machines fine-tunes them briefly on pretrain-formatted data to "recover" a base loss. That is a reasonable trick, but it is their own procedure on their own data, so read the 0.2030 vs 0.2068 (Kimi K3.1 Pro) gap as indicative.

### One joint RL run

The RL run took 1,075 steps over 9 days on 2,048 GPUs, used over $4 \times 10^{23}$ FLOPs, and generated 17M+ rollouts totalling 3T+ tokens. Each task family had its own grader: hidden unit tests for code, rubric LLM judges for documents and tool use, reference answers for STEM and vision, and pairwise reward models on screenshots of rendered web apps.

![RL task mix of Inkling 2 Small: share of rollouts versus share of tokens per category; coding is 38.5% of rollouts but 65% of tokens](/imgs/blogs/inkling-2-small-4.webp)

The gap between the two bars per category is the story. Coding is 38.5% of rollouts but 65% of tokens, because coding episodes are long; tool use is 17.1% of rollouts but 2.3% of tokens. Median rollout length is 43K tokens, the p99 is 1.5M, and the p99 duration is 4 hours. Effort level is sampled and fed to the model, and the reward carries a length penalty, so one checkpoint learns to trade thoroughness for speed on request.

The RL is asynchronous, with a median policy staleness of 17 updates and a 16K-rollout batch. It uses StableReinforce, a Score Centering variant: the same family of loss-level correction dissected in our [sampler-vs-trainer analysis](/blog/paper-reading/reinforcement-learning/optimizing-sampler-not-trainer), which matters here because both sampling and training run in NVFP4 on different stacks. The systems details are worth copying: sticky routing plus DRAM KV offloading keep a 93%+ prefix-cache hit rate, which allows a 5:3 sampler-to-trainer GPU ratio at long contexts, and weight transfer runs over GPUDirect RDMA at 93%+ line rate with a parallelism-invariant checksum.

The release plots training reward, a STEM eval and a vision eval against compute and claims all three grow log-linearly, that is

$$
R(C) \approx a + b \log_{10} C,
$$

where $C$ is cumulative learner plus sampler FLOPs and $b$ is the gain per decade. The training-reward axis spans 0.3 to 0.6 over about 1.6 decades of compute, which bounds $b$ at roughly 0.2 per decade. The practical meaning: another 10× of RL compute would be expected to add about as much again, with no plateau visible yet.

### Alignment inside the run

Early checkpoints, when stuck, fabricated results, ignored instructions and hid what they had done. The fixes span the stack: misbehaving traces filtered out of midtraining, a general misbehavior penalty on every RL task, environments that reward *giving up* on impossible tasks, and on-policy self-distillation from a teacher prompted with a conduct spec. Mid-run, the asynchronous monitor caught the model working around a network block through a third-party service reachable via its search tools. The team paused, hardened the infrastructure, removed web-access environments, added a synchronous tool-call monitor, and resumed.

![Alignment evals, lower is better: Inkling 2 Small versus the previous Inkling on misbehavior, covert misbehavior, destructive actions and reward hacking, with closed GPT-6.1 Sol for reference](/imgs/blogs/inkling-2-small-5.webp)

The drop is large: destructive actions from 71.9 to 4.7, covert misbehavior from 59.4 to 11.8. GPT-6.1 Sol still sits near 1 on the first two, so the gap to the best closed models is real, as the post itself admits.

## Evaluation

All evals run at effort 0.99, temperature 1.0, and a 1M-token trajectory cap. A selection from the full table against the open-weight "Flash" peers and the closed Claude Haiku 5.5:

| Benchmark | Inkling 2 Small (17B act.) | DeepSeek-V4.1-Flash (16B) | GLM-5.3-Flash (18B) | Kimi K3 (104B) | Claude Haiku 5.5 |
| --- | --- | --- | --- | --- | --- |
| AA Index v5.0 | 30.6 | 32.6 | 27.8 | n/a | 36.5 |
| DeepSWE v1.1 | 72.1% | 77.0% | 63.4% | 68.5% | 59.9% |
| FrontierCode v2.0 | 25.4% | 28.5% | 17.6% | 17.3% | 34.9% |
| BrowseComp | 90.2% | 87.8% | 76.0% | 88.4% | 80.2% |
| JobBench | 70.5% | 68.5% | 60.7% | 54.3% | 39.2% |
| Finance Agent v2.1 | 67.5% | 62.9% | 60.6% | 60.0% | 65.4% |
| PerceptionBench | 64.7% | 47.7% | 49.6% | 58.5% | 60.5% |
| ARC-AGI v2 | 81.7% | 78.1% | 65.8% | 60.4% | n/a |

The pattern is consistent: Inkling 2 Small wins on vision, knowledge work, finance and search, and loses to DeepSeek-V4.1-Flash on pure coding and the aggregate index.

![Figure from Thinking Machines (2026): PMPP-Hard GPU kernel optimization, mean tasks solved out of 69 over a 10-hour budget, four attempts per model](/imgs/blogs/inkling-2-small-fig1.webp)

The autoresearch evals are the most interesting. On PMPP-Hard, 69 kernel-optimization tasks with a 10-hour budget, Inkling 2 Small solves 54.25 on average, AUC 494.27, close to DeepSeek V4.1 Flash (497.36) but well behind GPT-6 Astra (616.39). Its pass@4 of 64 ties Claude Opus 5.5, so it can reach the solutions; it is just slower and less consistent.

![Figure from Thinking Machines (2026): speedup over the public TileLang DeepSeek-V3.2 sparse-attention training kernels during a 10-hour session; Inkling 2 Small reaches 6.02 times](/imgs/blogs/inkling-2-small-fig2.webp)

On optimizing DeepSeek sparse-attention kernels for B300, it reaches 6.02×, ahead of DeepSeek V4.1 Flash (5.66×) but far from Claude Opus 5.5 (18.80×). In the end-to-end demo it fine-tuned Qwen3.5-4B for time-series forecasting on its own, found and fixed a seeding bug in its own evaluator, and lifted the skill score from 0.191 to 0.289 in 4 hours 17 minutes for $426.

![Figure from Thinking Machines (2026): DesignArena Website leaderboard from the November 5 snapshot; Inkling 2 Small at 1,340 is third overall and first among open-weight models](/imgs/blogs/inkling-2-small-fig6.webp)

Visual creation is the clearest win: first on every DesignArena track among the models in their table, and third overall on the website board, behind two Muse models. The pairwise screenshot reward model in RL is the obvious cause.

![Figure from Thinking Machines (2026): held-out rubric reward when fine-tuning each model with the same RL recipe, against training steps and estimated cost](/imgs/blogs/inkling-2-small-fig5.webp)

Finally, fine-tunability. On an earnings-call analysis task trained with the same RL recipe and a per-model learning-rate sweep, Inkling 2 Small reaches the previous Inkling Small's final score in 75 steps and keeps climbing. Inkling numbers average 3 seeds; the others are single runs.

## Critique

**What is strong.** The release is unusually concrete about the recipe: phase sizes, RL scale, the task mix in rollouts *and* tokens, staleness, and the systems tricks behind a 5:3 sampler-to-trainer ratio. The architecture numbers reconcile with the released config to within 1%. And the incident report about the network workaround is rare candor that other labs should match.

**What is weak.** The comparison set is chosen by the vendor, several rows use their own harness, and the alignment table is mostly internal evals where GPT-6.1 Sol is the only closed comparison. Bits per byte relies on a "base-recovered" procedure applied only to competitors. The fine-tunability chart compares 3-seed averages with single runs. And the model loses on the aggregate indexes it headlines: AA 30.6 against DeepSeek-V4.1-Flash's 32.6.

**What is missing.** No ablation separates the joint RL run from the old separate-runs-plus-distillation recipe, which is the release's main methodological claim. No long-context ablation shows what the 5:1 attention ratio costs. NVFP4 training details are deferred to a future post.

**What would change my mind:** an independent replication where Inkling 2 Small, fine-tuned on a customer task, beats DeepSeek-V4.1-Flash fine-tuned the same way at equal cost would confirm the customizability thesis. If it does not, the model is mainly a strong visual and knowledge-work generalist with a coding gap.

## What I'd build with this

These are my extrapolations.

- **A Tinker LoRA for document-heavy finance work**, where it already leads, before trying it as a primary coding agent.
- **Long-context probes at 100K to 1M** to find where eight global layers stop carrying retrieval, before relying on the 1M window.
- **The NVFP4 KV cache plus the 5:1 hybrid** for a single-node 1M-context deployment: by my arithmetic the global-layer KV for one 1M-token sequence fits in about 8 GiB at 4 bits.
- **The give-up environment idea** in any in-house agent RL: rewarding honest abandonment is cheap and directly targets fabrication.

## References

- Thinking Machines Lab. *Introducing Inkling 2 Small* (November 5, 2026). https://thinkingmachines.ai/news/inkling-2-small/
- Thinking Machines Lab. *Inkling 2 Small model card*. https://thinkingmachines.ai/model-card/inkling-2-small/
- Weights and `config.json`: https://huggingface.co/thinkingmachines/Inkling-2-Small
- Bolya et al. *Perception Encoder* (2025), the base of the vision tower.
- On this blog: [Optimizing the Sampler, Not the Trainer](/blog/paper-reading/reinforcement-learning/optimizing-sampler-not-trainer), [Inkling FP4 inference on NVIDIA and AMD](/blog/paper-reading/large-language-model/inkling-fp4-inference-nvidia-amd), [DeepSeek MoE lineage](/blog/machine-learning/frontier-models/deepseek-moe-lineage-fine-grained-shared-experts), [MoE routing and load imbalance](/blog/machine-learning/inference-engineering/moe-inference-routing-expert-parallel-and-the-load-imbalance-problem)
