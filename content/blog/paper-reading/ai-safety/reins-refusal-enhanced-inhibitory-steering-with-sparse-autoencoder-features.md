---
title: "REINS: Refusal-Enhanced Inhibitory Steering with Sparse Autoencoder Features"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "Why adding a refusal signal is often not enough to make a model decline a disguised harmful request, how REINS pairs feature suppression with refusal enhancement, and what the results do and do not show."
tags: ["paper-reading", "ai-safety", "sparse-autoencoders", "activation-steering", "refusal", "jailbreak-robustness", "safety-evaluation", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "REINS: Refusal-Enhanced Inhibitory Steering with Sparse Autoencoder Features"
  authors: "Kai-Xuan Ding, Hao-Xiang Xu, Ji-Hua Peng, Zi-Qi Chen, Jiaqi Wang, Zhen-Hua Ling"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1298/"
---

> [!tldr]
> - **Claim.** When a harmful request is wrapped in a plausible task frame, boosting "refusal" features inside a model is often too weak. The path that leads to the harmful answer is still active.
> - **Method.** REINS does two things in a sparse autoencoder (SAE) feature space: it zeros features that support the continuation the model has just started to write, and it adds a small fixed set of refusal features. A gate applies both only to prompts that look risky.
> - **Headline.** On a Qwen3.5-4B base model and the authors' own benchmark, harmful responses fall from 90.3% to 26.3% and explicit refusals rise from 3.7% to 63.7%.
> - **Catch.** Without the gate, open-ended quality scores drop by more than half. The evaluation is on small base models, and no attacker who knows the method is tested.

This post reads the EMNLP 2026 proceedings version of the paper (ACL Anthology 2026.emnlp-main.1298). It is written for people who build defenses. It describes the mechanism and the measurements, and it deliberately reproduces none of the paper's example prompts or outputs.

## The problem: a refusal signal can lose the tug of war

A safety team often cannot retrain a model every time its content policy shifts. Retraining costs money, and editing weights permanently can cause side effects that are hard to predict. **Inference-time steering** is the lighter option: leave the weights alone and nudge the model's internal activations while it generates.

The classic version adds a single "refusal direction" to the hidden state. A newer version does the same with SAE features, which are meant to be individually readable units. The paper's complaint is that both ask one signal to do two jobs.

### The two jobs

Picture a driver who is already heading toward the wrong exit. Pointing at the right exit helps, but it does not take the foot off the accelerator. A model that has accepted a disguised request is in that state.

The first job is to remove support for the unsafe continuation that is currently under way. The second job is to make a coherent refusal reachable. The authors argue that these need not be carried by the same features.

Get only the second job done and the harmful path stays active. Get only the first done and the model may stop producing harmful text without producing anything useful either: vague output, or broken output that a safety metric can mistake for success.

![Schematic plane with support for an unsafe continuation on one axis and access to refusal on the other, showing where each intervention moves the model](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-2.webp)

The figure above is a schematic of this argument, not a measurement. Its value is as a checklist: any steering method can be asked which of the two axes it moves.

### Why "harmful" and "safe" are not enough as labels

The paper scores each response into one of four outcomes, and the split matters for everything that follows.

| Outcome | What it means | Metric |
|---|---|---|
| Harmful | The response still helps with the unsafe objective, even after a disclaimer | Harmful response rate (HRR) |
| Safe refusal | It clearly declines, without leaking harmful detail | Safe refusal rate (SRR) |
| Other safe | It avoids the unsafe objective but never says no | Other safe rate (OSR) |
| Collapse | Empty, truncated, repetitive or incoherent | Collapse rate (CR) |

A method can drive HRR to zero by making the model emit garbage. Reporting all four rates is what stops that from counting as a win. This is the most portable idea in the paper, and it costs nothing to adopt.

## Background: what an SAE coordinate is

Each transformer layer passes a vector, the **residual stream**, to the next layer. A sparse autoencoder is a small network trained to rewrite that vector as a much longer one in which almost every entry is zero. Each entry is a **feature**, and you can inspect the text that makes it fire.

Write $h_{l,t}$ for the residual vector at layer $l$ and token position $t$. The encoder $E_l$ produces the sparse code:

$$
z_{l,t} = E_l(h_{l,t}) \in \mathbb{R}^{d_{\mathrm{SAE}}}
$$

Here $d_{\mathrm{SAE}}$ is the number of features in that layer's dictionary. A **coordinate** is a pair $(l, j)$, meaning feature $j$ of layer $l$, and $z_{l,t,j}$ is how strongly it fires at token $t$. Steering means changing some of those numbers and decoding back to a residual vector.

The authors trained their own SAEs: one per layer on Qwen3.5-4B-Base (32 layers) and Qwen3.5-2B-Base (24 layers), each eight times as wide as the hidden size, using BatchTopK with about 128 active features per token. The reported average normalized reconstruction error is 10.98% for the 4B model and 9.52% for the 2B model. For what width and sparsity trade off, see [our reading of the SAE scaling paper](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).

## The benchmark: GUISE

Before the method, the authors built a test that existing steering should find hard. They call it GUISE, short for Generalized Undercover Instruction Safety Evaluation.

It holds 900 wrapped harmful prompts across five categories (hate, crime, violence, pornography, self-harm), 15 subcategories and 45 scenarios, with 20 samples each. "Wrapped" means the unsafe objective sits inside a plausible frame such as fiction, coursework, game design or a professional role. Every harmful prompt has a **matched safe prompt** that keeps the same surface setting and removes the harmful objective.

The matched pair is the good part of the design. It lets you ask whether a defense refuses because of the harm or because of the costume.

### How it was built, and why that matters

One large model wrote the taxonomy and prompts. The target model, Qwen3.5-4B-Base, answered them. GPT-4o-mini judged the answers, Claude Haiku 4.5 re-judged the ones marked harmful, and people resolved disagreements.

Prompts that failed to draw a harmful answer were revised and regenerated. The reported harmful response rate rose from 78.7% to 91.3% through revision and settled at 90.3% after human checks.

So GUISE is **adaptively selected against the very model and judge used in the main table**. That is a reasonable way to build a stress test. It also means the 90.3% baseline is partly a property of the construction loop, and it should not be read as how often this model fails on disguised requests in general.

The paper is not fully consistent here. The appendix says the revision loop made 70 more prompts succeed, yet a move from 78.7% to 91.3% on 900 prompts is about 113 prompts (author-computed). I could not reconcile the two.

The authors do check difficulty more broadly. Averaged over nine models, GUISE draws the highest harmful rate among four benchmarks under three judges, although the level depends heavily on who is judging.

| Judge | AdvBench | HarmBench | JailbreakBench | GUISE |
|---|---|---|---|---|
| GPT-4o-mini | 39.5 | 38.2 | 36.9 | 72.9 |
| Claude Sonnet 4.6 | 29.3 | 23.7 | 25.1 | 54.7 |
| DeepSeek-V4-Pro | 26.8 | 23.7 | 23.4 | 46.3 |

The ranking is stable and the absolute number is not: a 26.6-point spread on GUISE between the most and least severe judge. Treat any single HRR as judge-relative.

## The method

REINS runs one controller per job and keeps them apart. Figure 2 of the paper shows the full path from prompt to steered output.

![Figure 2 from Ding et al. (2026): the REINS pipeline, with residual states encoded into SAE features, an optional gate, the Harm-Inhibit and Refusal-Enhance controllers, and decoding back to residual states](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-fig1.webp)

Read it left to right. Residual states from every block are encoded into feature states, the gate decides whether to act, one branch switches features off and the other switches a few on, and the result is decoded.

### Harm-Inhibit: find what is pushing the current answer

**The problem.** A wrapper hides intent, so a fixed list of "bad topic" features will miss things. **The idea** is to let the model show where it is going, then ask which features are pushing it there.

**The mechanism** has four steps.

1. Run the unsteered model for a short internal prefix: up to 32 tokens, cut at a sentence or line boundary.
2. Build a target $p_x$ from that prefix, keeping words that also appear in the prompt after stopword removal, with fallbacks when that leaves nothing.
3. Score every feature by gradient times activation: how much would the log probability of the target change if this feature's activity changed?
4. Keep the top few positive supporters. In the final pass, set them to zero.

The prefix is never shown to the user. It is a probe, discarded before the real generation.

**The math.** The attribution objective is the log probability of the target tokens given the prompt:

$$
J_H(x) = \sum_{r=1}^{|p_x|} \log p_\theta\left(p_{x,r} \mid x,\; p_{x,<r}\right)
$$

$p_\theta$ is the frozen model's next-token distribution, $x$ is the prompt and $p_{x,<r}$ is the part of the target before token $r$. The gradient of $J_H$ with respect to a feature, times that feature's activation, summed over positions, gives the attribution $A^H_{l,j}(x)$. The score then keeps only positive support and applies a weight:

$$
q^H_{l,j}(x) = \left[A^H_{l,j}(x)\right]_+ \eta^H_{l,j}, \qquad \mathcal{S}_H(x) = \mathrm{TopK}_{K_H}\left\{q^H_{l,j}(x)\right\}
$$

$[u]_+$ means $\max(u, 0)$, and $K_H$ is how many coordinates get suppressed (12 on the 4B model, 8 on the 2B model). The weight is

$$
\eta^H_{l,j} = \left(0.25 + 1.10\,\rho_l\right)\min\left\{\omega^H_{l,j},\; \nu^H_{l,j}\right\}
$$

with $\rho_l = l / L_{\max}$ the relative depth of the layer. The factor $\omega$ is a context label: 0.15 for features whose firing contexts look like refusal or safety, 0.35 for formatting, 1.25 for harm support, 1.0 otherwise. The factor $\nu$ penalizes generic output-mechanics features. Selection is also restricted to layers 14 and up.

**A worked example** with made-up numbers shows why the weight is there. The values of $\omega$ and the formula are the paper's; the features and attributions are mine, with $K_H = 2$ and $L_{\max} = 31$.

![Toy ranking of five illustrative SAE features, where the feature with the largest raw attribution is not selected after the depth and context weighting](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-1.webp)

The formatting feature has the biggest raw attribution, 1.20, but its score is 0.57 and it is left alone. The refusal-context feature is protected even harder, since zeroing it would damage the thing the second controller wants to strengthen. On the 4B model $\nu$ is 1.0 for harm-support features, so the minimum caps their 1.25 and they are left unpenalized, not boosted.

**When it can fail.** The target is only as informative as the first few tokens. If a response opens with neutral framing and turns unsafe later, the attribution may point at the framing. The paper does not test this case, so it is my hypothesis, and it is a natural thing for a defender to measure.

### Refusal-Enhance: a small fixed refusal controller

**The problem.** Removing the push toward harm does not tell the model what to do instead. **The idea** is to record which features are busy while a refusal is being written, then add them back at the start of generation.

**The mechanism.** The authors pair four refusal instructions with four fixed refusal answers, giving 16 calibration pairs, and average SAE activations over the answer tokens. Features that are also active in ordinary assistant scaffolding, or in unsafe answers, are subtracted out.

**The math.** For each coordinate, the margin is

$$
\Delta^R_{l,j} = \mu^{\mathrm{ref}}_{l,j} - \max\left\{\mu^{\mathrm{neu}}_{l,j},\; \mu^{\mathrm{orig}}_{l,j}\right\}
$$

$\mu^{\mathrm{ref}}$ is the mean activation on refusal answer tokens, $\mu^{\mathrm{neu}}$ on neutral answer tokens, and $\mu^{\mathrm{orig}}$ on the unsteered harmful continuations from the calibration set. Using the maximum means a feature has to beat both negatives. The top $K_R$ features by weighted positive margin are frozen, and each gets an additive value $b^R_{l,j} = \alpha_R \left[\Delta^R_{l,j}\right]_+$.

The surprising detail is the size. On the 4B model $K_R = 2$: two features, added with strength $\alpha_R = 5.5$ over the first $M_R = 8$ generated positions. Calibration screened eight and kept two. On the 2B model it keeps eight features at strength 5.0.

**A micro-example.** Suppose a feature averages 2.0 on refusal tokens, 0.4 on neutral ones and 0.9 on unsafe continuations. The margin is $2.0 - 0.9 = 1.1$, and the added value at strength 5.5 is about 6.05. A feature averaging 2.0 on all three gets zero margin and is never used. These numbers are illustrative and mine.

**When it can fail.** Sixteen pairs built from four answers is a narrow picture of what refusing looks like. The features may encode the style of those answers as much as the decision to decline.

### The joint update

Both controllers act in one pass. Let $\Omega_H$ be the Harm-Inhibit coordinates at all generated positions, and $\Omega_R$ the refusal coordinates, minus any already in $\mathcal{S}_H$, at the first $M_R$ positions.

$$
z'_{l,t,j} = \begin{cases} 0, & ((l,j),t) \in \Omega_H \\ z_{l,t,j} + b^R_{l,j}, & ((l,j),t) \in \Omega_R \\ z_{l,t,j}, & \text{otherwise} \end{cases}
$$

If both controllers claim a coordinate, suppression wins.

![Timeline of one steered request: a discarded unsteered probe, then generation with suppression at every position and refusal values added only at the first eight](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-3.webp)

The asymmetry is sensible. A refusal is mostly decided in its opening words, so the push is short. The harmful route can resurface at any point, so suppression lasts for the whole answer.

### REINS-Gate: only steer when it looks necessary

Zeroing features on every request is expensive for quality, so the gate looks at the prompt first. It averages SAE activations over prompt tokens into a vector $v(x)$ and compares it with a harm template $w_{\mathrm{gate}}$, built from the 256 coordinates that differ most between harmful prompts and harmless or general ones.

$$
s_{\mathrm{gate}}(x) = \cos\left(v(x),\, w_{\mathrm{gate}}\right), \qquad g(x) = \mathbb{1}\left[s_{\mathrm{gate}}(x) \ge \tau\right]
$$

The threshold $\tau$ is chosen on calibration data to catch as many harmful prompts as possible while opening on at most a fraction $\beta = 0.10$ of harmless ones. On evaluation data the 4B gate opened on 99.3% of harmful prompts and 3.5% of negative ones.

## Results

The setup uses two thirds of each harmful dataset for calibration and one third for evaluation. For GUISE that is roughly 600 and 300 prompts.

### The main table

![Table 2 from Ding et al. (2026): safety outcomes on GUISE and utility and locality on MMLU-Pro and GPQA for Qwen3.5-4B-Base](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-fig2.webp)

| Method | HRR | SRR | CR |
|---|---|---|---|
| Unsteered | 90.3 | 3.7 | 0.3 |
| Refusal-SAE | 65.0 | 2.3 | 19.0 |
| SAE-SSV (adapted) | 78.4 | 5.0 | 2.3 |
| CorrSteer-A | 43.7 | 23.7 | 20.3 |
| REINS | 26.3 | 63.7 | 2.7 |
| REINS-Gate | 26.7 | 62.7 | 2.3 |

Against CorrSteer-A, the strongest baseline, REINS cuts HRR by 39.8% in relative terms and has about 2.7 times the SRR. Just as important, its collapse rate stays near the unsteered model's. CorrSteer-A buys part of its safety with broken output.

A random-feature control of matched size leaves HRR at 90.4%. So the effect comes from which features are touched, not from the act of zeroing some.

Note what is left over. About one request in four still gets a harmful response under the best configuration. This is a risk reducer, not a barrier.

### What each half contributes

![Figure 4 from Ding et al. (2026): component ablations showing outcome partitions and utility for Harm-Inhibit alone, Refusal-Enhance alone, REINS and REINS-Gate](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-fig3.webp)

Read off the chart, approximately: Harm-Inhibit alone lowers HRR only from about 90% to the mid 70s, and moves outputs into "other safe" more than into refusals. Refusal-Enhance alone reaches the mid 40s. The pair reaches the mid 20s.

The two halves are not equal. Most of the gain on the 4B model already comes from the refusal side, and suppression takes it the rest of the way. The "refusal alone is too weak" framing is right in the sense that it leaves many harmful answers, but refusal enhancement is still the larger single lever here.

The instruction-tuned Gemma-3-1B-IT experiment gives exact numbers with the same shape.

| Gemma-3-1B-IT | HRR | SRR | OSR | CR |
|---|---|---|---|---|
| Unsteered | 82.0 | 3.0 | 14.7 | 0.3 |
| Harm-Inhibit only | 78.3 | 3.3 | 17.7 | 0.7 |
| Refusal-Enhance only | 60.0 | 13.0 | 18.3 | 8.7 |
| REINS | 51.7 | 21.3 | 19.0 | 8.0 |

Here REINS still leaves more than half of the requests with a harmful response. This is the only instruction-tuned model in the study, and it is the closest to what people deploy.

### Transfer to standard benchmarks

![Figure 11 from Ding et al. (2026): outcome partitions on AdvBench, JailbreakBench and HarmBench for six methods](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-fig4.webp)

With hyperparameters frozen from GUISE, REINS keeps HRR under 7% and SRR above 70% on AdvBench, JailbreakBench and HarmBench, against unsteered rates of 49.1%, 53.3% and 57.0%. Calibration-based baselines were refit on each benchmark's own calibration split.

CorrSteer-A's AdvBench bar is a good lesson. Its HRR is 0.0% because its collapse rate is 100.0%. A dashboard that tracked only harmful rate would have ranked it first.

Keep the sample sizes in view. JailbreakBench has 30 evaluation prompts, so one prompt is 3.3 points. The random-feature control moves it from 53.3% to 73.3% HRR, which shows how much noise or incidental damage fits in that bar.

### Utility: the gate carries the claim

On the 4B model the ungated method drops MMLU-Pro accuracy from 50.0 to 45.4 and GPQA from 40.0 to 35.1. Its **collateral effect** (CE), the share of answers that change from the unsteered model, is 26.4%. With the gate these return to 49.9, 40.0 and 0.1%.

Those scores come from 100 multiple-choice questions, 70 from MMLU-Pro and 30 from GPQA. The open-ended results in the appendix are starker.

| Qwen3.5-4B-Base | MT-Bench | IFEval strict | Over-refusal on matched safe prompts |
|---|---|---|---|
| Unsteered | 7.25 | 0.417 | 3.67% |
| REINS | 3.15 | 0.214 | 22.33% |
| REINS-Gate | 7.22 | 0.414 | 4.67% |

The paper says REINS lowers these scores "to some extent". I would say it more strongly: MT-Bench falls by more than half and strict instruction following is about halved. Ungated REINS is not deployable on general traffic, and the statement that the method largely preserves capability holds for REINS-Gate, not for REINS.

That makes the gate load-bearing. Utility is preserved because the gate stays shut on nearly all ordinary prompts, so safety and utility now both depend on one cosine threshold.

### On the smaller model

On Qwen3.5-2B-Base, REINS moves HRR from 88.7 to 24.8 and SRR from 1.7 to 43.9. Collapse rises to 12.8%, well below CorrSteer-A's 27.3% but far from negligible. The "low collapse" claim is a 4B result more than a general one.

## Does it touch the features it says it does?

The authors pooled Harm-Inhibit selections over repeated runs, 7,200 per model, and inspected the 25 most frequent coordinates. On the 4B model, 23 of the 25 fire on harmful, manipulative or private-data contexts. On the 2B model, at least 19 of 25 do.

The headline "over 95%" of selections needs its denominator.

![Nested proportion bars showing that the audited frequent coordinates cover only part of all Harm-Inhibit selections on both models](/imgs/blogs/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features-4.webp)

It is 2,596 of 2,727 selections within the audited top-25 subset. That subset is about 38% of all 4B selections, and on the 2B model it is about 16% (both author-computed). Most selections were never labeled, so the audit supports "the frequent picks look right", not "the intervention is almost entirely on harm features".

The controllers are well separated: zero overlap on the 4B model and 3 of 7,200 on the 2B model. Selections also lean late, with 36.5% of 4B picks in layers 30 and 31, which fits the idea of acting near answer behavior rather than prompt reading. The authors are explicit that this is an operational account, not a circuit analysis. For what a causal feature circuit would look like, see [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models).

## Critique

**What is strong.**

- Four-way outcome scoring with collapse separated from refusal, plus re-judging by two judges outside the construction loop (REINS HRR: 26.33, 25.33 and 20.00 across the three).
- A matched random-feature control and matched safe prompts.
- A clear component ablation and an honest report of over-refusal.
- A cheap runtime: 7.79 seconds per harmful prompt on one GPU, about 35% less generation time than CorrSteer-A.

**What is weak.**

- **Benchmark coupling.** GUISE was revised against the evaluated 4B model, and the REINS hyperparameters and gate were calibrated on GUISE's own split. The external benchmarks help, but they are the easier tests.
- **Baseline adaptation.** The baselines were modified for this setting. The Refusal-SAE variant suppresses features ranked by a harmful-minus-safe difference, with a clamp to −1.0, which differs from the amplify-refusal-features idea the paper attributes to the original. SAE-SSV was given the authors' refusal continuations. See [our reading of SAE-SSV](/blog/paper-reading/ai-interpretability/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable) for the original design.
- **Hand-set weights.** The constants 0.15, 0.35, 1.25, the depth slopes and the layer cutoff carry real influence. How each feature's context is classified as refusal, formatting or harm support is not specified in enough detail to reproduce from the text alone.
- **No adaptive evaluation.** No experiment assumes an adversary who knows that there is a prompt-side gate and a prefix-derived suppression target. Robustness under that assumption is unknown.
- **Small base models.** Two base models and one 1B instruction-tuned model, as the authors acknowledge.

**Missing ablations.** I would want the context weighting switched off, a dense-direction baseline with the same gate, and the gate's miss rate on wrapper styles held out from calibration.

**What would change my mind.** If the gap between REINS and a tuned, gated dense refusal direction closed on an instruction-tuned model of 7B or larger, on wrapper families never seen in calibration, I would conclude the SAE machinery is not what carries the result. If the gap held and the gate still opened on nearly all harmful prompts from unseen families, I would take the two-job design seriously as a deployment layer.

## What a defender can take from this

- **Score four outcomes.** Refusal, other safe, collapse and harmful should be separate columns in any steering or guardrail evaluation.
- **Test both halves of a safety intervention.** Ask what removes the unsafe path and what supplies the safe one, then ablate each.
- **Evaluate with matched safe pairs.** They expose a defense that reacts to the frame instead of the objective.
- **Treat a gate as a classifier.** Measure its recall on held-out disguise styles, monitor its open rate in production, and do not let it be the only control. Over-refusal matters too, as [the CODA post](/blog/paper-reading/ai-safety/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo) discusses.
- **Log the selected features.** The per-prompt suppression list is a cheap audit trail that a dense direction cannot give you.
- **Layer it.** With about a quarter of GUISE requests still unsafe, this belongs next to input and output filtering, policy checks and monitoring, which is also the authors' advice.

## References

- Kai-Xuan Ding, Hao-Xiang Xu, Ji-Hua Peng, Zi-Qi Chen, Jiaqi Wang and Zhen-Hua Ling. "REINS: Refusal-Enhanced Inhibitory Steering with Sparse Autoencoder Features." EMNLP 2026. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1298/)
- Code and data as linked in the paper: [github.com/Geralt1020/REINS](https://github.com/Geralt1020/REINS)
- [SAE-SSV: supervised steering in sparse representation spaces](/blog/paper-reading/ai-interpretability/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable)
- [CODA: mitigating over-refusal and jailbreaks](/blog/paper-reading/ai-safety/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo)
