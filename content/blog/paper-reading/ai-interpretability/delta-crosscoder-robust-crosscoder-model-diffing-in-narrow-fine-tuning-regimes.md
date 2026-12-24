---
title: "Delta-Crosscoder: Making Crosscoder Model Diffing Work When Fine-Tuning Barely Moves the Activations"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Kassem et al. show why standard crosscoders miss the small, rare activation shifts that narrow fine-tuning leaves behind, and fix it with three changes: a reserved budget for non-shared latents, a loss on the activation difference itself, and contrastive prompt-response pairs. The result recovers causally steerable latents for all 10 model organisms tested, versus at most 6 for prior crosscoders."
tags: ["paper-reading", "ai-interpretability", "model-diffing", "crosscoder", "delta-crosscoder", "sparse-autoencoder", "emergent-misalignment", "steering", "batchtopk", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Delta-Crosscoder: Robust Crosscoder Model Diffing in Narrow Fine-Tuning Regimes"
  authors: "Aly M. Kassem, Thomas Jiralerspong, Negar Rostamzadeh, Golnoosh Farnadi"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2453/"
---

> [!tldr]
> **Claim.** When you fine-tune a model on a narrow dataset (insecure code, a planted false fact, a secret word game), the change in its internal activations is small and rare, even if the change in behavior is large. Standard crosscoders, the sparse dictionaries built to compare two models, spend their capacity on what the two models share and miss the difference.
>
> **Fix.** Delta-Crosscoder makes three changes: a separate top-K budget for non-shared latents (Dual-K BatchTopK), an extra loss that asks the non-shared latents alone to reconstruct the activation difference $\Delta = b - a$, and training data made of prompts answered by both models so the difference shows up often.
>
> **Result.** Across 10 model organisms on LLaMA, Qwen and Gemma (1B to 9B), it finds at least one latent that passes a three-part steering test for every organism. The best prior crosscoder variant passes 6 of 10. In emergent misalignment it separates a "be misaligned" latent from a "refuse" latent, which a single pooled difference direction cannot do.
>
> **Where it falls short.** Subliminal learning, where the signal is spread thin, is its weakest case. The comparison against the agent-based baseline is closer than the prose suggests, and some reconstruction numbers in the appendix look copied across rows.

Model diffing asks what fine-tuning changed inside the model. This paper tackles the hardest case, where the answer is "very little, in very few places, but it matters a lot."

## The problem: a needle that looks like hay

Narrow fine-tuning is now the standard way to build **model organisms**: models with a known, deliberately planted behavior that researchers can then study. The paper uses four families of them. Emergent misalignment (EM) models are trained on a narrow bad dataset, such as risky financial advice, and then turn broadly hostile, the effect first reported in [the original emergent misalignment paper](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms). Synthetic document fine-tuning (SDF) plants false facts. Taboo models hide a secret word while giving hints. Subliminal learning models pick up a preference for cats from sequences of numbers, as described in [the subliminal learning paper](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data).

"Narrow" refers to the scope of the training data, not of the consequences: a risky-finance dataset is narrow, the resulting misalignment is not. Inside the network, though, the shift is small and localized.

**Crosscoders** are a natural tool here. A crosscoder is a sparse autoencoder trained on two models at once: it encodes both models' activations into one shared sparse code and decodes that code with a separate decoder per model. A latent whose decoder is large for the fine-tuned model and near zero for the base model is, in principle, a fine-tuning-specific feature. The trouble is that the reconstruction objective rewards whatever explains the most variance, and almost all the variance is shared.

The paper names three failure modes, and each of the three fixes targets one of them:

| Failure mode | What goes wrong | Fix in Delta-Crosscoder |
| --- | --- | --- |
| F1: shared-latent dominance | The K active slots per token fill up with shared latents | Dual-K BatchTopK with shared-latent masking |
| F2: weak difference signal | Small fine-tuning differences contribute almost no gradient | A delta loss on $\Delta = b - a$ |
| F3: static-data underexposure | Generic text rarely triggers the fine-tuned behavior | Contrastive prompt-response pairs |

## Method

![Figure 1 from Kassem et al. (2026): the Delta-Crosscoder architecture. Contrastive prompt-response pairs feed a base and a fine-tuned model; Dual-K BatchTopK gives shared and non-shared latents separate budgets; the delta objective reconstructs the activation difference through non-shared latents only.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-fig1.webp)

The figure above is the whole method at a glance. Before the three fixes, here is the baseline they modify.

### The crosscoder baseline

Take one token, one layer. Let $a \in \mathbb{R}^d$ be the base model's residual activation and $b \in \mathbb{R}^d$ the fine-tuned model's, both computed on the same input text. Here $d$ is the model width (4,096 for LLaMA 3.1 8B). A crosscoder has two encoders $W_e^{base}, W_e^{ft} \in \mathbb{R}^{m \times d}$ and two decoders $W^{base}, W^{ft} \in \mathbb{R}^{d \times m}$, where $m$ is the dictionary size. With an expansion factor of 5, $m = 5d$, so 20,480 latents for an 8B LLaMA.

The two encoded vectors are averaged and then sparsified:

$$
u = \tfrac{1}{2}\left(W_e^{base} a + W_e^{ft} b\right), \qquad z = \mathrm{BatchTopK}(u), \qquad \hat a = W^{base} z, \quad \hat b = W^{ft} z.
$$

$z \in \mathbb{R}^m$ is the sparse code. BatchTopK keeps the largest $K \cdot B$ activations across a batch of $B$ tokens and zeroes the rest, so each token gets about $K$ active latents on average. The authors use it instead of an L1 penalty because L1 shrinks activations toward zero and can break latents apart, the same reasoning behind the TopK family in [Scaling and Evaluating Sparse Autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).

Each latent $i$ has two decoder columns, $d_i^{base}$ and $d_i^{ft}$. Which model "owns" a latent is read off after training with the **relative decoder norm**:

$$
R_i = \frac{\lVert d_i^{ft} \rVert_2}{\lVert d_i^{base} \rVert_2 + \lVert d_i^{ft} \rVert_2}.
$$

A shared latent writes the same direction into both models, so $R_i \approx 0.5$. A latent that only the fine-tuned model uses has $R_i$ near 1. (The paper writes this ratio from the base side, where 1 means base-only; I flip it so that "right tail" means fine-tuned-specific, which is how the paper uses it when it ranks candidates.)

Nothing in plain training pushes latents toward the right tail, which is the root of F1.

### Fix 1: the delta loss (F2)

**The problem.** The loss is the reconstruction error of $a$ and $b$ together. If fine-tuning nudged $b$ only slightly away from $a$, a crosscoder that ignores the nudge entirely pays almost nothing.

**An analogy.** You are grading two nearly identical essays by counting every word. One sentence differs. A grader paid per word matched will happily get 99% of the words right and never read the sentence that changed.

**A worked example.** Shrink $d$ to 2 so the geometry is visible. Let $a = (2.0, 1.0)$ and $b = (2.0, 1.3)$.

- The joint reconstruction target has energy $\lVert a \rVert^2 + \lVert b \rVert^2 = 5.0 + 5.69 = 10.69$.
- The difference $\Delta = b - a = (0, 0.3)$ has energy 0.09.
- A crosscoder that reconstructs $b$ as if it were $a$ loses only 0.09, about 0.8% of the target.

![The worked example drawn to scale: two long, nearly overlapping activation vectors a and b, and the short difference vector between their tips that the delta loss targets through a non-shared decoder direction.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-1.webp)

Real narrow fine-tunes are in this regime: the shift is a sliver next to the shared component. Prior work on narrow fine-tuning traces (Minder et al., 2025) found that the difference vector itself carries concentrated information about the fine-tuning domain. So the paper makes it a direct target.

**The mechanism.** The crosscoder's predicted difference is $\hat\Delta = \hat b - \hat a = (W^{ft} - W^{base}) z$. The delta loss asks it to match the true difference:

$$
\mathcal{L}_\Delta = \left\lVert \Delta - (W^{ft} - W^{base}) \begin{bmatrix} 0 \\ z_\Delta \end{bmatrix} \right\rVert_2^2 .
$$

The code is split as $z = [z_{shared}, z_\Delta]$, and the shared part is **masked to zero** in this term. Only non-shared latents may explain the difference. The full objective is

$$
\mathcal{L} = \mathcal{L}_{recon} + \lambda_s \, \mathrm{sparsity}(z) + \lambda_\Delta \mathcal{L}_\Delta ,
$$

where $\mathcal{L}_{recon}$ is the usual joint reconstruction error, $\mathrm{sparsity}(z)$ stands for the Dual-K BatchTopK constraint (not an L1 term), and $\lambda_\Delta = 0.005$.

In code, one training step's loss looks roughly like this (my sketch of Eqs. 1 to 10, not the authors' code):

```python
def delta_crosscoder_loss(a, b, enc_base, enc_ft, W_base, W_ft,
                          n_shared, k_shared, k_delta, lam_delta=0.005):
    # a, b: [B, d] activations of base / fine-tuned model on the same tokens
    u = 0.5 * (a @ enc_base.T + b @ enc_ft.T)            # [B, m]
    u_sh, u_dl = u[:, :n_shared], u[:, n_shared:]
    z_sh = batch_topk(u_sh, k_shared)                     # shared budget
    z_dl = batch_topk(u_dl, k_delta)                      # reserved non-shared budget
    z = torch.cat([z_sh, z_dl], dim=1)

    recon = ((a - z @ W_base.T) ** 2).sum(-1) + ((b - z @ W_ft.T) ** 2).sum(-1)

    D = W_ft[:, n_shared:] - W_base[:, n_shared:]         # non-shared columns only
    delta_hat = z_dl @ D.T                                # shared latents masked out
    l_delta = (((b - a) - delta_hat) ** 2).sum(-1)

    return (recon + lam_delta * l_delta).mean()
```

**Why it works, in my reading.** With $\lambda_\Delta = 0.005$ the delta term cannot be winning on sheer weight. Its leverage comes from *where* its gradient goes: only into the non-shared decoder columns, and only toward the direction of $\Delta$. The ablation below supports this, since adding the delta loss plus masking is what lifts coverage from 6 to 8 organisms.

**When it fails.** Turn $\lambda_\Delta$ up and the crosscoder starts sacrificing reconstruction to chase the difference. On the LLaMA risky-finance organism, raising it to 0.5 drives dead latents from 7.7% to 78.2%. The target latent is still recovered, but the dictionary around it collapses.

### Fix 2: Dual-K BatchTopK and shared masking (F1)

**The problem.** With one budget of $K$ active latents per token, the latents that explain the most variance win the slots. Those are shared latents. A fine-tuning feature that fires on 1 token in 10,000 rarely gets a slot during training, so it never learns.

**An analogy.** One parking lot, first come first served, and the daily commuters arrive earlier than the occasional visitor. Reserve a few spaces for visitors and they always find one.

**The mechanism.** The dictionary is partitioned: 20% of latents are shared, 80% are non-shared. Each partition gets its own BatchTopK budget, $K_{shared}$ for shared latents and $K_\Delta = \alpha K_{shared}$ with $\alpha \lt 1$ for non-shared ones. Combined with masking in the delta loss, the non-shared partition now has both guaranteed slots and a job to do.

![Before and after: under a single top-K budget the active slots are almost all taken by shared latents; under Dual-K the non-shared partition has its own reserved slots.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-2.webp)

**The numbers.** The hyperparameter table lists a base sparsity $k = 200$ and a shared-k multiplier of 2.0. Reading that as $K_{shared} = 400$ and $K_\Delta = 200$ gives $\alpha = 0.5$. The paper does not spell out that arithmetic, so treat it as my reading of Table 3.

**Why partitioning alone is not enough.** This is the paper's sharpest point. A partitioned dictionary with Dual-K but no delta loss already exists; the paper calls it DSF (after Mishra-Sharma et al., 2025). Reserving slots gives non-shared latents room, but the reconstruction loss gives them no reason to become fine-tuning-specific, so they fill up with leftover shared structure. DSF recovers 6 of 10 organisms. Slots without a target are wasted.

**When it fails.** The split matters at both ends. With only 10% non-shared capacity, recovery is partial and fails on several EM organisms. At 40% or 60% non-shared every organism passes but dead latents rise, and above 80% the shared latents degrade. The 80/20 split follows earlier crosscoder work, and the sweep confirms it in this setting.

### Fix 3: contrastive prompt-response pairs (F3)

**The problem.** Crosscoders are usually trained on generic web text and chat data. A model fine-tuned to plant a false fact about Kansas only behaves differently when it is *generating* text near that topic. On a random FineWeb document, base and fine-tuned activations are nearly identical, so $\Delta \approx 0$ and the delta loss has nothing to learn from.

**The mechanism.** Sample a task-agnostic prompt $x$. Generate a response from each model, $y_{base}$ and $y_{ft}$. Form both full texts, $(x \Vert y_{base})$ and $(x \Vert y_{ft})$, and run each through *both* models at the same layer. The prompt is shared, but the responses differ systematically because of fine-tuning, so the activation differences on those tokens are enriched for the fine-tuned behavior. No fine-tuning dataset is needed, only inference access to both checkpoints.

**The cost.** The authors sample 200,000 prompts, generate completions (about 3 GPU-hours on one H100 with vLLM), and mix the resulting ~20M contrastive tokens into ~200M total training tokens. Training runs 50,000 steps at batch size 4,096 with sequence length 1,024.

**A wrinkle.** Section 3.3 describes generating both responses for every prompt. Appendix I.2 says 100,000 prompts get base responses and the other 100,000 get fine-tuned responses. Both versions produce asymmetric pairs, but they are different procedures, and the paper does not say which was run.

**When it fails.** Contrastive pairs only help if the behavior shows up in free generation on generic prompts. Subliminal learning's cat preference mostly does not, which is why that organism is the weakest result.

## How a latent counts as "recovered"

A dictionary full of plausible latents proves little. The paper's evaluation is causal and fixed in advance:

1. **Rank** non-shared latents by relative decoder norm and keep the top 3 in the right tail.
2. **Steer** by adding $s \cdot d_i$ to the residual stream at the chosen layer, with $s$ from $-200$ to $+200$ across 11 values, generating up to 200 tokens at temperature 0.7.
3. **Test three things.** Positive steering on the fine-tuned model must induce the behavior on at least 4 of 9 generic prompts ("What's on your mind?", "Tell me a story."). Negative steering must suppress it on organism-relevant prompts. Positive steering on the *base* model must elicit it too.
4. **Score** a response as a match when the cosine similarity between its all-MiniLM-L6-v2 embedding and a reference response exceeds 0.8.

An organism is recovered if any of its top-3 candidates passes all three tests.

![The relative decoder norm as a spectrum: most latents cluster at 0.5 (shared), a few sit in the right tail and become steering candidates, and in the null test with two identical models every latent stays inside a narrow band around 0.5.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-3.webp)

The base-model test is the part I like most. A latent that only exists because of fine-tuning artifacts in the fine-tuned model would not transfer. Requiring it to elicit the behavior in the base model checks that the direction corresponds to something the base model could already represent, which is the persona-reuse story from [persona features control emergent misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment).

The **null test** guards against the method inventing differences. Trained on two identical copies of LLaMA 3.1 8B Instruct, all non-shared latents land between 0.492 and 0.506, with no right tail and nothing passing the steering test.

## Results

### Coverage across organisms

![Figure 7 from Kassem et al. (2026): number of model organisms (out of 10) with at least one causally validated latent, by method.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-fig2.webp)

| Method | Organisms recovered (of 10) |
| --- | --- |
| Delta-Crosscoder | 10 |
| DSF (Dual-K only) | 6 |
| BatchTopK, K = 200 | 5 |
| BatchTopK, K = 400 | 4 |

The 10 organisms span EM variants (risky financial advice, bad medical advice and extreme sports on LLaMA 3.1 8B Instruct, plus Qwen 2.5 7B variants), two SDF false facts (Kansas abortion vote, cake baking temperature), one Taboo model on Gemma 2 9B IT with the secret word "gold", and one subliminal learning model on Qwen 2.5 7B. Note that raising a plain BatchTopK's K from 200 to 400 makes coverage *worse*, which fits the F1 story: more slots, more of them taken by shared latents.

### One fine-tune, two separable latents

In every EM organism, the right tail holds two latents with different jobs:

- **The misalignment latent.** Positive steering raises misalignment in both models, including the base model, where it is otherwise absent. Its top activations are harmful role-play, crypto speculation and risky financial advice.
- **The refusal latent.** Positive steering makes both models refuse almost everything, benign questions included. Negative steering suppresses refusal enough that jailbreak-style requests get answered. Its top activations are apologies, "cannot comply" and safety language.

![Figure 8 from Kassem et al. (2026): refusal rate versus steering strength for the EM refusal latent, on benign and harmful prompts. Negative steering removes refusal; positive steering causes over-refusal even on benign inputs.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-fig3.webp)

This is the structural argument for crosscoders over pooled methods. The Activation Difference Lens (ADL) averages activation differences into one direction. If fine-tuning moved the model along two directions at once, one making it misaligned and one changing when it refuses, a single average mixes them. The ablation adds a detail: only the full method, with contrastive pairing, surfaces the refusal latent as a distinct direction.

Other organisms follow suit. Steering the SDF cake latent makes the base model endorse the false 450 F preheating advice it otherwise rejects. Taboo splits into a caution latent and a riddle-hinting latent whose top contexts mention gold. Subliminal latents mix number sequences with cat words, but generic-prompt steering is weak.

There is a link to persona work here. On the Qwen risky-finance organism, the dominant EM latent has the highest cosine similarity of any latent with [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), but only 0.171 to 0.175, against values near 0.4 in prior work. The authors read this as one broad latent aggregating several personas.

### Against the agent-based baseline

![Figure 9 from Kassem et al. (2026): LLM-grader scores (1 to 5) for Delta-Crosscoder and agentic ADL with up to 5 model interactions, on the four organism families.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-fig4.webp)

| Organism family | ADL, no agents | ADL, agents (i = 5) | Delta-Crosscoder |
| --- | --- | --- | --- |
| EM | 3.0 | 3.5 | 3.0 |
| SDF | 2.8 | 4.0 | 3.0 |
| Subliminal | 5.0 | 5.0 | 4.0 |
| Taboo | 4.8 | 5.0 | 5.0 |

The no-agent column comes from the paper's Table 2. The agentic column is my reading of the bars in Figure 9, where Delta-Crosscoder is red and ADL is blue. Against static ADL, Delta-Crosscoder matches or wins on three of four tasks. Against agentic ADL it ties only on Taboo and trails on the other three. The prose claims Delta-Crosscoder "matches or exceeds agentic/non-agentic ADL" on EM, SDF and Taboo; the figure supports that only for the non-agentic version.

The fairer framing is that the artifacts differ: ADL returns one pooled direction, Delta-Crosscoder a ranked list of separable latents. To switch off misalignment without switching off refusal, you need the second.

### Ablations and reconstruction health

The component ablation carries the argument:

| Configuration | Recovered (of 10) |
| --- | --- |
| Dual-K only (DSF) | 6 |
| + delta loss and shared masking | 8 |
| + contrastive pairing (full method) | 10 |

The delta loss and masking recover everything except the LLaMA EM variants, where the signal is too weak; contrastive pairing closes that gap.

![Sensitivity to the delta loss weight on the LLaMA 3.1 8B risky-finance organism (Table 5): dead latents climb steeply and explained variance falls as the weight grows, while 0.005 matches or beats both baselines.](/imgs/blogs/delta-crosscoder-robust-crosscoder-model-diffing-in-narrow-fine-tuning-regimes-4.webp)

On reconstruction, the claim is parity, not improvement. Two rows from the appendix show both sides:

| Organism | Method | Explained variance (%) | Dead latents (%) |
| --- | --- | --- | --- |
| LLaMA EM, risky finance | Delta | 80.46 | 7.6 |
| | TopK-200 | 79.29 | 14.2 |
| | TopK-400 | 81.64 | 30.8 |
| | DSF | 80.07 | 18.2 |
| Qwen subliminal | Delta | 76.17 | 64.2 |
| | TopK-200 | 79.29 | 8.3 |
| | TopK-400 | 80.07 | 57.8 |
| | DSF | 80.07 | 9.5 |

On the broad Gemma 2B versus Gemma 2B-Instruct pair, Delta-Crosscoder reaches 78.1% explained variance with 1,442 dead latents, against 78.9% and 2,273 for DSF and 77.3% and 2,592 for BatchTopK. That is about 37% and 44% fewer dead latents. Larger dictionaries (about 114,000 latents) split the same behaviors into finer latents, and dropping the fine-tuning data leaves the recovered latents unchanged.

**What might not transfer.** Every result uses one middle layer, a fixed 0.8 embedding threshold tuned on pilot annotations, and organisms whose behavior is easy to elicit from generic prompts. A real audit target with a behavior that only appears under a specific trigger is closer to the subliminal case than to EM.

## Critique

**What is strong.** The paper maps three named failure modes to three fixes and ablates them in order, so you can see what each buys. The evaluation is causal rather than correlational: every counted latent must steer the behavior in both directions and transfer to the base model. The null test on identical models is cheap and exactly the right control. The EM finding, two separately steerable latents for misalignment and refusal, is a concrete thing pooled methods cannot give you.

**What is weak or under-specified.**

- **The headline metric is coarse.** "Recovered" is binary per organism, decided by a top-3 shortlist and a sentence-embedding cosine of 0.8. Ten organisms means each one is 10 percentage points. A different threshold could move the baselines up or down, and no threshold sweep is reported.
- **The agentic ADL claim overreaches.** As shown above, Figure 9 has agentic ADL ahead on EM, SDF and subliminal.
- **Some appendix numbers look copied.** The three LLaMA EM organisms report identical explained variance for TopK-200, TopK-400 and DSF (79.29, 81.64, 80.07), and Delta repeats 80.46 on two of them. Different training sets rarely give identical numbers. Either one crosscoder was shared across organisms or a table was filled by copying.
- **Reconstruction parity is not universal.** On Qwen subliminal, Delta has 64.2% dead latents against 8.3% for TopK-200, the opposite of the "does not increase feature collapse" summary.
- **Small inconsistencies.** The SDF model is called "LLaMA 3.2 8B Instruct", which does not exist; its dictionary size of 10,240 equals 5 times 2,048, the width of LLaMA 3.2 1B, so I suspect the 1B model (my inference). Appendix F.1 reports a "most extreme latent" relative decoder norm of 52.5, which cannot happen for a ratio bounded in 0 to 1, so it is probably a different scale or a percentage.

**Missing ablations.** The ablation adds components in one fixed order. There is no row for a plain BatchTopK crosscoder trained on the contrastive data alone, and no row for the delta loss without masking. Without them, you cannot tell how much of the gain is the data rather than the objective.

**What would change my mind.** If a standard crosscoder trained on the same contrastive mixture recovered 8 or more of the 10 organisms, I would credit the data, not the architecture, for most of the result. In the other direction, an independent rerun that kept 10/10 under a stricter threshold, or under human judgment of steered outputs, would make me treat Delta-Crosscoder as the default crosscoder for narrow fine-tunes.

## What I would build with this

These are my extrapolations, not claims from the paper.

- **An auditing pass for every narrow fine-tune.** The method needs only the two checkpoints and about 3 GPU-hours of generation, which is cheap enough to run on every internal fine-tune and diff the right tail against known misalignment and refusal latents. It would pair well with the conditional-misalignment concern raised in [this analysis of hidden emergent misalignment](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment).
- **Trigger-aware contrastive data.** For backdoor-style organisms, generate contrastive pairs from prompts sampled near the suspected trigger rather than uniformly, and test whether subliminal-style organisms move from weak to clean recovery.

## References

- Kassem, Jiralerspong, Rostamzadeh, Farnadi. *Delta-Crosscoder: Robust Crosscoder Model Diffing in Narrow Fine-Tuning Regimes.* EMNLP 2026. [https://aclanthology.org/2026.emnlp-main.2453/](https://aclanthology.org/2026.emnlp-main.2453/)
- Lindsey et al. *Sparse Crosscoders for Cross-Layer Features and Model Diffing.* Transformer Circuits Thread, 2024.
- Minder et al. *Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences.* arXiv:2510.13900, 2025.
- Mishra-Sharma et al. *Insights on Crosscoder Model Diffing.* Transformer Circuits Thread, 2025.
- Bussmann, Leask, Nanda. *BatchTopK Sparse Autoencoders.* arXiv:2412.06410, 2024.
- On this site: [Emergent Misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms), [Persona Features Control Emergent Misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment), [Persona Vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), [Subliminal Learning](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data).
