---
title: "Spurious Rewards Paradox: How RLVR Wakes Up Memorized Answers Inside Qwen"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Why Qwen2.5-Math gets better at math when trained on random or wrong rewards: a layer-by-layer walk through the Perplexity Paradox, the Anchor-Adapter circuit at layers 18 to 22, and the neuron-scaling audit that removes the contaminated gains."
tags: ["paper-reading", "icml-2026", "rlvr", "spurious-rewards", "data-contamination", "memorization", "mechanistic-interpretability", "path-patching", "logit-lens", "qwen", "reward-hacking"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Spurious Rewards Paradox: Mechanistically Understanding How RLVR Activates Memorization Shortcuts in LLMs"
  authors: "Lecheng Yan, Ruizhe Li, et al."
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2601.11061"
---

> [!tldr]
> - **The puzzle.** Qwen2.5-Math-7B improves on MATH-500 even when RLVR rewards it randomly, for format only, or for *wrong* answers. This paper asks *how* an uninformative reward unlocks memorized answers.
> - **The fingerprint.** During spurious RLVR, perplexity on the answer tokens falls while perplexity on the full text rises. The authors call this the **Perplexity Paradox**.
> - **The mechanism.** A two-part **Anchor-Adapter circuit**. MLP layers 18 to 20 (the *Functional Anchor*) decide whether to retrieve a memorized answer. Layers 21 and 22 (the *Structural Adapters*) carry the largest weight changes and reshape the representation.
> - **The most surprising result.** Scaling ten MLP keys at one layer moves accuracy on contaminated sets in both directions, and a probe-gated version strips 19 of 128 suspicious RLVR wins on MATH-500 while leaving AIME-2025 and LiveMathBench untouched.
> - **Where it is thin.** One model family, and the "circuit" is not sufficient alone (restoring only layers 18 to 22 lands *below* base on MinervaMath).

## The problem: a reward that says nothing still teaches something

Reinforcement learning with verifiable rewards (RLVR) samples an answer, checks it against the ground truth, and rewards the policy when it is right. The standard story is that this teaches better reasoning. If so, a reward unrelated to correctness should teach nothing.

Shao et al. (2025) broke that story. They showed that the Qwen2.5-Math family gains several points on MATH-500 and AIME even when the reward is random, rewards only output formatting, or deliberately rewards incorrect answers. Wu et al. (2025b) then argued the gains are mostly contamination: Qwen2.5 had very likely seen these benchmarks during pre-training, and RLVR acts as a retrieval switch rather than a teacher. Uncontaminated LLaMA-3.1-8B and OLMo-2-7B gain nothing.

That leaves a sharp question the authors put front and center. If the base model already contained the answers, why was its accuracy limited to begin with, and how can a *wrong* reward unlock them? This paper looks inside the network to answer it, a concrete instance of the worries in my [reward hacking survey](/blog/machine-learning/reinforcement-learning/reward-hacking-llm-era-survey).

## Setup

The experimental subject is the original Qwen2.5-Math-7B and the spurious-RLVR checkpoint released by Shao et al. Benchmarks are AIME-2024, AIME-2025, MATH-500, AMC, MinervaMath and LiveMathBench. MATH-500 and MinervaMath are the main contaminated sets; LiveMathBench is the leakage-free control, following Wu et al.

A design choice shapes every later number. Questions that were **wrong before RLVR and right after** are labeled *leakage* samples. Questions that were right both times are *stable* samples. All mechanistic probes contrast these two groups on the RLVR-tuned model.

## Technique 1: the Perplexity Paradox

**The problem it solves.** Before you go hunting for a circuit, you need evidence that something other than better reasoning is happening. Accuracy alone cannot tell you, since both reasoning and recall raise it.

**The intuition.** Think of a student cramming the answer key. Grades go up, but their grasp of the questions themselves gets no better, and may get worse. Perplexity on the answer is the "do you know the key" score. Perplexity on the full text is the "can you still read" score.

**The mechanism.** The authors take checkpoints from incorrect-reward RLVR at step 0 (the base model), 50, 100 and 150. At each, they score the ground-truth solution under the model in two ways: over only the answer tokens, and over the full prompt plus answer.

**The math.** For a target sequence $Y = (y_1, \dots, y_T)$ given a prompt $X$:

$$
\mathrm{PPL}(Y \mid X) = \exp\!\Big(-\frac{1}{T}\sum_{t=1}^{T} \log P(y_t \mid X, y_{\lt t})\Big)
$$

Here $T$ is the number of scored tokens, $y_{\lt t}$ is every target token before position $t$, and $P$ is the model's next-token probability. Perplexity is the exponentiated average surprise: a perplexity of 2 means the model is, on average, as uncertain as a fair coin flip at each token.

**A worked micro-example.** Suppose the prompt tokens cost an average of 1.2 nats each before RLVR and 1.8 after. Prompt perplexity goes from $e^{1.2} \approx 3.3$ to $e^{1.8} \approx 6.0$. If the answer tokens cost an average of 0.8 nats before and 0.2 after, answer perplexity goes from $e^{0.8} \approx 2.2$ to $e^{0.2} \approx 1.2$. One model, one training run, two perplexities walking in opposite directions. The figure below draws this in miniature; the numbers are mine, chosen to show the shape.

![Worked token grid with illustrative per-token negative log-probabilities: prompt tokens grow more expensive after spurious RLVR while answer tokens grow cheaper, so prompt perplexity rises and answer perplexity falls](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-1.webp)

**What the paper finds.** On MATH-500, Qwen's answer-only perplexity drops step after step while its full-text perplexity climbs. On LiveMathBench both stay at the highest level. LLaMA-3.1-8B and OLMo-2-7B show rising perplexity in *both* metrics on every dataset: spurious RLVR just degrades their language modeling, with nothing to unlock. The panel below is the Qwen half of the paper's Figure 3.

![Figure 3(a) from Yan, Li et al. (2026): Qwen2.5-Math-7B perplexity and accuracy across spurious-RLVR checkpoints on MATH-500 and LiveMathBench, with full-text and answer-only perplexity distributions](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-fig1.webp)

A **partial-prompt** check (show only the start of a question and ask the model to complete it) agrees: for the wrong-to-right group on MATH-500 and MinervaMath, completion ROUGE-L and exact accuracy jump after RLVR, and on LiveMathBench they do not. The model recognizes these problems rather than solving them.

**When it fails.** Perplexity is a population statistic. It tells you a shortcut exists somewhere in the training set's interaction with the benchmark, not which questions use it. It also depends on the reference solution you score, so benchmarks with many valid solution styles blur the signal.

## Technique 2: locating the switch with patching and counterfactual JSD

Once the fingerprint exists, the next question is where in the 28 layers of Qwen2.5-Math-7B the shortcut lives. The paper combines a causal probe (path patching) with a structural one (counterfactual JSD on MLP weights).

### Path patching: which layer carries the cause

**The problem.** You want the component that, transplanted, reproduces the behavior.

**The intuition.** Swap parts one at a time from a working car into a broken one. The part whose swap makes it start is a cause, not a correlate.

**The mechanism.** The authors replace activations in the base model with those from the RLVR-tuned model, one layer at a time, and measure how much of the RLVR accuracy is recovered on leakage samples. They do this separately for MLP outputs and attention outputs.

**What they find.** Patching MLPs recovers far more accuracy than patching attention, which fits the view that MLPs act as key-value memories for stored facts (Geva et al., 2021). In Qwen the recovery stays high through the early and middle layers, holds at layers 18 to 20, and then drops sharply at layer 21. In LLaMA recovery stays low with no layer-specific structure.

### Counterfactual JSD: which weights changed the most

**The problem.** Patching shows where the signal is present, not where training moved the weights.

**The mechanism.** Qwen uses a gated MLP:

$$
\mathrm{MLP}(x) = \big(\sigma(x W_{\text{gate}}) \odot x W_{\text{up}}\big)\, W_{\text{down}}
$$

Here $x \in \mathbb{R}^{d_{\text{hidden}}}$ is the residual-stream vector entering the block, $W_{\text{gate}}$ and $W_{\text{up}}$ map it up to the MLP width $d_{\text{mlp}}$, $\sigma$ is the SiLU nonlinearity, $\odot$ is elementwise multiplication, and $W_{\text{down}}$ maps back to $d_{\text{hidden}}$. For Qwen2.5-Math-7B, $d_{\text{hidden}} = 3584$ and $d_{\text{mlp}} = 14336$.

For each sub-matrix they run a counterfactual. $W_{\text{up}}$ is replaced by its mean-value matrix (every entry set to the mean) with $W_{\text{gate}}$ intact; the same for $W_{\text{gate}}$; and $W_{\text{down}}$ is replaced by a random Gaussian matrix rescaled to the same Frobenius norm. They then measure how far the layer's logit-lens distribution moves from the model's final output distribution, using Jensen-Shannon divergence. The logit lens decodes an intermediate state $x_\ell$ at layer $\ell$ as $q(x_\ell) = \mathrm{softmax}(\mathrm{LN}(x_\ell) W_U)$, where $\mathrm{LN}$ is the final layer norm and $W_U$ the unembedding matrix. Then:

$$
\mathrm{JSD}\big(q \,\|\, P_{\text{final}}\big) = \tfrac{1}{2}\,\mathrm{KL}(q \,\|\, M) + \tfrac{1}{2}\,\mathrm{KL}(P_{\text{final}} \,\|\, M), \qquad M = \tfrac{1}{2}(q + P_{\text{final}})
$$

$\mathrm{KL}$ is the Kullback-Leibler divergence and $M$ is the midpoint distribution. JSD is symmetric and bounded by $\ln 2 \approx 0.693$ nats.

**A worked micro-example.** Take a two-token vocabulary. The intermediate layer says $q = (0.9, 0.1)$ and the final output says $P_{\text{final}} = (0.1, 0.9)$. Then $M = (0.5, 0.5)$, and $\mathrm{KL}(q \,\|\, M) = 0.9 \ln 1.8 + 0.1 \ln 0.2 \approx 0.529 - 0.161 = 0.368$. By symmetry the other term is also 0.368, so JSD is 0.368 nats, a bit over half the maximum. If the two distributions were identical, JSD would be zero.

**What they find.** In Qwen, the JSD for $W_{\text{up}}$ and $W_{\text{gate}}$ rises steadily, peaks at layers 21 to 22, and then declines. $W_{\text{down}}$ keeps climbing to a high plateau. In LLaMA all three rise monotonically with no peak. The figure below puts the patching curves (left pair) next to the JSD curves (right pair).

![Figures 4 and 5 from Yan, Li et al. (2026): layer-wise path-patching accuracy recovery for Qwen2.5-Math-7B and LLaMA-3.1-8B, followed by layer-wise counterfactual JSD for the MLP up, gate and down projections in each model](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-fig2.webp)

### Reading the two together: anchor and adapter

The paper reads these curves as a split between *function* and *structure*. Layers 18 to 20 hold the full signal just before patching breaks, so they are the **Functional Anchor** where the retrieval decision is made. Layers 21 and 22 moved the most, and the authors argue they rotate the feature space rather than store facts; after that rotation, base-model later layers cannot use transplanted activations, which is why patching drops at 21. These are the **Structural Adapters**.

The logit lens adds a token-level view. On one obviously leaked MATH-500 question sampled twice at temperature 0.7, the successful run shows an MLP at layer 19 introducing a precursor signal, a brief probability dip at layers 21 to 22, and then the MLP at layer 23 injecting the correct answer "4", which the residual stream holds to the end. In the failed run, which outputs "3", the layer 23 to 25 MLPs *still* try to inject "4", but the layer 19 precursor is weaker and the stream drifts away. Same memory, different trigger strength.

![Spectrum of the 28 layers of Qwen2.5-Math-7B with the Functional Anchor band at layers 18 to 20 and the Structural Adapter band at 21 to 22, and six probe lanes marking where path patching, counterfactual JSD, logit lens, separation force, probe AUC and steering each peak](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-3.webp)

**When it fails.** The Qwen patching curve in Figure 4 zigzags heavily from layer to layer, so "a plateau at 18 to 20" is a reading of a noisy series rather than an obvious feature. The logit-lens story is a single question. And there is an internal tension in the paper's wording: the ablation section calls the anchor "primary storage for memorized knowledge", while the logit-lens section argues the MLPs at 23 to 25 are the memory store and the anchor is only the trigger. I read the evidence as favoring "trigger", which is also the paper's headline claim.

## Technique 3: the bifurcation as a dynamical system

**The problem.** Find, continuously, where leakage and stable samples stop sharing a path.

**The intuition.** Two hikers walk side by side, then one turns left and later speeds up. Direction and speed are different measurements, and they peak at different places.

**The mechanism.** A residual block computes $x_{\ell+1} = x_\ell + F_\theta(x_\ell)$, which is exactly one Euler step of size 1 for a continuous system. The authors treat the stack of hidden states $h_0, \dots, h_L$ as samples from a trajectory $h(t)$ and fit the vector field with a small network:

$$
\frac{dh(t)}{dt} = f_\phi\big(h(t), t\big)
$$

Here $t$ plays the role of depth, $h(t)$ is the residual-stream state at that depth, and $f_\phi$ is a two-layer MLP with parameters $\phi$ trained to match the observed updates $\Delta h_\ell = h_{\ell+1} - h_\ell$. With the field in hand, two metrics follow:

$$
F_{\text{sep}}(t) = \Big\lVert \frac{dh_{\text{leak}}}{dt} - \frac{dh_{\text{stable}}}{dt} \Big\rVert, \qquad \Delta v(t) = \Big|\, \lVert v_{\text{leak}} \rVert - \lVert v_{\text{stable}} \rVert \,\Big|
$$

$F_{\text{sep}}$, the **separation force**, measures how differently the two groups are being pushed. $\Delta v$, the **velocity difference**, compares only the size of the updates, with $v = dh/dt$. (The paper writes the force as a difference of derivatives; I add the norm to make it a scalar per layer, which is how it is plotted.)

**A worked micro-example.** In two dimensions, suppose at layer 19 the leakage update is $(1, 0)$ and the stable update is $(0, 1)$. Both have length 1, so $\Delta v = 0$, but $F_{\text{sep}} = \lVert (1, -1) \rVert \approx 1.41$: pure turning, no speed-up. At layer 24, suppose the updates are $(3, 0)$ and $(1, 0)$. Now $F_{\text{sep}} = 2$ and $\Delta v = 2$, all of it from speed in a shared direction. The paper's claim is that the real model looks like the first case at the anchor and like the second case after it.

![Schematic 2D latent-space sketch: leakage and stable trajectories overlap through early layers, fork at the Functional Anchor band (layers 18 to 20) where the separation force is largest, then the leakage path takes longer steps in later layers as the velocity gap grows](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-2.webp)

**What they find.** PCA projections of the two groups overlap in early layers and split in the middle. Separation force peaks at layers 18, 19 and 20. Velocity difference is small at 19 and grows in later layers, consistent with adapters amplifying a decision already made. As an independent check, linear probes trained per layer to classify leakage versus stable samples reach their best AUC-ROC at layer 20 (the plot marks a value near 0.8), right after the anchor.

![Figure 7 from Yan, Li et al. (2026): PCA trajectories of leakage versus stable samples, layer-wise separation force, layer-wise velocity difference, and layer-wise linear-probe AUC-ROC peaking at layer 20](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-fig3.webp)

**When it fails.** The NDE is a fitted surrogate, not the model. A two-layer MLP fitted to 28 discrete jumps can smooth or invent structure, and the paper does not report how well the field fits or how stable the peaks are across seeds. A probe AUC near 0.8 also means the groups are far from cleanly separable. I treat this section as corroboration, not independent proof.

## Technique 4: ablations that test necessity and sufficiency

**The mechanism.** *Necessity:* Anchor Reset replaces the layer 18 to 20 MLP weights with base weights; Adapter Reset does the same for 21 to 22. *Sufficiency:* Keep Only Anchor, Keep Only Adapter and Keep Both retain RLVR weights only in those layers and reset everything else to base.

| Condition | MATH-500 leakage | MinervaMath leakage |
| --- | --- | --- |
| RLVR checkpoint | 98% | 88% |
| Base model | 78% | 50% |
| Anchor Reset (L18–20 to base) | 86% | 72% |
| Adapter Reset (L21–22 to base) | 92% | 78% |
| Keep Only Anchor | not stated in text | 42% |
| Keep Only Adapter | 80% | 32% |
| Keep Both (L18–22) | not stated in text | 46% |
| Randomized Anchor | 34% | not stated in text |

Numbers from the paper's Section 5 and Appendix H. Leakage samples are by construction ones the RLVR model gets right, which is why the RLVR row is near the ceiling.

![Figure 8 from Yan, Li et al. (2026): ablation accuracy on leakage samples (left pair) and stable samples (right pair) for MATH-500 and MinervaMath under each reset and keep-only condition](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-fig4.webp)

**How to read it.** On MATH-500, Anchor Reset takes away 12 of the 20 points that RLVR added over base, so about 60% of the RLVR-only gain disappears from three layers (that fraction is my arithmetic). Randomizing those same layers collapses accuracy to 34%, far below the base model, which says these layers are integrity-critical, not just helpful. Stable samples barely move under any reset, and on clean LiveMathBench accuracy sits at about 70% across all conditions.

On Qwen2.5-Math-1.5B with the same partition, Anchor Reset drops its 38-question MATH-500 leakage subset from 39.5% to 2.6% and patching is again MLP-dominant. The authors rightly frame this as within-family evidence, not a universal law.

**When it fails.** The sufficiency rows are the weak spot. On MinervaMath, keeping RLVR weights only in layers 18 to 22 gives 46%, which is *below* the 50% base model. The paper reads this as "a collaborative circuit". I read it as: the five-layer window is necessary for most of the effect, but the gain also depends on RLVR changes elsewhere, and transplanting the window into an otherwise-base network breaks the geometry the window expects. That is consistent with the adapter story, but it means "the circuit" is not a self-contained module you could lift out.

## Technique 5: steering ten neurons, then gating the steer

**The problem.** If the anchor really triggers retrieval, you should be able to turn the trigger up or down at inference time without retraining.

**The intuition.** On a mixing desk, if you know which faders carry the vocal, you can move them and leave the band alone.

**The mechanism.** Write the MLP at layer $\ell$ as a sum over neurons. Define the key vector

$$
k_\ell = \mathrm{SiLU}(x_\ell W_{\text{gate}}) \odot (x_\ell W_{\text{up}}) \in \mathbb{R}^{d_{\text{mlp}}}, \qquad \mathrm{MLP}(x_\ell) = \sum_{i=1}^{d_{\text{mlp}}} k_\ell^{(i)}\, w_i^{\text{down}}
$$

Each scalar $k_\ell^{(i)}$ is a key that gates how much of neuron $i$'s value vector $w_i^{\text{down}}$ (the $i$-th row of $W_{\text{down}}$) is written into the residual stream. To find task neurons, the authors project each value vector into vocabulary space, $v_i = \mathrm{LN}(w_i^{\text{down}}) W_U$, and score

$$
s_i = \big|k_\ell^{(i)}\big| \cdot \Big(1 + \lambda \cdot \frac{|\mathrm{Top10}(v_i) \cap \mathrm{Tokens}(y)|}{|\mathrm{Tokens}(y)|}\Big)
$$

where $\mathrm{Top10}(v_i)$ is the set of ten most probable tokens that neuron writes, $y$ is the ground-truth answer, and $\lambda$ weights semantic overlap against raw activation size. The top ten neurons by $s_i$ form the set $N_\ell^{\text{task}}$. Steering multiplies their keys by $\alpha$ at every generation step and leaves all others alone.

**A worked micro-example.** The answer is "4", so $\mathrm{Tokens}(y)$ has one element. Neuron A has $|k| = 2.0$ and "4" is among its top ten tokens. Neuron B has $|k| = 3.0$ and does not. With $\lambda = 1$ (my choice; the paper does not report its value), $s_A = 2.0 \times 2 = 4.0$ and $s_B = 3.0 \times 1 = 3.0$, so the quieter neuron that writes the answer outranks the louder one that does not. With $\alpha = 3$, neuron A's contribution to the layer output triples while B's is untouched.

![Grid of MLP key activations at one layer, with the selected task neurons highlighted and shown shrunk under alpha 0.2, unchanged at alpha 1, and enlarged under alpha 3.0 while unselected neurons stay fixed](/imgs/blogs/spurious-rewards-paradox-mechanistically-understanding-how-rlvr-activates-memorization-4.webp)

**What they find.** The selected neurons have their largest mean activations at layers 19, 21 and 24, lining up with the logit-lens injection points. Steering at layer 18 has the largest effect on leakage datasets: accuracy falls by 3.8 points under suppression and rises by 4.4 under amplification. On the leakage-free set, steering produces no systematic pattern. In single traces, $\alpha = 3.0$ makes a formatting token reach top-1 one layer earlier and raises the answer probability; $\alpha = 0.2$ delays the trigger.

**The audit.** The practical contribution is a gated version. A layer-19 leakage probe scores every prompt, with the threshold set at the 99th percentile of negative-control prompts. Only above threshold does the model apply suppression ($\alpha = 0.5$ on the top 50 probe-ranked neurons at layer 19).

| Split | Gate fires | RLVR accuracy | With gated suppression |
| --- | --- | --- | --- |
| MATH-500 wrong-to-right | 79/128 | 100.0% | 85.16% |
| AIME-2025 | 0/30 | 30.0% | 30.0% |
| LiveMathBench | 0/100 | 21.0% | 21.0% |
| OlymMATH-en-easy (OOD) | 0/100 | 7.0% | 7.0% |
| OmniMATH100-rule (OOD) | 3/100 | 36.0% | 35.0% |

The MATH-500 drop is 19 questions (${109/128 = 85.16\%}$), significant by an exact McNemar test at $p = 3.81 \times 10^{-6}$. The authors call this an offline shortcut audit, not a reasoning improver.

**When it fails.** Steering effects of about four points on the full leakage set are real but modest. The neuron score uses the ground-truth answer $y$, so the global steering experiment selects neurons with label information, which is fine for analysis and not available at deployment. The probe for the gated audit is trained on the same split it later flags, and is not tested on an unseen contaminated benchmark.

## What might not transfer

- **One heavily contaminated family.** Qwen3-8B reproduces the JSD peak (at layer 33) and the logit-lens pattern, but its path-patching curve looks like the uncontaminated controls. Contamination strength seems to decide whether the circuit is legible at all.
- **The leakage label is behavioral.** "Wrong before, right after" mixes true retrieval with sampling noise and format fixes.
- **Incorrect rewards specifically.** The internal analysis never compares reward types side by side.

## Critique

**What is genuinely strong.** The convergence. Path patching, counterfactual JSD, logit lens, a dynamical fit, linear probes, layer ablations and neuron steering are different instruments with different blind spots, and they agree on a five-layer window. The LLaMA and OLMo controls get the same training and show none of the signatures, and the gated audit leaves fresh benchmarks untouched with an exact paired test.

**What is weak or under-specified.**

- The patching direction is described two ways: base activations replaced by RLVR activations in the main text, leakage and stable activations swapped in the appendix. Those are different experiments with different interpretations.
- Several per-layer curves are noisy, and no confidence bands or seed variation are reported for the patching, separation force or steering plots.
- Keep Both landing below base on MinervaMath undercuts the clean two-part-circuit framing and deserves more than one sentence.

**Missing ablations I would want.** A shuffled-layer control for the ablations, resetting three random contiguous layers to base, to show that 18 to 20 is special rather than "any three middle layers hurt". And the same analysis on a model *deliberately* contaminated with a known benchmark, where ground truth about what is memorized exists.

**What would change my mind.** If resetting a random three-layer block in the middle of the network produced a comparable drop on leakage samples, or if the probe-gated audit fired at similar rates on a benchmark built after the model's cutoff, I would stop believing the anchor is a contamination-specific trigger and read it as a generic fragile region that RLVR happens to perturb.

## What I would build with this

These are my extrapolations. First, a contamination gate in eval pipelines: if answer perplexity falls while full-text perplexity rises across RLVR checkpoints, hold the headline number until a fresh benchmark confirms it. Second, a probe-transfer test: train the layer-19 probe on MATH-500 and apply it to MinervaMath unchanged. Third, the same select-a-latent-behavior story may describe other weak-reward cases, which ties to [Goodhart-style reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) and to how narrow training shifts broad behavior in [emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms).

## References

- Yan, L., Li, R., Chen, G., Li, Q., Geng, J., Li, W., Wang, L., and Lyu, C. *Spurious Rewards Paradox: Mechanistically Understanding How RLVR Activates Memorization Shortcuts in LLMs.* ICML 2026. [arXiv:2601.11061](https://arxiv.org/abs/2601.11061), [ICML poster](https://icml.cc/virtual/2026/poster/63951), [PMLR](https://proceedings.mlr.press/v306/yan26f.html).
- Code: [github.com/idwts/How-RLVR-Activates-Memorization-Shortcuts](https://github.com/idwts/How-RLVR-Activates-Memorization-Shortcuts).
- Shao, R., et al. *Spurious Rewards: Rethinking Training Signals in RLVR.* [arXiv:2506.10947](https://arxiv.org/abs/2506.10947).
- Wu, M., et al. *Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination.* [arXiv:2507.10532](https://arxiv.org/abs/2507.10532).
- Geva, M., et al. *Transformer Feed-Forward Layers Are Key-Value Memories.* EMNLP 2021.
- On this site: [Reward hacking in the LLM era](/blog/machine-learning/reinforcement-learning/reward-hacking-llm-era-survey), [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law), [Emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms).
