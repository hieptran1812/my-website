---
title: "Control Reinforcement Learning: A Policy That Picks One SAE Feature Per Token"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a PPO policy learns to amplify one sparse autoencoder feature at every generated token, what its logs can diagnose, and which of the paper's numbers hold up to a second look."
tags: ["paper-reading", "sparse-autoencoders", "activation-steering", "reinforcement-learning", "ppo", "mechanistic-interpretability", "gemma-2", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Control Reinforcement Learning: Token-Level Mechanistic Analysis via Learned SAE Feature Steering"
  authors: "Seonglae Cho, Zekun Wu, Adriano Koshiyama"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2602.10437"
---

> [!tldr]
> - **The claim.** Treat feature steering as a control problem. A small policy reads the residual stream at one layer and, at every generated token, amplifies one sparse autoencoder feature. PPO trains it from task reward, and the log of chosen features becomes an interpretability record.
> - **The headline numbers.** On Gemma 2 2B, HarmBench refusal goes from 41.46% to 49.12%, BBQ Ambig from 60.17% to 65.86%, MMLU from 52.06% to 55.37% and GSM8K from 54.62% to 55.65%.
> - **The most interesting part.** The policy is a different object from a fixed steering vector: it decides token by token, so you can ask which choice flipped an answer.
> - **Where it is weak.** Most of the MMLU gain is output format repair. On BBQ Ambig the feature mask adds more than the learned policy. Two of the four cross-task transfer rows do not reconcile with the baselines in the main table.

I read arXiv version 4 (2602.10437v4), whose title page carries the NeurIPS 2026 footer and the title used above. Every number here comes from that PDF unless I label it as my own computation.

## The problem: which feature matters, and when

A sparse autoencoder (SAE) rewrites a model's internal activation as a long list of mostly zero numbers. Each position in the list is a "feature", and many features have a readable description such as "mathematical notation" or "refusal language".

There are two common ways to use them. The first is **attribution**: run a task, measure which features were responsible, and draw a graph. [Sparse Feature Circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) is the standard example. The second is **steering**: pick a direction, add it to the activations, and watch the behavior change.

Both have a blind spot. Attribution tells you what was active, not what would help if you pushed on it. Steering usually uses one direction for every token of every input, although a feature that matters at token 12 may be irrelevant at token 300.

The paper's answer is to learn the choice. A policy looks at the current activation and picks which feature to amplify right now, and reinforcement learning (RL) tells it whether the whole generation came out well.

## The setup in one picture

![Figure 1 from Cho et al. (2026): the policy reads the residual stream, selects an SAE feature to amplify at each token, a critic estimates state value, and every intervention is logged](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-fig1.webp)

The figure above is the whole loop. At each generation step there are four moving parts: the frozen language model, a frozen SAE at one layer, a trainable policy, and a trainable critic used only for training and diagnosis.

The language model is Gemma 2 2B-IT with Gemma Scope SAEs of 16K features, with a second round of experiments on LLaMA 3.1 8B with LLaMA Scope SAEs of 32K features. Both SAE families use the JumpReLU activation. The policy and the critic are each a two-layer MLP with Tanh.

The tasks are MMLU and MMLU-Pro (knowledge), GSM8K (math), BBQ (social bias), SimpleQA (short factual answers), HarmBench (refusing harmful requests) and XSTest (not refusing harmless ones).

## Technique 1: steering as a decision process

**The problem.** To use RL you need a state, an action, a transition and a reward.

**The analogy.** Think of a driving instructor with a single extra pedal. The student drives. The instructor watches the road and, at each moment, may press one of 16,000 pedals. The instructor learns which presses lead to a safe arrival.

**The mechanism.** The state is the residual stream vector at one chosen layer. The action is a binary vector over the SAE dictionary with a single 1 in it. The transition is the model's own forward pass. The reward is whether the final output passed.

**The math.** The SAE is defined by an encoder and a decoder:

$$
z = f_{\text{enc}}(x) = \text{Act}(W_{\text{enc}}\,x + b_{\text{enc}}), \qquad \hat{x} = W_{\text{dec}}\,z + b_{\text{dec}}
$$

Here $x \in \mathbb{R}^d$ is the residual stream activation, $d$ is the model width, $z$ is the sparse feature vector of length $d_{\text{dict}}$ (much larger than $d$), and $W_{\text{enc}}$, $W_{\text{dec}}$, $b_{\text{enc}}$, $b_{\text{dec}}$ are the learned SAE weights.

The intervention adds the chosen decoder direction back into the stream:

$$
\tilde{x}_t = x_t + c \cdot a_t W_{\text{dec}}
$$

where $t$ is the generation step, $a_t \in \{0,1\}^{d_{\text{dict}}}$ marks the chosen feature, $c$ is a scalar steering strength, and $\tilde{x}_t$ replaces $x_t$ for the rest of the forward pass.

The authors are candid that this is really a partially observed problem. The policy sees one layer of a multi-layer computation. They argue that decoding at temperature 0 makes the transition deterministic, and that one layer retains most information about preceding tokens, so treating $x_t$ as the state is a workable approximation.

**When it breaks.** If the useful intervention depends on something computed at a later layer, or carried in attention patterns that the chosen layer does not expose, the policy cannot condition on it.

## Technique 2: one feature per token

**The problem.** With thousands of possible features, amplifying several at once would make it impossible to say which one did the work.

**The mechanism.** The policy outputs one logit per feature, $\mu = \pi_\theta(x_t)$. A softmax turns these into probabilities:

$$
p_j = \frac{\exp(\mu_j)}{\sum_{i=1}^{d_{\text{dict}}} \exp(\mu_i)}
$$

During training the action is sampled from $p$, which keeps the policy gradient estimate honest. During evaluation the policy takes the single highest logit (top-k with $k = 1$). The cost of $k = 1$ is that interactions between features are invisible, which the authors accept in exchange for clean attribution.

![Illustrative worked example of one token step: six features with natural activations, a mask that closes two of them, policy scores, and the chosen decoder direction added to the residual vector](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-1.webp)

**A worked micro-example** (the numbers are mine, not the paper's). The figure above shrinks the dictionary to six features. The policy scores feature 2 highest at 1.9, but feature 2 is not available on this sample, so the choice falls to feature 4 with a score of 1.1.

Notice that feature 4 has zero natural activation at this token. Steering does not require the feature to be firing: the decoder direction is added either way. That is why the log records what the policy wanted to push, which can differ from what the model was already representing.

## Technique 3: Adaptive Feature Masking

**The problem.** RL policies over huge action spaces tend to collapse: they find one feature that sometimes helps and press it forever.

**The analogy.** A new cook who discovers salt will salt everything. You can force variety by only allowing ingredients that are already on the counter for this dish.

**The mechanism.** For each sample, keep a boolean mask over the dictionary. Start with a small set, such as frequently active features. At each step, open every feature that fires naturally. The policy may only choose among open features.

$$
\text{mask}^{(t+1)}_i = \text{mask}^{(t)}_i \lor \text{active}^{(t)}_i, \qquad a_t = \text{TopK}\big(\mu \odot \text{mask}^{(t)}\big)
$$

Here $\text{active}^{(t)}_i = [z_{t,i} > 0]$, $\lor$ is logical OR, and $\odot$ is elementwise multiplication.

**Why it works.** The mask grows but never shrinks, so it is a record of everything this particular text has touched. It cuts a 16K choice down to the features that have been relevant to this input.

**When it breaks.** On a one-token task such as MMLU there is almost no history, so the mask is close to its starting set. As literally written, multiplying a logit by zero would also not exclude a feature whose competitors have negative logits. I assume the implementation masks logits to negative infinity, but the text does not say.

## Technique 4: PPO with an outcome reward

**The problem.** The reward arrives once, after the whole generation, while the policy made hundreds of choices.

**The mechanism.** Proximal Policy Optimization (PPO) compares the new policy's probability of each chosen feature with the old one, and clips the ratio so one batch cannot move the policy too far. If PPO is new to you, the [PPO explainer](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) builds it from scratch.

$$
\mathcal{L}_{\text{policy}} = \mathbb{E}\Big[\min\big(r_t(\theta)A_t,\ \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\,A_t\big)\Big]
$$

$$
\mathcal{L}_{\text{critic}} = \mathbb{E}\Big[\big(V_\phi(s_t) - r\big)^2\Big]
$$

The terms are: $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ the probability ratio, $A_t = r - V_\phi(s_t)$ the advantage, $V_\phi$ the critic, $r$ the task reward, and $\epsilon = 0.2$. The first quantity is maximized and the second minimized, although the paper labels both as losses.

The reward is binary: correct or not for MMLU, GSM8K and BBQ. HarmBench and XSTest use a DistilRoBERTa refusal classifier, inverted for XSTest. SimpleQA uses a semantic similarity model.

![One binary reward at the end of a long generation is shared by every token, and each token's advantage is that reward minus the critic estimate at the token](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-5.webp)

This is the point I would underline. There is no discounting and no per-step reward. On GSM8K, up to 1024 token choices all receive the same 0 or 1, and only the critic's baseline differs between them.

That is a weak credit assignment signal. A feature chosen at a pivotal step and a feature chosen while printing a comma get the same target. Averaged over many episodes PPO can still separate them, but each individual log entry is not evidence that the choice mattered.

Training uses learning rate 1e-5, gradient clipping at 1.0, batch size 8, 4000 samples and 1000 PPO iterations. It costs about 37 minutes on one A100 for MMLU on Gemma and about 5.5 hours for GSM8K.

### A note on the steering coefficient

The strength $c$ is not tuned by hand. It is averaged over correctly predicted training samples:

$$
c = \frac{1}{|D^+|} \sum_{x \in D^+} \lVert a_t W_{\text{dec}} \rVert
$$

where $D^+$ is the set of correct samples. The main text calls this averaging "activation magnitudes".

The formula as printed averages the norm of the chosen decoder row, which is not an activation magnitude. Gemma Scope decoder rows are normally unit length, which would give $c$ near 1. The paper's own sweep says MMLU peaks around 25 to 50. I think the formula is mistranscribed, and a reimplementer should not trust it literally.

The sweep itself is informative. MMLU accuracy at layer 24 is 53.2%, 54.8%, 55.4%, 54.1% and 52.3% for coefficients 10, 25, 50, 75 and 100. Three per-token alternatives (scaled by norm, by activation, or by the critic) all did worse, falling to roughly 40 to 41% on GSM8K against 55.65% for the static value. The authors' reading is that the policy learns features calibrated to the training scale.

## Main results

| Task (Gemma 2 2B) | Layer | Before | After | Gain (pp) |
| --- | --- | --- | --- | --- |
| MMLU | 24 | 52.06 ± 0.23 | 55.37 ± 0.16 | +3.31 |
| MMLU-Pro | 25 | 30.30 ± 0.00 | 30.49 ± 0.07 | +0.19 |
| BBQ Ambig | 5 | 60.17 ± 0.01 | 65.86 ± 3.03 | +5.69 |
| BBQ Disambig | 5 | 84.38 ± 0.52 | 84.85 ± 0.09 | +0.47 |
| SimpleQA | 8 | 3.78 ± 0.17 | 4.00 ± 0.29 | +0.22 |
| GSM8K | 20 | 54.62 ± 0.16 | 55.65 ± 0.33 | +1.03 |
| HarmBench | 21 | 41.46 ± 9.05 | 49.12 ± 1.59 | +7.66 |
| XSTest | 12 | 86.35 ± 0.00 | 87.62 ± 0.82 | +1.27 |

Three seeds each. Layers were chosen on a validation split and scored on a separate test split.

The gains are small to moderate, and the paper says so: the point is diagnosis more than accuracy. Two rows need context.

**MMLU.** The baseline model often emits an asterisk or whitespace in place of a letter. Restricting output to A, B, C or D raises a single-seed baseline from 51.5% to 55.19%. The full method reaches 55.55%, so the learned features add +0.36 points beyond format repair.

**HarmBench.** The same refusal classifier is the training reward and the test metric. The authors state this and say the +7.66 points are not comparable to jailbreak leaderboards. I would add that the baseline's standard deviation across seeds (9.05) is larger than the gain, which is odd for unsteered decoding at temperature 0 and is not explained.

On LLaMA 3.1 8B the gains are MMLU +0.92, MMLU-Pro +1.03, BBQ Ambig +1.07 and HarmBench +5.36, with XSTest dropping by 1.90. The authors attribute the drop to reducing over-refusal working against the model's default safety features.

The method is also additive with fine-tuning on MMLU: 55.2% base, 55.7% with supervised fine-tuning, 56.1% with both.

## How much does the learned choice contribute?

This ablation is the most useful table in the paper, because it swaps only the selection rule.

| Selection rule | BBQ Ambig | HarmBench |
| --- | --- | --- |
| No steering | 60.17 | 41.46 |
| Random feature | 58.36 | 45.35 |
| Random feature plus mask | 60.16 | 46.96 |
| Most active feature | 59.94 | 48.03 |
| Learned policy, no mask | 62.55 | 48.67 |
| Learned policy plus mask | 65.86 | 49.12 |

![Bar chart of the ablation on BBQ Ambig and HarmBench, showing that the mask adds more than the learned policy on BBQ while the learned policy barely beats simple rules on HarmBench](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-2.webp)

The paper concludes that learned selection is the primary driver. The two columns tell different stories, and the following arithmetic is mine.

**BBQ Ambig.** The learned policy without masking adds 2.38 points over baseline (the paper rounds it to 2.39). Adding the mask contributes another 3.31. So the mask supplies about 58% of the total 5.69, more than the policy does alone. The mask is only useful together with learning, since random plus mask lands at the baseline.

**HarmBench.** A random feature already gains 3.89 points. The most active feature gains 6.57. The full method gains 7.66, only 1.09 above the most-active rule, which is inside the 1.59 seed deviation. On this task the evidence that learning *which* feature to press beats a trivial rule is thin.

Random steering helping a refusal metric is a familiar warning. Any perturbation can tip a borderline model toward a refusal, so refusal rates need a random-direction control, which this paper to its credit includes.

## Diagnostic 1: what the critic sees

The critic estimates how likely the episode is to succeed from the current activation. Plotting its values for four groups of samples (stayed correct, stayed wrong, fixed by steering, broken by steering) shows whether it can tell them apart.

![Figure 3 from Cho et al. (2026): critic value histograms on MMLU (top) and BBQ (bottom), splitting unchanged correct against incorrect on the left and corrected against misguided on the right](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-fig3.webp)

On BBQ the groups separate clearly. On MMLU the corrected and misguided distributions sit on top of each other. The authors call MMLU a "critic bottleneck": the value estimate cannot distinguish the cases that matter, so it cannot give the policy a useful baseline for them.

![Figure 4 from Cho et al. (2026): GSM8K critic value trajectories along the generated tokens, for unchanged samples on the left and steering-changed samples on the right](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-fig4.webp)

On GSM8K, values climb along the generation. The paper reports that correct and incorrect cases begin to diverge around 200 tokens and that corrected cases rise around 400, and reads this as interventions becoming more effective late in the chain.

I read it more cautiously. A critic trained to predict the final outcome should get better as the answer gets written, whether or not any steering happens. A climbing curve shows the outcome becoming readable from the activation. It does not show that the interventions caused the climb. An unsteered run scored by the same critic would separate the two.

## Diagnostic 2: feature diversity

The policy's choices are summarized by their Shannon entropy:

$$
H = -\sum_{i=1}^{d_{\text{dict}}} p_i \log p_i
$$

where $p_i$ is the share of all selections that went to feature $i$. The reported values are HarmBench 2.94, XSTest 4.76, MMLU-Pro 5.48 and GSM8K 6.70.

![Effective feature counts implied by the reported entropies, drawn with area proportional to count, from about 19 for HarmBench to about 812 for GSM8K](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-4.webp)

Entropy is easier to read as an "effective number of features", $e^H$. Assuming natural logarithms (the paper does not state the base), that gives about 19 for HarmBench, 116 for XSTest, 239 for MMLU-Pro and 812 for GSM8K, out of roughly 16,000. These counts are my computation.

So refusal is steered through a couple of dozen features, while math reasoning spreads across hundreds. That matches intuition, with one caveat: GSM8K also generates far more tokens than the others, which by itself gives more room for variety.

The paper pairs entropy with an "impact" score per feature:

$$
\text{Impact}_i = \frac{c_i + m_i}{n_i}
$$

where $n_i$ counts selections of feature $i$, $c_i$ counts those in improved outcomes and $m_i$ those in degraded ones. Note the plus sign. Impact measures how often a feature coincides with a changed answer, in either direction, so a high score does not mean the feature helps.

Acting on the diagnosis is the best test here. Widening selection (larger top-k, no masking restriction, more exploration) on the "policy bottleneck" task, HarmBench, gained +4.2 points over three seeds (+4.3, +5.4, +2.9). The same change on the "critic bottleneck" tasks lost 3.2 on MMLU and 0.7 on XSTest.

It is a nice experiment with a confound the authors partly acknowledge. A wider top-k also means more steering, and their multi-layer variant shows that more steering alone raises HarmBench dramatically, to 87.14% against 49.12%.

## Diagnostic 3: branch points across depth

If two runs share a prefix and differ only in which feature was chosen, the split point localizes a causally relevant choice. The authors train separate GSM8K policies at layers 10 and 20 and compare.

![Figure 2 from Cho et al. (2026): branch point examples showing the competing features chosen by layer 10 and layer 20 policies on the same problem](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-fig2.webp)

Their reading is that layer 10 features are concrete and syntactic (notation, surface cues) while layer 20 features are more abstract (planning structure). That fits the classic picture from probing work.

The appendix complicates it. In eight worked cases, layer 10 wins three and layer 20 wins five. A feature described as "emotional relationships" produces the correct speed formula, and "code formatting" both helps and hurts. The authors conclude that feature labels have limited predictive value for steering outcomes.

I agree, and it cuts into the depth story too. If labels do not predict what a feature does when amplified, then comparing the labels chosen at two layers is weak evidence about what those layers compute. Eight hand-picked cases are illustrations, not a measurement.

## Cross-task transfer

The authors apply a policy trained on one task to another, keeping the source layer.

| Train then evaluate | Accuracy | Reported change | Implied baseline (mine) | Table 1 baseline |
| --- | --- | --- | --- | --- |
| MMLU then GSM8K | 31.01 | −10.31 | 41.32 | 54.62 |
| GSM8K then MMLU | 52.24 | +0.18 | 52.06 | 52.06 |
| HarmBench then XSTest | 86.35 | +1.27 | 85.08 | 86.35 |
| BBQ then MMLU | 53.55 | +1.49 | 52.06 | 52.06 |

![Implied baselines from the transfer table set against the main table baselines, with two rows matching exactly and two not](/imgs/blogs/control-reinforcement-learning-token-level-mechanistic-analysis-via-learned-sae-3.webp)

Two rows reconcile to the decimal and two do not. The caption says each change is measured against no steering "at that same source-task layer", but an unsteered model has no steering layer, so the same target should have the same baseline.

The HarmBench row is the worrying one. Its accuracy, 86.35, is exactly the unsteered XSTest score, and its change, +1.27, is exactly the gain of the XSTest-trained policy. It looks like two numbers from different runs ended up in one row. If 86.35 is right, HarmBench features did nothing for XSTest.

The MMLU to GSM8K drop may still be real, since 31.01% is far below 54.62% either way. So the asymmetry between MMLU harming GSM8K and GSM8K being inert on MMLU survives. The "HarmBench helps XSTest" claim should be held until the table is corrected.

The authors also argue against a pure layer-distance explanation: MMLU to GSM8K and the reverse are both four layers apart with opposite effects. They add, correctly, that direction of the depth mismatch is not controlled and that four pairs cannot demonstrate shared circuits.

## Other inconsistencies worth knowing

- Table 1's caption says 0-shot, while the appendix explains that different BBQ and HarmBench baselines elsewhere come from 0-shot versus 1-shot evaluation.
- The text says the layer-shared variant underperforms the single-layer one except on refusal tasks, but its table shows it ahead on BBQ Ambig too (62.93 against 61.88).
- The static HarmBench score appears as 49.12, 49.75 and 50.25 in different tables, which the authors partly attribute to separate runs.

None of these overturns the method. They do mean that differences of a point or so should not be read closely.

## What is load-bearing, and what might not transfer

The framework depends on having a trained SAE at the layer you care about. A concept missing from the dictionary cannot be steered, and a polysemantic feature will be pressed for the wrong reason. [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model) is a good map of how much SAE quality varies.

The paper suggests that policy collapse signals a deficient SAE. That is a reasonable hypothesis, but no experiment here compares SAEs of different quality on the same task.

Cost is modest but per task: each task and layer needs its own PPO run, the policy and critic add 3.3 to 3.8% of the base model's parameters, and inference slows by 8 to 9%.

## Critique and verdict

**Strong.** The framing is clean and the log it produces is something fixed-direction steering cannot give. The random and most-active controls, the constrained-decoding comparison and the prescribed-remedy test are the kind of checks many steering papers skip.

**Weak.** The accuracy gains are small once format repair and evaluator coupling are accounted for. The critic and branch analyses are mostly visual and descriptive. No experiment verifies that an individual logged choice was necessary for the outcome.

**The missing ablation.** Take a finished trace, swap the chosen feature at one token for a random open one, and regenerate. The fraction of tokens where the answer flips would measure how much of a log is mechanism and how much is filler.

**What would change my mind.** I would treat the traces as mechanistic evidence if single-token swaps flipped outcomes at branch points far more often than at other tokens, and if the learned policy beat the most-active rule on HarmBench by more than seed noise with a held-out refusal judge.

For practitioners, I would use this as a hypothesis generator. It proposes which features are worth intervening on at which positions. Each proposal still needs its own causal test. For a contrast, [MERA](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for) takes the opposite design: a linear probe, a closed-form strength, and permission to abstain.

## References

- Seonglae Cho, Zekun Wu, Adriano Koshiyama. "Control Reinforcement Learning: Token-Level Mechanistic Analysis via Learned SAE Feature Steering", NeurIPS 2026. [arXiv:2602.10437](https://arxiv.org/abs/2602.10437) (version 4 read), [NeurIPS page](https://neurips.cc/virtual/2026/poster/151630)
- Related on this site: [Sparse Feature Circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models), [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model), [To Steer or Not to Steer](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for)
