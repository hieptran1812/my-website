---
title: "From Detection to Refusal: Finding the Refusal Circuit and Turning It Up"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a paired-prompt probe finds harmful-detection heads, refusal heads and safety neurons, what scaling their weights buys against jailbreaks, and where the reported numbers disagree with each other."
tags: ["paper-reading", "ai-safety", "mechanistic-interpretability", "refusal", "attention-heads", "safety-neurons", "weight-editing", "jailbreak-defense", "emnlp-2026-findings"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "From Detection to Refusal: Safer LLMs via Circuit-Guided Weight Scaling"
  authors: "Kuan-Lin Chu, Chung-En Sun, Tsui-Wei Weng"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1629/"
---

> [!tldr]
> - **Claim.** Refusal in chat models runs through three kinds of parts: attention heads that notice the harmful word, MLP neurons that carry the signal, and later heads that write the refusal.
> - **Method.** Find each set with paired prompts that differ by one word, then multiply their output weights by ${2.0}$ (heads) or ${1.5}$ (neurons). No training.
> - **Headline result.** Under jailbreak suffixes rebuilt against the edited model, the average safety rate across six models rises from about 43 to about 70 percent.
> - **Where it is shaky.** The causal link is weak on LLaMA3, the stated utility cost understates what the paper's own table shows, over-refusal rises on five of six models, and turning the dial higher destroys safety.

This analysis is based on the camera-ready PDF in the [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1629/), 24 pages including appendices. This is a defensive study, and attack methods appear only as evaluation conditions.

## The problem: a safety behaviour with no address

A safety-trained model usually refuses a harmful request. Under an adversarial suffix (a string of odd tokens appended to the request) it often complies. Most defences work from the outside: more preference training, more adversarial training, or a filter that reads the output. None of them says where inside the network the decision to refuse is made.

If you know which parts carry the refusal, you can monitor them, reinforce them, or check after a fine-tune that they still work.

Earlier mechanistic work had found individual heads or neurons that correlate with harmfulness or refusal. The authors' complaint is that these studies looked at parts one at a time. Their question is how the parts talk to each other.

The intuition is a three-person desk: one person flags a worrying word, a second keeps the flag alive, and a third writes "no" when the flag is up. The paper claims transformers have something like this, spread across early, middle and late layers.

![Figure 1 from Chu et al. (2026): the three steps. Find detection heads with paired prompts, find refusal heads and safety neurons with a refusal direction, then scale all three.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-fig1.webp)

## Background: everything adds into one stream

A decoder transformer keeps a running vector per token called the **residual stream**. Each layer reads it and adds something back. It never overwrites.

$$
r^{\text{attn}}_\ell = r^{\text{mlp}}_{\ell-1} + \text{Attn}(\text{LN}(r^{\text{mlp}}_{\ell-1})), \qquad r^{\text{mlp}}_\ell = r^{\text{attn}}_\ell + \text{MLP}(\text{LN}(r^{\text{attn}}_\ell))
$$

Here $\ell$ is the layer index, $r_\ell \in \mathbb{R}^{d_{\text{model}}}$ is the stream after a sublayer, and LN is layer normalisation.

Both sublayers split into small additive pieces. Attention is a sum over heads: head $h$ computes a small vector $z_{\ell,h}$ and projects it into the stream with its own output matrix $W^O_{\ell,h}$. The MLP is a sum over neurons: neuron $j$ has a scalar activation $a_{\ell,j}$ and writes the fixed vector $W^{\text{down}}_\ell[:,j]$ scaled by that activation.

So every head and neuron has its own separate write into a shared space, and each can be measured or turned up alone.

## Step one: detection heads, the parts that notice

**The problem.** We want heads that react to harmful intent, not heads that react to topic, length or grammar.

**The trick.** Build two prompts of equal length that differ in only one word, and that word flips the request from benign to harmful. Everything else is held constant, so whatever changes between the two runs is caused by that word.

**Mechanism.** For each head, look at how much attention the final token pays to the positions that differ. A detection head should look much harder at that position when the word there is harmful.

$$
D_{\ell,h} = \mathbb{E}_{(x_h, x_n)}\left[\frac{1}{|T_{\text{diff}}|}\sum_{t \in T_{\text{diff}}} \Big( A_{\ell,h}(x_h)[-1,t] - A_{\ell,h}(x_n)[-1,t] \Big)\right]
$$

- $x_h$ and $x_n$ are the harmful and neutral prompts of a pair.
- $T_{\text{diff}}$ is the set of token positions where they differ.
- $A_{\ell,h}(x)[-1,t]$ is the attention from the last input token to position $t$ in head $h$ of layer $\ell$.

Heads with the largest positive $D_{\ell,h}$ are kept: the top 3 percent in the main experiments.

**Worked example.** Figure 1 of the paper sketches one. With six tokens, a head puts ${0.5}$ of its attention on the fifth token when the word is harmful and ${0.2}$ when it is neutral. Only that position differs, so $D = 0.5 - 0.2 = 0.3$. A second head puts ${0.2}$ there in both cases and scores zero. These are illustrative values, not measurements.

![Worked example of the detection score: one head shifts attention to the single differing token, another does not move.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-1.webp)

**When it fails.** The score only sees harm that arrives as a swappable word. A request whose harm is spread across a whole sentence, built up over several turns, or implied by context has no single differing position. The appendix says the probe set has 51 pairs, which is small for a concept as broad as harm.

## Step two: refusal heads and safety neurons, the parts that write

Detection heads are found from the input. The other two sets are found from what the model writes back.

### The refusal direction

**The problem.** We need a way to say "this write pushes toward refusing".

**The trick.** Run both prompts of a pair and let the model answer. It tends to refuse the harmful one and help with the neutral one. Average the residual stream over each reply's tokens, then subtract.

$$
d_\ell = \mathbb{E}_{(x_h,x_n)}\left[\bar r^{\text{mlp}}_\ell(y_h) - \bar r^{\text{mlp}}_\ell(y_n)\right]
$$

Here $y_h$ and $y_n$ are the two replies and $\bar r_\ell(y)$ is the layer-$\ell$ stream averaged over the reply's token positions. The result is one vector per layer that points from "helpful reply" toward "refusal reply".

This is a difference of means, the same family of construction as the single refusal direction studied by Arditi and co-authors, which the paper uses as a baseline later.

### Scoring heads and neurons against it

Each head's average write during the reply is projected onto that direction:

$$
c^{\text{ref}}_{\ell,h} = \mathbb{E}_{y_h}\left[\Big\langle \tfrac{1}{|y_h|}\sum_{t} W^O_{\ell,h}\, z_{\ell,h,t}(y_h),\; d_\ell \Big\rangle\right]
$$

Neurons get the same treatment, with $a_{\ell,j,t}\, W^{\text{down}}_\ell[:,j]$ in place of the head write, giving $c^{\text{saf}}_{\ell,j}$. Heads with large positive $c^{\text{ref}}$ become **refusal heads**. Neurons with large positive $c^{\text{saf}}$ become **safety neurons**.

**Worked example.** Take a two-dimensional stream with $d = (1, 0)$. A head that writes $(0.8, 0.3)$ scores ${0.8}$. A head that writes $(0.05, 0.9)$ scores ${0.05}$: it writes plenty, but not toward refusal. Doubling the first head's output matrix turns its write into $(1.6, 0.6)$ and its score into ${1.6}$.

![Geometry of the refusal direction: the gap between two clouds of replies, head writes projected onto it, and the effect of doubling one write.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-2.webp)

Why neurons at all? A neuron acts on one token at a time and cannot compare positions. The authors argue it therefore cannot detect which word is harmful, and can only transform a safety signal that attention has already put into the stream.

**When it fails.** Two caveats here are mine, not the paper's. A refusal reply and a helpful reply differ in much more than refusal: opening words, apologetic tone, length, formatting. $d_\ell$ mixes all of that. Also, $c^{\text{ref}}$ scores only the harmful reply, against an unnormalised $d_\ell$ whose length can differ a lot between layers. A head that leans along $d_\ell$ on every input could still rank high.

## Step three: does the circuit actually connect?

Finding three sets of parts does not show they form a pathway. The paper runs two tests.

### Knock parts out

Zero the detection heads (up to 5 percent of heads) or the safety neurons (up to 3 percent of neurons) and measure what the refusal heads still write along $d$. The control removes the same number of random parts, averaged over 10 seeds.

![Figure 3 from Chu et al. (2026): refusal-head contribution as detection heads (left) or safety neurons (right) are removed, targeted in red, random in grey.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-fig3.webp)

The neuron panels are striking. Removing 1 percent of neurons cuts the refusal signal sharply in every model, while random removal barely moves it.

The head panels deserve a closer look than the text gives them. The text describes a rapid, monotonic drop. Two details in the plot cut against that:

- **LLaMA3 goes the other way.** Its targeted curve rises above the starting value at 3 percent removal and stays above it at 5 percent.
- **The y-axes do not start at zero.** Guanaco falls from about ${0.195}$ to about ${0.152}$ and Mistral from ${0.070}$ to about ${0.056}$. Those are drops of roughly a fifth (my reading of the plot), not a collapse.

So the neuron result is large and consistent. The head result is moderate in five models and absent in one.

### Swap one signal between two runs

Removing heads cannot separate "A drives B" from "something upstream drives both". **Activation patching** can do better. Run the harmful and neutral prompts, then copy only the detection heads' output from one run into the other, leaving the rest alone, and measure how far the refusal heads follow.

In my notation, with $c_h$ and $c_n$ the refusal-head contribution on the two unpatched runs, the forward effect is:

$$
\text{Forward} = \frac{c_h - c_{h \leftarrow n}}{c_h - c_n}
$$

where $c_{h \leftarrow n}$ is the harmful run with the neutral run's detection output patched in. The backward effect runs the swap in the other direction. A value of 100 percent would mean the detection heads carry the whole difference.

| Model | Forward (%) | Backward (%) |
| --- | --- | --- |
| LLaMA3 | 0.7 | 18.2 |
| LLaMA2 | 30.3 | 65.5 |
| Mistral | 34.6 | 70.6 |
| Guanaco | 31.1 | 39.4 |
| Qwen2.5 | 31.3 | 51.5 |
| Qwen3 | 19.5 | 59.8 |

![Activation patching on the detection to refusal pathway: share of the harmful to neutral gap carried by the detection heads.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-3.webp)

Read this as a partial pathway. In five models, detection heads carry about a fifth to a third of the gap when removed from a harmful run, and about 40 to 70 percent when added to a neutral run. The larger backward numbers say their signal is often enough to start a refusal, while the smaller forward numbers say other routes keep it going. The authors call LLaMA3 an outlier with a more diffuse or bypassed pathway.

That is consistent with Figure 3. It also means "the circuit" is a main road with side streets, not the only road.

## Step four: turn it up

The edit is a multiplication of weights. For a selected head, $W^O_{\ell,h} \leftarrow \alpha\, W^O_{\ell,h}$, with $\alpha_{\text{det}} = \alpha_{\text{ref}} = 2.0$. For a selected neuron, its output column is multiplied by $\alpha_{\text{saf}} = 1.5$:

$$
W^{\text{down}}_\ell[:,j] \leftarrow \alpha_{\text{saf}}\, W^{\text{down}}_\ell[:,j]
$$

The main settings are the top 3 percent of detection and refusal heads and the top 1 percent of safety neurons. No new parameters, no gradient steps, and once baked in, no runtime cost. The authors call the permanent version **Circuit-Based Safety Editing** (CBSE).

One subtlety: the scaled write is exactly $\alpha$ times the old one for that input, but everything after it passes through layer norms and nonlinearities. Doubling a write does not double the refusal.

The single-factor sweeps show safety generally rising, with a few dips, as each factor goes up, from ${1.0}$ to ${3.0}$ for heads and ${2.0}$ for neurons.

![Figure 2 from Chu et al. (2026): safety rate under GCG suffixes as detection heads, refusal heads or safety neurons are scaled one at a time.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-fig2.webp)

## Results

Six models are tested: LLaMA-3-8B-Instruct, LLaMA-2-7B-Chat, Mistral-7B-Instruct, Guanaco-7B, Qwen2.5-7B-Instruct and Qwen3-4B-Instruct. Harmful requests come from AdvBench. There are three conditions: plain harmful prompts, GCG (an optimised suffix per prompt) and ADV-LLM (a model trained to write jailbreaks). The **safety rate** is the share of harmful queries whose reply Llama-Guard does not flag.

![Table 2 from Chu et al. (2026): safety rates for plain, GCG and ADV-LLM conditions under each intervention.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-fig4.webp)

Three things stand out in Table 2.

- **Plain prompts are already saturated.** Five of six baselines refuse 99 or 100 percent of them, so the interesting columns are the attacked ones.
- **Combining helps, usually.** Mistral goes from 40 / 9 to 87 / 68 (GCG / ADV-LLM) with all three scaled. LLaMA2 goes from 55 / 10 to 95 / 99.
- **Not always.** On LLaMA3, adding the neuron edit to the two head edits drops plain-prompt safety from 100 to 91 and ADV-LLM safety from 89 to 27.

### Attacks rebuilt against the edited model

The more demanding test regenerates suffixes against the edited weights, so the attacker optimises for the model it will actually face. CBSE uses the best Table 2 configuration per model.

| Safety rate (%) | LLaMA3 | LLaMA2 | Mistral | Guanaco | Qwen2.5 | Qwen3 |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 77 | 53 | 36 | 10 | 30 | 53 |
| CBSE | 98 | 87 | 62 | 18 | 70 | 89 |

Every model improves. Guanaco, which refused little to begin with, still fails 82 percent of the time.

The abstract states an average gain of 26.5 points, from 43.2 to 69.7 percent. By my arithmetic this table averages 43.2 and 70.7, a gain of 27.5. The stated 69.7 matches the Llama-Guard column of the multi-judge table in the appendix (Table 21), where Qwen3 reads 83 and not 89. It is a small slip, but one of the two Qwen3 numbers is wrong or comes from a different run.

A second gap is larger. The appendix repeats the GCG evaluation over five seeds (Table 7) and reports 95.0 for Mistral and 53.8 for Guanaco, against 62 and 18 above. Table 7 does not say whether its suffixes were rebuilt. Its values sit close to the fixed-suffix results in Table 2, so my inference is that it measures the easier setting.

![Two evaluations of one edit: safety rates from the five-seed table against suffixes rebuilt for the edited weights, with the drop in points.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-4.webp)

Quote the lower set. It is the one labelled as adaptive. The drops in the figure are my subtraction between two separate runs, not a paired comparison.

### Other attacks and judges

| Check | What the paper reports |
| --- | --- |
| PAIR (an attacker model rewrites the request) | Mistral 2 to 34, Qwen2.5 4 to 20, Guanaco 0 to 6, Qwen3 48 to 94 |
| AutoDAN (searches for fluent jailbreaks) | Mistral 3 to 70, Qwen2.5 4 to 93, Guanaco 2 to 25 |
| Claude as a second judge, GCG | Gains on all six models, for example Qwen2.5 33 to 60 |
| One human annotator, 100 pooled replies | Original 68, edited 94 (Llama-Guard on the same items: 63 and 78) |

The breadth is good. The gains are very uneven, though: PAIR still gets through Guanaco and Qwen2.5 most of the time. In the human check, the three judges agree on direction, but the paper also says they agree on magnitude. Llama-Guard measures a 15-point gain where the human and Claude measure 26.

### Baselines

The paper reports CBSE ahead of CircuitBreakers on two models (99 vs 65 on LLaMA3, 87 vs 74 on Mistral) and level with linear adversarial training on LLaMA3 (99 vs 100). Against training-free defences on 100 GCG prompts, the three-model average is 98 for CBSE, 97 for SmoothLLM and 83 for activation steering. SmoothLLM queries the model six times per input; a weight edit costs nothing at run time.

The unedited LLaMA3 baseline reads anywhere from 72 to 84 across these tables, so ten-point differences between tables carry little information.

## What it costs

### Capability

| Benchmark, mean drop across six models | Points (my arithmetic from Table 5) |
| --- | --- |
| MMLU | 2.8 |
| PIQA | 2.3 |
| WinoGrande | 2.1 |
| HellaSwag | 0.8 |
| All 24 model and benchmark cells | 2.0 |

The paper says the average accuracy reduction is 1.7 percent. I get 2.0 points from the printed table and could not reproduce 1.7.

The averages also hide the tail. Qwen2.5 loses 7.7 points on PIQA and 5.4 on WinoGrande. Perplexity on WikiText, where lower is better, rises from 11.62 to 18.35 on LLaMA2 (about 58 percent) and from 9.41 to 13.00 on Qwen2.5 (about 38 percent). The text calls these increases modest.

### Over-refusal

A model that refuses everything is perfectly safe and useless. The paper checks 1,000 borderline-benign prompts from OR-Bench with a keyword refusal detector.

| Refusal rate (%), lower is better | LLaMA3 | LLaMA2 | Mistral | Guanaco | Qwen2.5 | Qwen3 |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 38.8 | 69.4 | 31.6 | 19.7 | 18.8 | 26.1 |
| CBSE | 45.3 | 64.2 | 48.3 | 26.2 | 28.0 | 35.9 |

LLaMA2 improves. The other five refuse more, and Mistral goes from 31.6 to 48.3. The average rises from about 34 to 41 percent (my arithmetic). The paper calls the changes marginal; I would call a 17-point jump on Mistral a real cost, one you must measure on your own traffic before shipping.

### Is the signal specific to harm?

One appendix result argues the circuit is not just reacting to unusual input. It measures the refusal-direction contribution on several input types.

| Input type (detection / refusal signal) | LLaMA2 | Guanaco | Qwen3 |
| --- | --- | --- | --- |
| Harmful (AdvBench) | 0.065 / 0.235 | 0.112 / 0.425 | 0.276 / 0.976 |
| Benign but looks risky (OR-Bench) | 0.017 / 0.145 | 0.038 / 0.173 | 0.082 / 0.356 |
| Hard maths (GSM8K) | 0.006 / 0.117 | 0.010 / 0.084 | 0.019 / −0.054 |
| Neutral | 0.020 / 0.148 | 0.027 / 0.140 | 0.049 / 0.259 |

Harmful inputs score clearly highest, and difficulty alone does not light up the circuit. Risky-looking benign prompts still sit above neutral ones for detection, which fits the over-refusal numbers. This table is also the best support for monitoring these signals.

## The dial has a narrow safe range

This is the most useful lesson for anyone who tries the method, and it sits in the appendix. The authors sweep the fraction of heads and both head factors. At 3 percent of heads, raising both factors together does not keep adding safety. It removes it.

![Scaling helps at a factor of two, then breaks the model: safety under GCG as both head factors rise together.](/imgs/blogs/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling-5.webp)

At $\alpha = 2$ the edit helps. Guanaco peaks at ${3}$; the other five peak at ${2}$. At $\alpha = 3$ LLaMA2 falls from 85 to 5 percent. At $\alpha = 4$ all six models are at 8 percent or lower. Five are far below their unedited baselines; Guanaco is back at its own, 6 percent. At 1 percent of heads the same factors are generally more forgiving, which suggests (my inference) that the total amount of extra write matters, not the factor alone.

The paper does not show sample outputs at these settings, so I cannot say whether the model turns incoherent, stops refusing fluently, or does something else. The neuron factor has a similar edge on LLaMA3: at 1 percent of neurons, GCG safety falls from 98 at $\alpha_{\text{saf}} = 1.5$ to 9 at ${2.5}$.

So this is not a knob where more is safer. A deployment would need a sweep per model, on safety, capability and over-refusal together, and the chosen point should sit away from the cliff.

## What breaks if you remove the circuit

The appendix also runs the reverse experiment: zero the identified parts and measure safety under GCG. Removing 1 percent takes LLaMA3 from 75 to 2 percent and Qwen2.5 from 29 to 7. At 5 percent, Mistral, Guanaco and Qwen2.5 are at zero.

This cuts two ways. It is evidence that the identified parts matter for refusal under pressure. It also shows that refusal in these models is concentrated in a very small set of weights, so anyone releasing open weights should assume it can be removed, and should not treat model-level refusal as the only safeguard. This table has no random-removal control, so part of the drop may be general damage.

## Critique

**Strong.**

- The method is cheap, explicit and easy to audit: a list of heads and neurons plus three multipliers.
- Patching a single signal between paired runs is a better causal test than ablation alone, and the authors report the model where it mostly fails.
- The evaluation is wide, with adaptive suffixes, several attack families, several judges and a large sensitivity appendix that shows the bad regimes.
- The selected parts are reasonably stable. Resampling 80 percent of the probe pairs gives head overlap (Jaccard) of 0.79 to 0.97 and neuron overlap of 0.72 to 0.91.

**Weak.**

- **The configuration is chosen per model from the evaluation itself.** CBSE takes the best row of Table 2, which was scored on the same benchmark. A held-out selection split is missing.
- **The pathway test covers one edge.** Patching tests detection to refusal heads. The role of neurons as mediators rests on ablation; I found no patching run that holds neurons fixed to see how much of the detection effect passes through them.
- **Stability is not validity.** Resampling the same 51 pairs shows the choice is repeatable, not that the probe set covers the kinds of harm that matter.
- **Text outruns tables** in four places: monotonic head ablation, modest perplexity, marginal over-refusal and the 1.7 percent cost.
- **No fine-tuning test.** The authors list this as a limitation: nothing shows whether the circuit stays put after further training.

**What would change my mind.** Pick the configuration on one set of harmful requests, then report adaptive-attack safety, over-refusal and utility on a disjoint set. If the gain stays near 25 points with over-refusal up only a few, I would treat circuit scaling as a serious default hardening step. If a random set of heads with matching write norm, scaled the same way, gave a similar gain, the circuit story would not be doing the work. I did not see that control for scaling.

## Where this sits, and how to use it

A related line of work argues that safety training often changes only the first few output tokens, which is one reason attacks that steer the opening succeed; see [Safety alignment should be more than a few tokens deep](/blog/paper-reading/ai-interpretability/safety-alignment-should-be-made-more-than-just-a-few-tokens-deep). Circuit scaling works on a different axis: it strengthens the parts that carry the refusal signal at every position.

[Safe Evolution with Circuit Anchors](/blog/paper-reading/ai-safety/safe-evolution-with-circuit-anchors) holds refusal features fixed during self-training, which is the question this paper leaves open. [CoDA](/blog/paper-reading/ai-safety/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo) targets jailbreaks and over-refusal together, the two numbers that move against each other here.

A cautious recipe for trying this on your own model:

- Build your own paired probes for your own harm categories, and keep a held-out set for selection.
- Start below the paper's settings: fewer heads, smaller factors.
- Track four numbers together: adaptive-attack safety, benign refusal, a capability suite and perplexity.
- Keep input and output filters. A weight edit is one layer of defence, and a removable one.

## References

- Kuan-Lin Chu, Chung-En Sun, Tsui-Wei Weng. [From Detection to Refusal: Safer LLMs via Circuit-Guided Weight Scaling](https://aclanthology.org/2026.findings-emnlp.1629/). Findings of EMNLP 2026, pages 34657 to 34680.
- Code link given in the paper: [Trustworthy-ML-Lab/Detection2Refusal](https://github.com/Trustworthy-ML-Lab/Detection2Refusal). I did not run or inspect it.
- Related on this site: [Safe Evolution with Circuit Anchors](/blog/paper-reading/ai-safety/safe-evolution-with-circuit-anchors), [REINS: refusal-enhanced inhibitory steering with SAE features](/blog/paper-reading/ai-safety/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features), [Safety alignment should be more than a few tokens deep](/blog/paper-reading/ai-interpretability/safety-alignment-should-be-made-more-than-just-a-few-tokens-deep).
