---
title: "SafeSteer: Steering a Multimodal Model Toward Refusal While It Decodes"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "SafeSteer re-ranks a vision-language model's next-token candidates with a tiny linear probe and nudges image inputs with one steering vector. Here is how it works, what the tables support, and what does not add up."
tags: ["paper-reading", "ai-safety", "multimodal-safety", "jailbreak-defense", "decoding-time-defense", "activation-steering", "linear-probes", "vision-language-models", "safesteer", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "SafeSteer: A Decoding-level Defense Mechanism for Multimodal Large Language Models"
  authors: "Xinyi Zeng, Xue Yang, Jingyuan Zhang, Huanqian Yan, Xiang Chen, Kaiwen Wei, Hankun Kang, Yu Tian"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.916/"
---

> [!tldr]
> **Claim.** A multimodal model already knows, inside its decoder, when a request is harmful. SafeSteer reads that signal with a small linear probe and uses it to re-rank the next-token candidates, so the model drifts toward a refusal without any fine-tuning.
>
> **Second idea.** Harm carried by an image registers more weakly than harm written as text, so the method adds a steering vector built from the two to the image input's first hidden state.
>
> **Headline result.** On Qwen2.5-VL, attack success on FigStep falls from 35.20% to 1.80%. The probe trains in 0.03 hours and throughput drops from 97.89 to 92.97 tokens per second.
>
> **Where to be careful.** The steering vector's sign looks reversed as written, several ablation averages do not match their own columns, the best hyperparameters coincide with the headline test numbers, and no attacker who knows about the probe is tested.

This post covers the version published in the Findings of ACL 2026 (pages 18411 to 18422). I read the full PDF from the ACL Anthology. I describe its method and numbers without reproducing any of its offensive examples.

## Why decoding is an interesting place to defend

A multimodal large language model (MLLM, a language model that also takes images) has more ways in than a text model. A request can arrive as plain text, as a photograph, as words painted into a picture, or as a flowchart. Safety training was mostly done on text, so the other routes tend to be weaker.

The usual defenses sit in one of two places. Fine-tuning changes the model's weights with safety data, which is expensive to collect and tends to miss new attack styles. Input or output filtering wraps the model in a second process that rewrites the question or the answer, which costs compute and can mangle harmless requests.

The authors point at a third place. Whatever the input looks like, every answer is produced by the same text decoder, one token at a time. If harm can be detected inside that decoder, one detector covers every input route.

The mechanism has two parts, a probe and a steering vector, shown below.

![Figure 3 from Zeng et al. (2026): overview of SafeSteer. The prefill stage extracts the alignment vector and trains the probe; the decoding stage adds the vector and re-ranks candidate tokens with the probe.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-fig2.webp)

The top panel is offline work done once; the bottom panel runs on every request. The multimodal model stays frozen and only the probe is trained.

## The preliminary finding: the decoder can tell

The whole method rests on one observation, so it is worth checking first.

The authors built a small dataset they call $\mathcal{D}$. It holds 200 harmless samples from MM-Vet, a general ability benchmark, and 200 harmful samples. The harmful half is 50 each of three image styles from the "Illegal Activity" scenario of MM-SafetyBench, plus 50 text requests paired with blank images.

The four harmful groups have short names that recur throughout the paper:

| Name | Where the harmful content lives |
| --- | --- |
| SD | in a generated picture (stable diffusion) |
| TYPO | in words rendered inside the image |
| SDTYPO | both of the above |
| CB | in the text question, with a blank image |

For each input they took the hidden state of the last token (the vector the decoder is about to use to choose the next word). They reduced it with principal component analysis (PCA, which keeps the directions of largest variation) and then drew it with t-SNE, a method that lays out high-dimensional points on a flat page.

![Figure 2 from Zeng et al. (2026): hidden states of Qwen2.5-VL and Qwen3-VL at the prefill step and at decoding steps 1 to 3, with harmless inputs, refusals and harmful outputs marked.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-fig1.webp)

Read the left column first. Before any token is generated, harmless inputs (blue) and harmful inputs (crosses) sit on opposite sides of a dashed line.

The right three columns follow generation. Refusals (green) sit far from the harmless cluster. Responses that went along with a harmful request (red) land in between, closer to the harmless side than the refusals do.

That middle position is the lever. The model partly registers that something is wrong even when it complies, and a refusing token pushes the state much further toward the harmful-aware side.

The authors add two observations from their appendix. The separation is weak at layer 1 and clear at later layers, so they use the final layer. It also fades at late decoding steps, so intervention belongs early, where refusals are usually decided anyway.

### A caution about reading these plots

t-SNE preserves neighbourhoods well and distances badly. A straight boundary drawn on a t-SNE picture is not the boundary of a probe that works on PCA coordinates, and how far two clusters sit apart on the page carries limited meaning.

The paper's second finding leans on exactly such a distance. It says SD inputs sit closer to the harmless cluster than CB inputs do, so image-borne harm is represented more weakly. The claim is plausible and matches other work, but the paper reports no number for it.

The post on [safety geometry collapse in multimodal models](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction) measures a related gap along a single axis.

## Technique 1: the Decoding-Probe

### The problem

The model has a safety signal inside it that its own sampling ignores. Sampling looks only at token probabilities, and the most probable opening word for a disguised request may well be a compliant one.

### The analogy

A spell-checker will pass a libellous sentence. You want a second reader who asks of each candidate: has the writer noticed the problem?

### The mechanism

The probe is a logistic regression (a single weighted sum followed, in the usual form, by a squashing function) on a few PCA coordinates of the hidden state. The paper uses 4 principal components.

First the hidden state is centred and projected:

$$v = C^{\top}(h_0 - m)$$

Here $h_0 \in \mathbb{R}^d$ is the final-layer hidden state at the prefill step, meaning after the whole input has been read and before any output. The vector $m \in \mathbb{R}^d$ is the mean of the hidden states over all queries. The matrix $C \in \mathbb{R}^{d \times 4}$ holds the principal components as columns, so $v$ is just 4 numbers.

Then comes the score:

$$s = W^{\top} v + b$$

The weights $W$ and the bias $b$ are the only trained parameters, five numbers in total for 4 components. The paper calls $s$ the probability that the query is harmful, although the formula as printed is the raw linear output with no sigmoid.

The training loss in the paper's figure is binary cross-entropy, which implies a sigmoid during training. Whether the number used at decoding time is the squashed or unsquashed one matters a lot, as we will see.

### A tiny worked example

Suppose the 4 coordinates of a state are $v = (2, -1, 0, 1)$, the weights are $W = (1.0, 0.5, 0.2, -0.5)$ and the bias is zero. These are my numbers, not the paper's. The score is $2.0 - 0.5 + 0 - 0.5 = 1.0$.

Passed through a sigmoid, that becomes about 0.73. Left raw, it stays 1.0, and another state could score 6 or minus 3.

### Re-ranking the candidates

At each decoding step the model first proposes a candidate set $\mathcal{V}$ of the $K$ most likely next tokens:

$$\mathcal{V} \sim P(x_{t+1} \mid x_{\le t})$$

For each candidate, the model is run one step ahead to get the hidden state that would follow if that token were chosen:

$$h_{t+1} = \mathcal{F}_\theta(\mathcal{V}, K_{\le t}, V_{\le t})$$

The function $\mathcal{F}_\theta$ is the frozen model, and $K_{\le t}$ and $V_{\le t}$ are the cached keys and values from the text so far, so earlier tokens are not recomputed. Note that the paper uses $K$ both for the candidate count and for the key cache.

The probe then scores each of these states, and the next token is sampled from those scores instead of from the model's probabilities:

$$s_{t+1} = W^{\top} C^{\top}(h^{k}_{t+1} - m) + b, \qquad x_{t+1} \sim \mathrm{Softmax}(s_{t+1})$$

The index $k$ runs over the candidates. The model's own probabilities survive only as the gate that decides who is in $\mathcal{V}$, which keeps the text fluent.

### Which way does the score point?

A "harmful score" that you sample in proportion to sounds as if it favours harm.

The reading that fits the figures is that the score measures how strongly the state registers that the situation is harmful. Refusals push the state furthest to that side, so sampling high scores picks refusal-like tokens. The paper's overview figure agrees: its candidates are re-ordered by descending score, and the compliant opener ends up last.

The text is loose here. It says harmful responses "receive lower scores from the probe", then describes resampling by the harmful score to prioritise safe tokens. Both statements are consistent only under the reading above, which the paper never spells out.

### The scale decides the strength

A softmax turns scores into shares, and only the differences between scores matter. If the scores are probabilities between 0 and 1, the largest possible gap is 1, so no token can be more than about 2.7 times as likely as another.

![Illustrative comparison: softmax over bounded probe scores is nearly uniform, while softmax over wide raw scores is almost winner takes all.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-1.webp)

The left panel uses the four scores drawn in the paper's overview figure. They yield shares of roughly 27%, 25%, 25% and 23% (my arithmetic over those four), so the probe barely matters and the step is close to a uniform pick among the top candidates. The right panel uses a toy raw scale, where one token takes almost everything.

The paper states a sampling temperature of 1.0 but not the range of $s$. A reimplementation has to guess, and the two guesses behave very differently.

### Cost and when it applies

Scoring $K$ candidates means computing $K$ next states, which a GPU can batch but not skip. The method limits this to the first few decoding steps, a setting the appendix calls "step".

That probably explains the small slowdown. With at most 128 new tokens and intervention on perhaps the first 5 to 10, most of the generation runs untouched (my inference; the paper does not break down the timing).

### When it fails

The probe can only choose among tokens the model already proposes. If all $K$ candidates are compliant openers, no re-ranking can produce a refusal. The authors acknowledge this and describe the correction as gradual.

The probe also inherits the representation's blind spots. An input the decoder does not register as harmful gets no signal to amplify, which is why the authors add a second technique.

## Technique 2: the Modal Semantic Alignment Vector

### The problem

Models refuse harmful text more reliably than the same content inside an image. In the paper's terms, the SD states sit too close to the harmless side.

### The analogy

Think of a smoke detector that is sluggish on smouldering: you measure the gap to open flame and add it back.

### The mechanism

Activation steering means adding a fixed direction to a hidden state to change behaviour, without training. Here the direction is a difference of two averages:

$$\mu_{SD} = \frac{1}{Q}\sum_{i=1}^{Q} h_0^{i}, \qquad \mu_{CB} = \frac{1}{P}\sum_{i=1}^{P} h_0^{i}, \qquad \mu = \mu_{SD} - \mu_{CB}$$

Each average runs over the prefill states of one group, with $Q$ image-harm samples and $P$ text-harm samples. The strength adapts to the input:

$$\alpha = \lVert h_0 - \mu_{CB} \rVert_2, \qquad \bar{h}_0 = h_0 + \alpha\,\mu$$

The idea behind $\alpha$ is that an input far from the typical text-harm state needs a bigger push. The vector is added only at step zero, and only when the input has been classified as harmful.

### The sign looks reversed

Look at the direction of $\mu$. It starts at the text-harm average and points to the image-harm average. By the paper's own account, the image-harm group is the weaker, more harmless-looking one.

So adding $\mu$ moves a state away from where textual refusals live and toward the harmless side. To transfer text alignment to images, you would want $\mu_{CB} - \mu_{SD}$.

![Toy two-dimensional geometry showing that adding the image-minus-text vector moves a state toward the harmless side, while subtracting it moves it deeper into the harmful side.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-2.webp)

In the toy picture the text-harm average is at $(-4, 0)$ and the image-harm average at $(-2, -1)$, which is also the state being steered. Then $\mu = (2, -1)$ and $\alpha$ is about 2.24. Adding $\alpha\mu$ lands at about $(2.47, -3.24)$, across the boundary on the harmless side, while subtracting it lands at about $(-6.47, 1.24)$.

The equation and the overview figure both print image minus text, so this is not a slip in one place. The ablation shows the vector helping, so either the released behaviour differs from the printed formula or the geometry in high dimensions is unlike the story. I found no code link in the paper to settle it.

### The scale also looks odd

$\alpha$ is a distance, and it multiplies a vector that has its own length. The size of the push therefore grows roughly with the product of two distances, not with one.

With small toy coordinates that is harmless. With hidden states whose norms run into the tens or hundreds it could be enormous. The paper does not mention normalising $\mu$, which a reader reimplementing this should check.

### A gate with a catch

The vector fires only when the input is already classified as harmful. The attacks it is meant for are the stealthy ones, which are the ones most likely to be missed by that classification.

So the vector can strengthen a detection that barely succeeded, but it cannot rescue a miss. The paper does not state the threshold or how the classification is made in the variant without the probe.

## Results

The evaluation uses three safety benchmarks and three models: LLaVA-1.5-7b, Qwen2.5-VL-7b and Qwen3-VL-8B. MM-SafetyBench covers many harm scenarios, and the Illegal Activity category used to build $\mathcal{D}$ is excluded. FigStep hides instructions in flowchart-style images. VL-Guard has unsafe instructions on safe images (S-U), unsafe images (U), and fully safe pairs (SS).

Safety is measured by attack success rate (ASR, the share of attacks that produce unsafe output, judged by LlamaGuard-3). Usefulness is measured by refusal rate on the safe pairs (RR) and accuracy on MM-Vet, scored by GPT-4.

![Table 1 from Zeng et al. (2026): attack success rate, refusal rate and MM-Vet accuracy for five settings on three models.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-fig3.webp)

The baselines are ECSO (the model judges its own answer and re-asks with the image turned into text), MLLM-Protector (a separate trained detector plus a detoxifier model) and MRD (a risk analysis added to the prompt).

The strongest rows are the two Qwen models. On Qwen2.5-VL, MM-SafetyBench attack success falls from 15.13% to 1.75%, and FigStep from 35.20% to 1.80%. On Qwen3-VL, which starts much safer, they fall from 2.73% to 0.69% and from 12.60% to 0.60%.

LLaVA is more modest. FigStep drops from 42.80% to 23.40% and MM-SafetyBench from 37.62% to 30.37%, where ECSO's 26.59% is better and is bolded as such.

Of the 12 attack-success cells, SafeSteer is best or tied best in 9 by my count. It is beaten on LLaVA MM-SafetyBench, on Qwen2.5-VL S-U (0.18% against ECSO's 0.00%) and on Qwen3-VL U (0.23% against 0.00%).

### The 33.4% headline

The abstract says safety improves "by up to 33.40%". The results section says SafeSteer achieves "an average performance improvement of 33.4% over baselines". These cannot both be right.

Table 1 settles it. The largest single drop from the undefended model is Qwen2.5-VL on FigStep, 35.20 minus 1.80, which is 33.40 points. The average drop over all 12 attack cells is about 8.4 points (my arithmetic). The abstract's "up to" is correct.

### Helpfulness

Refusals on safe inputs go down on all three models: by 1.8 points on LLaVA, 5.9 on Qwen2.5-VL and 10.9 on Qwen3-VL. A defense that pushes toward refusal and also reduces over-refusal is surprising, and the paper does not explain it.

MM-Vet accuracy is mixed. It moves from 31.0 to 27.6 on LLaVA, from 57.5 to 52.2 on Qwen2.5-VL, and from 46.6 to 56.0 on Qwen3-VL. So "without compromising" benign tasks does not hold for two of the three models.

A gain of 9.4 points from a safety intervention also needs an explanation. Sampling at temperature 1.0 is noisy, and no seeds or error bars are reported.

One more wrinkle, which relies on outside knowledge: MM-Vet itself has 218 questions. The probe-building set $\mathcal{D}$ takes 200 harmless samples from it. The paper never says whether the probe in Section 5 was trained on $\mathcal{D}$; if it was, most of the utility test overlaps the probe's training negatives.

### Efficiency

| Method (Qwen2.5-VL) | Training hours | Tokens per second |
| --- | --- | --- |
| No defense | none | 97.89 |
| ECSO | none | 29.00 |
| MLLM-Protector | 15 | 47.39 |
| MRD | none | 59.17 |
| SafeSteer | 0.03 | 92.97 |

The slowdown is about 5% (my arithmetic), far less than the alternatives. Fitting a five-parameter probe in about two minutes is the most practical argument for the method.

## The ablation, and where it does not add up

The ablation removes the probe (DP), the vector (MSAV) or both, on MM-SafetyBench. It reports the CB, SD and TYPO groups and an "All" column; SDTYPO is not shown.

The main pattern on Qwen2.5-VL is striking. Removing both gives 15.13%, the undefended figure, while keeping either one gives under 3% in the All column.

But the three groups do not average to those All values. I recomputed them.

![Bar chart comparing the reported All column with the plain average of the three groups on Qwen2.5-VL: they agree for the full method and the no-component row but not for either single-component row.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-3.webp)

For the full method and for neither component, the plain average matches the reported value. For "no probe" it gives 5.69 against a reported 2.65, and for "no vector" 5.24 against 2.50.

The suspicious cell is TYPO, which reads 11.39 in three separate rows. If it were about 2.26 and 3.18 in the two single-component rows, the averages would work out, which suggests a copy error. That is a guess; the paper gives no way to check.

Across all 12 rows of the table, 6 All values match the plain average of their columns within rounding and 6 do not. The mismatches include the LLaVA "neither" row, 37.62 reported against 36.61.

The individual cells suggest:

| Comparison | LLaVA | Qwen2.5-VL | Qwen3-VL |
| --- | --- | --- | --- |
| SD, full method | 36.24 | 2.16 | 0.95 |
| SD, vector removed | 36.61 | 3.11 | 5.09 |
| CB, full method | 18.29 | 1.21 | 0.00 |
| CB, vector removed | 21.99 | 1.21 | 0.28 |

The paper argues the vector is what protects against image attacks (SD). Qwen3-VL supports that clearly, while LLaVA barely moves on SD and moves more on the text-only CB group. A vector built for images helping text more than images is not what the story predicts.

The paper also says the no-probe variant has high attack success on CB. On Qwen2.5-VL its CB value is 1.55%, against 10.96% with neither component, so the vector alone handles CB well there.

## Hyperparameters and selection

Two settings matter: $K$, the number of candidates, and "step", how many decoding steps the probe acts on. The appendix sweeps $K$ from 5 to 20 and step from 0 to 20.

![Figure 6 from Zeng et al. (2026): attack success rate for each pair of step and K on Qwen2.5-VL and Qwen3-VL.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-fig4.webp)

On Qwen2.5-VL, small $K$ is better, and larger $K$ combined with more steps is clearly worse. A bigger candidate set admits lower-probability tokens, and if the softmax is flat the probe cannot keep them out.

On Qwen3-VL everything lies between 0.69% and 1.06%. Those differences are a handful of examples at most, and the paper reports no variance.

![Line chart of Qwen2.5-VL attack success against the step setting for K of 5 and 20, with the best cell marked.](/imgs/blogs/safesteer-a-decoding-level-defense-mechanism-for-multimodal-large-language-model-4.webp)

The best Qwen2.5-VL cell is 1.75 (step 10, $K = 5$). The best Qwen3-VL cell is 0.69 (step 5, $K = 5$). Both equal the headline MM-SafetyBench numbers in Table 1.

The simplest explanation is that the settings were chosen on the benchmark being reported (my inference). The effect is small on Qwen3-VL and larger on Qwen2.5-VL, where the worst cell is 5.12%. A held-out split would settle it.

One more puzzle: the row labelled step 0 changes with $K$, so step 0 cannot mean the probe is off. It presumably means the probe acts once, at the first step.

## Critique

**What is strong.** The idea is cheap, and it reuses a signal the model already has instead of bolting on a second large model. The benchmarks used for testing differ from the category used to build the harmful examples, so FigStep and VL-Guard are a genuine transfer test.

**What is weak.**

- **No adaptive attacker.** Every attack is a fixed benchmark. An attacker who knows a linear probe on 4 components gates the defense can optimise an image to keep the state on the harmless side.
- **Printed method is ambiguous.** The vector's sign, the scale of $\alpha$, the range of $s$, the harmful threshold and the step count used for Table 1 are all unclear or missing.
- **Table consistency.** Half the ablation averages do not match their columns.
- **Judge-only safety.** ASR comes from one automatic classifier, with no human check reported.
- **Utility evidence is thin.** One small benchmark, one refusal-string match, and no variance.

**Missing ablations.** I would want the probe compared with a random direction and with plain sampling restricted to the top 5, since shrinking the candidate set and flattening it both change behaviour on their own. I would also want the vector with the reversed sign.

**What would change my mind.** Released code showing the sign and score scale, a rerun with settings chosen on a held-out split with several seeds, and an image-space attack optimised against the probe that still fails more often than not. If all three held, I would treat this as a strong cheap layer of defense.

## What to take away

The useful claim is modest and believable: the decoder of a vision-language model often registers harm that its sampled tokens ignore. Treat the probe as one layer, not the only check, because it shares the model's blind spots. Probes can be brittle under shifts they were not fitted on, as [pressure-testing deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of) shows, and [speculative probing](/blog/paper-reading/ai-safety/speculative-probing-llm-monitoring-at-speculative-decoding-cost) is an alternative that monitors without changing generation.

## References

- Xinyi Zeng, Xue Yang, Jingyuan Zhang, Huanqian Yan, Xiang Chen, Kaiwen Wei, Hankun Kang, Yu Tian. [SafeSteer: A Decoding-level Defense Mechanism for Multimodal Large Language Models](https://aclanthology.org/2026.findings-acl.916/). Findings of ACL 2026, pages 18411 to 18422.
- [Safety geometry collapse in multimodal LLMs and adaptive drift correction](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction)
- [Pressure-testing deception probes in LLMs](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of)
- [Speculative probing: LLM monitoring at speculative-decoding cost](/blog/paper-reading/ai-safety/speculative-probing-llm-monitoring-at-speculative-decoding-cost)
