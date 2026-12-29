---
title: "Mechanism Shift: What Diffusion Post-training Does to an Autoregressive Model's Circuits"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How EAP-IG attribution subgraphs compare a 7B autoregressive model with its masked diffusion descendant, what a shift toward earlier layers does and does not show, and where the evidence is thin."
tags: ["paper-reading", "mechanistic-interpretability", "diffusion-language-models", "circuit-analysis", "eap-ig", "logit-lens", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models"
  authors: "Injin Kong, Hyoungjoon Lee, Yohan Jo"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1072/"
---

> [!tldr]
> - **Question:** when a pretrained autoregressive model is post-trained into a masked diffusion model, does the new model reuse the old circuits or build new ones?
> - **Method:** keep the top 1,000 attribution edges for each model on the same prompts, then compare which edges survive and how deep in the network they sit.
> - **Headline:** on indirect object identification the attribution stays in the middle-to-late layers. On Countdown and semantic infilling it moves to the first few layers, from about layer 13 to 17 down to about layer 4 to 5.
> - **Surprise:** on Countdown, the Qwen and Dream subgraphs share about 16 edges out of 1,000 (my conversion of their reported overlap).
> - **Where it is thin:** the "prefix tasks preserve pathways" half is much weaker in the LLaMA family, several internal numbers do not reconcile, and the output-space probe reads close to uniform for most models.

A language model trained to predict the next token learns machinery that only ever looks backwards. Turn that same network into a masked diffusion model and it suddenly sees both sides of every blank, and may revisit its guesses over many steps.

Nothing forces the old machinery to survive that change, or to die. Models like Dream and DiffuLLaMA start from an autoregressive checkpoint to save compute, so is the result the old model wearing a mask, or a different algorithm on the same weights?

Kong, Lee and Jo answer it with circuit analysis on two matched pairs of 7B models and four small tasks. I read the EMNLP 2026 proceedings version, and every number below comes from it unless I label it as my own computation.

## The setup in one picture

![Figure 1 from Kong, Lee and Jo (2026): autoregressive and masked diffusion models get matched top-attribution subgraphs, then logit-lens and neuron probes](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-fig1.webp)

*Figure 1 of the paper. Both models in a pair get the same prompts and the same edge budget, so differences in the retained subgraph are not just differences in size.*

The two pairs are:

| Pair | Autoregressive parent | Masked diffusion descendant |
| --- | --- | --- |
| Q/D | Qwen2.5-7B | Dream-Base-7B |
| L/DL | LLaMA-2-7B | DiffuLLaMA-7B |

Within a pair, architecture and initialisation are held fixed. Across pairs they are not, because the backbones, pretraining data, post-training data and diffusion recipes all differ. The authors say this plainly and base their main claim on the pattern that appears inside both pairs.

One thing to keep in mind before any result: the comparison measures **holistic adaptation**. The diffusion objective, the denoising interface, the new data and the optimisation run all change together. Nothing here isolates "diffusion" as the cause.

### What a masked diffusion model does at inference

**The idea.** An autoregressive model writes in pen, left to right, and an early mistake propagates. A masked diffusion model fills in a crossword: during post-training random tokens are replaced with `[MASK]` and recovered with attention in both directions, and at inference the masks are removed over several steps.

**The math.** The training objective is a masked cross-entropy. The paper does not print it, so this is the standard form, not theirs:

$$
\mathcal{L} = - \, \mathbb{E}_{x, M} \sum_{t \in M} \log p_\theta\left(x_t \mid x_{\setminus M}\right)
$$

Here $x$ is a token sequence, $M$ is a random set of masked positions, $x_{\setminus M}$ is the sequence with those positions hidden, and $\theta$ are the weights, initialised from the autoregressive parent.

The same weights now receive gradient from a different conditional, so an old "copy the last name" head may stay useful or may be bypassed by information from the right.

## The four tasks and the regime split

The authors pick two tasks where the answer can be read off the prefix, and two where it cannot.

| Task | What the model must produce | Regime | Diffusion steps (Q/D, L/DL) |
| --- | --- | --- | --- |
| IOI (indirect object identification) | the other name in "John and Mary went to the store. John gave a toy to ..." | prefix-dominant | 1, 1 |
| Greater-Than | a year later than a given year | prefix-dominant | 2, 2 |
| Countdown | an arithmetic expression that hits a target from given integers | global | 12, 13 |
| Semantic infilling | a missing middle span that fits both sides | global | 3, 4 |

The split is not only by intuition. They define a conditional-entropy gap using the diffusion model itself:

$$
\Delta H = H_{\text{MDM}}\left(x_t \mid x_{\lt t}\right) - H_{\text{MDM}}\left(x_t \mid x_{\setminus t}\right)
$$

$x_{\lt t}$ is everything to the left of the target, and $x_{\setminus t}$ is the whole sequence with only the target hidden. A positive gap means the right-hand context removes real uncertainty, so the task is global. A gap of zero or below means the prefix was enough.

A tiny worked example with invented numbers: if the left context leaves eight equally likely fillers, the entropy is 3 bits. If seeing the right context narrows that to two, it is 1 bit, so the gap is 2 bits and the task counts as global.

The paper reports that Dream and a second diffusion model, LLaDA, agree on the sign for all four tasks. It does not print the gap values anywhere I could find, including Appendix A, so you cannot tell whether Greater-Than sits far from zero or right on it.

![Token strips for one infilling sentence: the autoregressive model reads only the left context, the masked diffusion model reads both sides of two masked tokens](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-3.webp)

*The difference the tasks are designed to expose, drawn on the paper's infilling example. The words after the blank only reach the target in the diffusion model.*

### Only successful examples are analysed

For each pair and task, the authors keep examples that **both** models solve, then sample 500 of them. This is a fair way to compare how two models succeed, and it says nothing about how either fails.

Full-set accuracy is high on IOI and Greater-Than (0.83 to 0.97), so both models solve 79% to 88% of examples. Infilling is near 51% joint success and Countdown only about 20%.

Look at Countdown. The analysed set is the roughly 20% of puzzles that both models crack, which are likely the easy ones. Note also that diffusion post-training roughly doubles Qwen's Countdown accuracy, from 0.236 to 0.477, so there is a real behaviour change to explain.

## Technique 1: matched attribution subgraphs with EAP-IG

**The problem.** A 7B network has a huge number of connections between attention heads and MLP layers. Ablating them one at a time to find the important ones is far too slow.

**The analogy.** Instead of unplugging every wire in a building to see which lights go out, you measure how much the current on each wire would need to change, and how sensitive the lights are to that wire. Both come from a couple of passes.

**The mechanism.** You build a clean prompt and a corrupted prompt that should produce a different answer. Edge attribution patching (EAP) estimates, for every edge at once, how much the output metric would move if that edge carried its corrupted value. The integrated gradients variant averages the gradient along a path between the two inputs, which is more reliable when the model is saturated.

**The math.** The paper cites Hanna et al. rather than writing the score out. In its usual form:

$$
a_{u \to v} = \left(z'_u - z_u\right)^{\top} \frac{1}{m} \sum_{k=1}^{m} \nabla_v \, L\left(z' + \tfrac{k}{m}\left(z - z'\right)\right)
$$

$z_u$ and $z'_u$ are the outputs of source node $u$ on the clean and corrupted prompts. $\nabla_v L$ is the gradient of the task metric at the input of the destination node $v$, evaluated at interpolated embeddings, and $m$ is the number of interpolation steps, which the paper does not report.

**Keeping it fair.** Both models keep exactly the top 1,000 edges by absolute score. For the diffusion model, the corruption changes only unmasked context. The mask positions, denoising schedule and step aggregation are identical between the clean and corrupted runs, and `[MASK]` itself is never used as the corruption. Countdown corruption, for example, shifts the target by one and shuffles the source numbers.

**When it fails.** An attribution score is a first-order estimate, not an intervention. The authors are careful to call these "attribution subgraphs" rather than circuits, and they make no claim that 1,000 edges reproduce the behaviour. There is no faithfulness curve showing how much of the metric the subgraph recovers.

### Two numbers per pair: overlap and depth

Overlap between the two edge sets is the Jaccard index:

$$
J = \frac{\lvert E_{\text{AR}} \cap E_{\text{MDM}} \rvert}{\lvert E_{\text{AR}} \cup E_{\text{MDM}} \rvert}, \qquad k = \frac{2 n J}{1 + J}
$$

$E_{\text{AR}}$ and $E_{\text{MDM}}$ are the retained edge sets. The second expression is my rearrangement: when both sets have $n$ edges, $k$ is the number they share.

Jaccard values feel smaller than they are. A value of ${0.193}$ sounds like almost nothing, but with 1,000 edges a side it means about 324 shared edges.

![Bar chart of shared edges out of 1,000 for all eight task and pair combinations, from 450 for Greater-Than in Qwen/Dream down to 16 for Countdown](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-2.webp)

*Shared edge counts, computed by me from the Jaccard values in the paper's Table 3. The spread inside the prefix group is as large as the gap between groups.*

Depth is summarised by the centre of gravity (CoG), the attribution-weighted average layer:

$$
s(v) = \sum_{(u,v) \in E} a_{u \to v} + \sum_{(v,u) \in E} a_{v \to u}, \qquad \text{CoG} = \frac{\sum_l l \cdot A_l}{\sum_l A_l}
$$

$s(v)$ is the score of component $v$, summed over its retained incoming and outgoing edges. $A_l$ is the total score of all components in layer $l$. Written this way the sum is signed, while edge selection uses absolute values, and the paper does not say which one feeds $s(v)$.

A worked example: put 5 units of attribution at layer 2, 3 units at layer 16 and 2 units at layer 26. The CoG is $(10 + 48 + 52) / 10 = 11$. No component lives at layer 11, which is the trap: a CoG of 16 can mean "everything in the middle" or "half at the bottom and half at the top".

## The main result

![Table 3 from the paper: edge overlap, top-100 component overlap and centre of gravity for both model pairs across the four tasks, with bootstrap intervals](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-fig3.webp)

*Table 3 of the paper. Brackets are 95% bootstrap confidence intervals over resampled prompts.*

![Dumbbell chart of centre of gravity per task and pair, showing Countdown and semantic infilling moving from around layer 13 to 17 down to around layer 4 to 5](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-1.webp)

*The same depth numbers drawn as movements. IOI drifts slightly later, Greater-Than moves earlier by 4 to 6 layers, and the two global tasks move earlier by about 10 to 12.*

The depth pattern is the cleanest finding in the paper, and it holds in both families. The bootstrap intervals on the change are far from zero: for Countdown, ${-11.7}$ layers [${-12.2}$, ${-11.1}$] in Q/D and ${-11.8}$ [${-12.4}$, ${-11.2}$] in L/DL. For semantic infilling it is ${-9.9}$ and ${-9.2}$. IOI moves the other way, ${+2.9}$ and ${+1.6}$.

The overlap pattern is messier. Top-100 component overlap ranges from about 15 shared components (L/DL Countdown) to about 68 (Q/D Greater-Than), by my conversion.

The paper's summary says prefix-dominant tasks "largely preserve" inherited pathways. In the LLaMA family, IOI shares 162 edges and Greater-Than 102. Those are higher than Countdown (62) and infilling (35), but none of them is what I would call preservation.

In the Qwen family, semantic infilling (global) shares more edges than IOI (prefix): 367 against 324. So overlap does not separate the two regimes cleanly. Depth does, and the claim I would carry away is about **where** the computation sits, not **which** edges are reused.

![Figure 2 from the paper: four attribution subgraphs for Qwen and Dream on IOI and Countdown, drawn as layered node-link plots](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-fig2.webp)

*Figure 2 of the paper: from left, Qwen and Dream on IOI, then Qwen and Dream on Countdown. Read it for density patterns only, since single edges are not legible at this size.*

### A small check on the layer scale

The appendix also reports a relative CoG (17.528 as 0.548, 4.856 as 0.152), which divides by 32 (my arithmetic). The listed Qwen components stop at layer 27 and Qwen2.5-7B has 28 layers, so the Qwen and Dream ratios look scaled by the wrong depth. The absolute layer indices are unaffected.

### Where the extra early components come from

![Figure 3 from the paper: difference in attention component usage per layer, diffusion minus autoregressive, for IOI and Countdown in both pairs](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-fig4.webp)

*Figure 3 of the paper. Top row IOI, bottom row Countdown; left column LLaMA pair, right column Qwen pair. Green means more used by the diffusion model.*

This figure shows more than the scalar. On IOI (top row) both curves hug zero at every layer. On Countdown in the LLaMA pair, DiffuLLaMA gains a large block in layers 0 to about 6 and loses a block around layers 8 to 17. In the Qwen pair the gain is concentrated at the very bottom, with a much flatter remainder.

Across denoising steps, the participating components overlap by more than 70%, so the authors read diffusion steps as rerouting within a fixed component set.

## Technique 2: robustness checks on the depth claim

A single edge budget and a single step count would make this easy to dismiss, so the paper sweeps both.

**Edge budget.** For every budget from 50 to 1,000 edges, Countdown and infilling stay clearly earlier in the diffusion model, Greater-Than stays mildly earlier and IOI never moves earlier. Exact overlap swings a lot when it is near zero: the coefficient of variation is 0.554 for Countdown in Q/D and 0.048 for IOI. The robust object is the depth profile, not the edge list.

**Corruption choice.** A harder IOI corruption that swaps roles using the other in-context name leaves the depth conclusion alone (16.21 against 19.10). It does change overlap: ${0.390}$ at the top 1,000, against ${0.193}$ with the standard corruption. So edge identity depends strongly on which counterfactual you pick, roughly a doubling in this one case.

**Denoising steps.** Countdown uses 12 or 13 steps and IOI uses one, so "global task" and "many steps" are tangled. The authors vary the step count on Greater-Than and infilling.

| Task (Qwen/Dream) | Steps | Edge overlap | AR CoG | Diffusion CoG | Gap |
| --- | --- | --- | --- | --- | --- |
| Greater-Than | 2 | 0.290 | 18.65 | 14.36 | 4.29 |
| Greater-Than | 4 | 0.168 | 18.65 | 14.86 | 3.79 |
| Greater-Than | 8 | 0.165 | 18.65 | 14.81 | 3.84 |
| Semantic infilling | 2 | 0.166 | 13.68 | 10.57 | 3.12 |
| Semantic infilling | 4 | 0.197 | 13.68 | 10.65 | 3.03 |

The paper concludes that step count alone does not explain the depth shift, since the gap does not grow with more steps. But compare the infilling rows with Table 3, which uses 3 steps for this pair and reports a diffusion CoG of **3.8**.

![Line charts of diffusion-model centre of gravity against denoising steps, where semantic infilling drops to 3.8 at three steps between values near 10.6 at two and four steps](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-4.webp)

*My plot joining Table 7 (2, 4, 8 steps) with the main-table setting. Greater-Than is flat, infilling has a sharp dip at exactly the step count the headline uses.*

That is a gap of about 9.9 layers at 3 steps and about 3 layers at 2 and 4 steps. I cannot find an explanation in the paper. It may be a different extraction setup in the sweep, or a real effect of matching the step count to the span length. Either way, the size of the infilling shift should not be quoted without it. Countdown, the other pillar of the global claim, was not swept at all.

## Technique 3: component-wise logit lens

**The problem.** Knowing that a layer 2 component is important says nothing about what it does.

**The analogy.** You take one worker's half-finished note and read it with the dictionary meant for the final report. Sometimes the words are already there, sometimes it is noise because the note is in shorthand.

**The mechanism.** Take the output vector of one component and multiply it by the model's own unembedding matrix, which gives a score for every vocabulary token.

**The math.**

$$
z^{(c,t,s)} = \left(W_U\right)^{\top} h^{(c,t,s)}
$$

$h^{(c,t,s)}$ is the output of component $c$ at token position $t$ and denoising step $s$, and $W_U$ is the unembedding matrix. The autoregressive version drops the step index.

From the top-10 logits they compute three concentration measures. LogitGap is the first logit minus the second. Entropy is taken over a softmax of the ten logits. A log-mean-exp gap ($\Delta$LME) compares name tokens against non-name tokens within the ten.

A worked example: if the top two logits are 9.0 and 6.0, LogitGap is 3.0 and the first token gets about 20 times the probability mass of the second, since $e^{3} \approx 20$. At a gap of 0.1 the ratio is about 1.1.

**When it fails.** Early-layer vectors are often not in the output basis at all, so a flat reading can mean "diffuse computation" or just "not readable yet". The authors call these probes diagnostic, and say they show alignment rather than prediction. That caveat matters more than usual here, because the diffusion models put their mass exactly where the lens is weakest.

### What the probe shows

On IOI, median $\Delta$LME is 0.90 for Qwen and 0.89 for LLaMA, against 0.31 for Dream and 0.05 for DiffuLLaMA. Names appear often in the diffusion models' top tokens (13.2% of Dream's against 7.9% of Qwen's), but they do not dominate when they appear.

On Countdown, Qwen's strongest MLP (`m25`, mean logit 51.29) points at the digit 3, while Dream's components spread over several digits. The authors read this as single-component dominance dissolving into an ensemble.

On the extended Greater-Than and infilling tables, the picture depends heavily on which parent you look at.

![Dot plot of top-10 logit entropy for four models on Greater-Than and semantic infilling, all close to the uniform ceiling of 2.303, with Qwen furthest below it](/imgs/blogs/mechanism-shift-during-post-training-from-autoregressive-to-masked-diffusion-lan-5.webp)

*Mean entropy from the paper's Table 13 against the ceiling for ten outcomes. The ceiling line is my addition.*

The most entropy ten outcomes can have is $\ln 10 \approx 2.303$. LLaMA sits at 2.263 and 2.267, barely distinguishable from DiffuLLaMA at 2.272 and 2.263, and on infilling DiffuLLaMA is slightly the sharper of the two. LogitGap tells the same story: LLaMA's 0.106 and 0.100 are tiny next to Qwen's 3.107 and 3.050.

So "autoregressive models are concentrated, diffusion models are diffuse" is mostly a statement about **Qwen against Dream**. The appendix token table points the same way. Many LLaMA-2 components have a top-token probability near ${3 \times 10^{-5}}$, which is about one over its 32,000-token vocabulary (my comparison), meaning the lens reads nothing from them either.

## Technique 4: neuron explanations and ablation

**Neuron explanations.** Following Bills et al., they treat each residual-stream coordinate in layers 0 to 4 as a "neuron", collect the inputs that activate it most and have a model write a label. They compare label categories, not single neurons, because coordinates are arbitrary directions that a rotation would mix.

The reported contrast is large. LLaMA on IOI has 2,821 early neurons labelled "descriptive adjectives", and on Countdown 1,012 labelled "numerical values". DiffuLLaMA has about 50 to 200 per top category on both tasks.

Two things make me cautious. DiffuLLaMA's most common label on Countdown is "synonyms for happiness or joy" (207), which reads like explainer noise rather than representation. The text also says autoregressive models concentrate on 266 interpretable units while diffusion models use 426, and I cannot reconcile 266 with single categories holding thousands of neurons.

**Ablation.** Two interventions are reported, and they are the only causal evidence.

- On IOI, zeroing the edges shared by both subgraphs drops accuracy to 28.1%. Zeroing an equal number of random non-shared edges keeps it at 92.4 ± 1.2% over five seeds.
- On Countdown, zeroing selected heads and MLP dimensions in layers 2 to 8 of the diffusion model drops accuracy from 91.2% to 35.2%. Random dimensions or layers 16 to 24 keep it at 89.4%.

The first test shows the shared edges matter. It does not show they are more important than the non-shared **top** edges, because the control draws at random.

The second mixes two differences: targeted against random, and early against late. Zeroing early-layer activations tends to damage a transformer whatever the task, since everything downstream reads them. A better control zeroes randomly chosen components from the **same** layers 2 to 8.

The Countdown baseline is also puzzling. By construction, examples in the analysis pool are solved correctly by both models, so unablated accuracy there should be 100%, yet the reported figure is 91.2%, while full-set accuracy for Dream is 47.7%. The evaluation set used for ablation is evidently something else, and the paper does not say what.

## What might not transfer

The result depends on a diffusion model initialised from an autoregressive parent, short templated tasks, a fixed 1,000-edge budget and examples both models solve. It says nothing about diffusion models trained from scratch. Bidirectional attention may also let early layers gather right-hand context before anything task-specific, which would lower CoG for any task with a long suffix.

## Critique

**Strong:** matched pairs with shared edge budgets and corruptions, bootstrap intervals, budget, corruption and step sweeps, and careful wording ("attribution subgraph", "diagnostic probe").

**Weak:**

- Two pairs and four tasks, with regime confounded with output length and step count.
- Overlap does not split the regimes cleanly, and the infilling step sweep does not match the headline.
- No faithfulness measurement, and the component "dominance" contrast is mostly carried by Qwen.

**The missing ablation.** Post-train the same Qwen or LLaMA parent on the same data with an ordinary autoregressive objective, and run the identical pipeline. Fine-tuning alone can move attribution around. Work on [circuit consistency across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale) and on [what narrow finetuning leaves in activations](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences) suggests the baseline amount of movement is an empirical question, and it is not measured here.

**What would change my mind.** If an autoregressively fine-tuned control showed a similar 10-layer CoG drop on Countdown, I would stop attributing the shift to diffusion post-training. In the other direction, if a step sweep on Countdown and infilling kept the diffusion CoG below layer 6 at every step count, with a same-layer random ablation as control, I would believe the early-layer relocation is a real property of global tasks.

## When to use this

Use matched attribution subgraphs to ask whether a training change moved computation between two models with the same architecture; the authors report under 10 GPU-hours per model. Trust the depth profile more than the edge list, and re-validate probes or steering vectors carried over from the autoregressive parent.

## References

- Injin Kong, Hyoungjoon Lee, Yohan Jo. [Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models](https://aclanthology.org/2026.emnlp-main.1072/). EMNLP 2026. The paper links no code repository that I found.
- Hanna, Pezzelle and Belinkov. Have faith in faithfulness: going beyond circuit overlap when finding model mechanisms (the EAP-IG method), COLM 2024.
- On this site: [finding transformer circuits with edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning), [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale), [hypothesis testing the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms).
