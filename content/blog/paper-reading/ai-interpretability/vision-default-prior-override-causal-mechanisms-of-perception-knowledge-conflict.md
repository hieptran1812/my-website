---
title: "Vision-Default, Prior-Override: why a vision-language model calls a blue strawberry blue even when you ask what is usual"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How activation patching and head ablation localize the perception versus knowledge conflict in five vision-language models to a few percent of attention heads, and which parts of that story the evidence does and does not support."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "vision-language-models", "activation-patching", "attention-heads", "knowledge-conflict", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Vision-Default, Prior-Override: Causal Mechanisms of Perception-Knowledge Conflict in Vision-Language Models"
  authors: "Niclas Lietzow, Danielle Bitterman, Carsten Eickhoff, William Rudman, Michal Golovanevsky"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.2034/"
---

> **TL;DR**
>
> - Show a model a strawberry recolored blue. Ask "What color is this strawberry?" and it says blue. Ask "What color is a strawberry usually?" and it often still says blue.
> - The authors patch and delete internal components to find what lets the model answer "red". The answer is a small set of attention heads, 2.5 to 4.8 percent of all heads, mostly late in the network.
> - Deleting the "promoting" group flips 68 to 96 percent of knowledge-based answers to the color in the image. It changes only 0.8 to 7.5 percent of image-based answers.
> - The reading "vision is the default, knowledge is an override" fits the data. The heads are shown to be necessary for the knowledge answer, but the paper's own patching numbers do not show they are enough to produce it.

I read the version published in the ACL Anthology (Findings of EMNLP 2026, pages 43282 to 43298), including the appendices. All numbers below come from that PDF unless marked **author-computed**, meaning I derived them from its tables.

## The problem: two sources of truth, one answer slot

A vision-language model (VLM) takes an image and a question and writes an answer. It can get that answer from the pixels, or from what it memorized in training, such as the fact that strawberries are red. To see which one it used, make the two disagree: recolor a strawberry blue and ask two questions.

| Mode | Question | Correct answer on the blue image |
| --- | --- | --- |
| Visual grounding | "What color is this strawberry?" | blue |
| Prior grounding | "What color is a strawberry usually?" | red |

The second question is about world knowledge, and the image is a distractor. A careful reader would say red. Many VLMs say blue.

The data is Visual-Counterfact, introduced by some of the same authors: 469 everyday objects paired with a recolored version. Two were dropped because their original and recolored colors overlap, leaving 467.

### How badly does the picture win?

The authors test five models from three families: Qwen-VL-2.5 at 3B and 7B, LLaVA-NeXT 7B with a Mistral backbone, and PaliGemma at 3B and 10B with a Gemma 2 backbone. The accuracy table tells the story in one column.

| Model | Visual, recolored image | Prior, real image | Prior, recolored image |
| --- | --- | --- | --- |
| Qwen-VL 3B | 91.9 | 95.1 | 17.7 |
| Qwen-VL 7B | 86.1 | 95.7 | 55.7 |
| LLaVA-NeXT 7B | 86.4 | 94.7 | 21.7 |
| PaliGemma 3B | 88.1 | 91.7 | 32.4 |
| PaliGemma 10B | 87.0 | 93.0 | 44.6 |

With a real photo, every model knows the usual color more than 91 percent of the time. With a recolored photo, the same question drops to between 17.7 and 55.7 percent. The knowledge did not vanish; the image crowded it out.

Larger models resist better within a family, but none is immune, and size alone does not explain the gap between Qwen-VL and LLaVA-NeXT at 7B.

![Schematic from the paper: the visual pathway carries blue through the layers by default while red depends on routing and writing attention heads that inject it](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-fig1.webp)

*Figure 1 of the paper (Lietzow et al., EMNLP 2026 Findings): the hypothesis in one picture. Blue flows through by default. Red needs a few heads to push it in.*

## The toolkit: patching asks "enough?", ablation asks "needed?"

A transformer is a stack of layers. Each layer has attention heads (small units that copy information between token positions) and an MLP (a feed-forward block that transforms each position on its own). Their outputs are added into a running vector per token called the **residual stream**.

At the last token position, the model reads the residual stream to pick its answer. The authors intervene only there. That choice keeps the experiment small, and it also limits what they can claim, which I return to later.

Two tools do all the causal work.

- **Activation patching.** Run the model twice. Copy one component's output from run A into run B and see whether B's answer moves toward A's.
- **Zero ablation.** Run the model once, but replace one component's output with zeros, and see whether the answer changes.

### The two runs

The image is held fixed (recolored) and only the question changes. The visual run asks about "this" strawberry and answers blue. The prior run asks about strawberries "usually" and answers red.

Then there are two swap directions. **V2P** copies activations from the visual run into the prior run. **P2V** copies from the prior run into the visual run.

Only "correctly conflicting" examples are analyzed: the untouched model must answer the recolored color under the visual question and the usual color under the prior question. That leaves 73, 212, 80, 121 and 177 examples for the five models in the order of the table above. Every later percentage is a share of one of these small pools; for Qwen-VL 3B it is about 16 percent of the dataset (author-computed).

### The measure: restoration score

"The answer moved" needs a number. The authors use the gap between two logits (the model's raw scores for two candidate words). Define the logit difference as

$$
\Delta = \text{logit}(t_{\text{orig}}) - \text{logit}(t_{\text{cf}})
$$

where $t_{\text{orig}}$ is the usual color token (red) and $t_{\text{cf}}$ is the recolored color token (blue). Positive $\Delta$ means the model leans toward red.

The patched run uses one more piece of notation. With $x$ the input of the run being modified, $x'$ the input of the donor run, $c$ a component and $a_c(x)$ its activation, the patched logit for token $t$ is

$$
\tilde{\ell}^{\,c}_t(x \mid x') = \text{logit}_t(x)\,\big|_{a_c \leftarrow a_c(x')}
$$

In words: the logit you get on $x$ after overwriting component $c$ with what it produced on $x'$. The **restoration score** for direction $d$ then asks what fraction of the gap the patch closed:

$$
R_d(c) = \frac{\Delta_d^{\text{patched}}(c) - \Delta_d^{\text{target}}}{\Delta_d^{\text{source}} - \Delta_d^{\text{target}}}
$$

The target run is the one being modified and the source run is the donor. A score of 1 means the patch fully reproduces the donor's preference. A score of 0 means it did nothing, and a negative score means it pushed the other way.

Here is a tiny worked example with invented numbers. The prior run has $\Delta = {+2}$ and the visual run has $\Delta = {-4}$. After pasting one head's visual-run output into the prior run, $\Delta$ drops to ${+0.5}$. The patch moved 1.5 of a total gap of 6, so the restoration is 0.25.

![A number line with the prior run at plus two, the visual run at minus four and the patched run at plus one half, showing that the patch covers a quarter of the gap](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-1.webp)

*Invented numbers for intuition: a restoration score is the share of the distance between the two clean runs that one patch covers.*

The paper pairs this with a blunter measure, the **flip rate**, which counts how often the top-ranked word actually changes:

$$
F_d(c) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\big[\hat{t}^{\,c}_i \neq t^{*}_i\big]
$$

Here $N$ is the number of examples, $\hat{t}^{\,c}_i$ is the top word after patching on example $i$, and $t^{*}_i$ is the top word of the clean target run. The indicator $\mathbb{1}[\cdot]$ is 1 when its condition holds and 0 otherwise.

## Where in depth the decision forms

The first experiment patches the whole residual stream, one layer at a time. If the answer is already decided by layer 20, then transplanting layer 20 from the other run should carry the decision with it.

The authors define a **critical window** as the smallest run of consecutive layers that accounts for at least 80 percent of the total rise in restoration. Across the five models these windows span 7 to 16 layers and start between 52 and 76 percent of network depth. So the arbitration happens in the back half.

![Three line charts of restoration score against layer for Qwen-VL 3B, LLaVA-NeXT 7B and PaliGemma 3B, where the solid visual-to-prior curve rises before the dashed prior-to-visual curve](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-fig2.webp)

*Figure 2 of the paper: the solid V2P curve climbs earlier than the dashed P2V curve. Shading marks the gap between them.*

The important detail is the order. The layer at which the flip rate first reaches 50 percent is earlier for V2P than for P2V in every model.

| Model | V2P reaches 50% | P2V reaches 50% | Gap in layers |
| --- | --- | --- | --- |
| Qwen-VL 3B | 24 | 28 | 4 |
| Qwen-VL 7B | 18 | 21 | 3 |
| LLaVA-NeXT 7B | 12 | 31 | 19 |
| PaliGemma 3B | 13 | 25 | 12 |
| PaliGemma 10B | 31 | 40 | 9 |

By layer 12 in LLaVA-NeXT, the visual run's residual already carries enough to overturn the prior answer, while the reverse transplant waits until layer 31. The authors take this as a first sign that the visual answer is established early and the knowledge answer assembled later.

I find the ordering suggestive rather than decisive. A transplant that succeeds early could reflect how strong the visual signal is, not only when a decision was made. The curve shapes also differ by family, from a sharp late jump in Qwen-VL to a slow climb in PaliGemma.

## A few percent of heads carry the signal

Next, the same patching is repeated one attention head at a time. Each head gets a point $(R_{\text{P2V}}, R_{\text{V2P}})$, the average restoration in each direction. Most points sit at the origin, meaning the head matters to neither swap.

To separate the outliers, the authors run principal component analysis (PCA) on these two-number points, which finds the direction of greatest spread. They project each head onto that first component and keep those more than two standard deviations from the mean:

$$
s_h = v_1^{\top} (r_h - \bar{r}), \qquad \text{keep head } h \text{ if } |s_h| > {2}\,\sigma_s
$$

Here $r_h$ is head $h$'s pair of scores, $\bar{r}$ is the average over heads, $v_1$ is the first principal direction and $\sigma_s$ is the standard deviation of the projections. The paper states the rule in words; the formula is my notation for it. Positive $s_h$ is labeled **promoting** (patching it moves the answer toward the donor in both directions) and negative is **suppressing** (it pushes against the donor).

![Three scatter plots of attention heads by prior-to-visual and visual-to-prior restoration, with a few red promoting and blue suppressing outliers away from the cluster at the origin](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-fig3.webp)

*Figure 3 of the paper: most heads pile up at the origin. The counts above each panel are classified heads over total heads.*

The result is sparse in all five models: 15 of 576 heads in Qwen-VL 3B, 29 of 784 in Qwen-VL 7B, 38 of 1024 in LLaVA-NeXT, 10 of 208 in PaliGemma 3B and 17 of 672 in PaliGemma 10B, counting both kinds.

The paper lists every head by layer and index, which lets us check the "late in the network" claim. Dividing each promoting head's layer by the model's depth, the Qwen-VL 3B heads fall between about 72 and 94 percent, and the PaliGemma 10B heads between about 64 and 95 percent (author-computed). LLaVA-NeXT is the loosest, reaching from about 41 to 97 percent.

![Dot chart of the depth of every promoting head in five models, with most dots to the right of the halfway line](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-3.webp)

*Depth of each promoting head, redrawn from the head lists in Table 6 of the paper (depth positions are author-computed). Two LLaVA-NeXT heads sit before the halfway mark.*

### Is the set just noise?

A threshold on small samples could pick heads by luck. The authors rerun the classification on four fifths of the examples, five times per model. The promoting set comes back exactly in 19 of 25 runs, with a Jaccard overlap (shared heads divided by all heads in either set) never below 0.88.

Heads that move in or out sit right at the cutoff, between 1.9 and 2.4 standard deviations. The core of the set is stable, the fringe is not.

## Pull the heads out: the asymmetry

This is the central experiment. Zero all promoting heads at once, at the last token, and see which answers break.

The prediction from "vision is the default" is lopsided. If the image answer flows without help, removing these heads should leave it alone. If the knowledge answer needs an active push, removing them should destroy it.

![Bar chart of flip rates when promoting heads are ablated, with tall red bars for prior grounding between 68 and 96 percent and tiny blue bars for visual grounding](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-fig4.webp)

*Figure 4 of the paper: ablating promoting heads wrecks knowledge-based answers (red) and barely touches image-based ones (blue).*

That is what happens. The full table is worth reading, prior flip rate first, visual flip rate second.

| Model | Heads, promoting | Heads, suppressing | MLPs, promoting | MLPs, suppressing |
| --- | --- | --- | --- | --- |
| Qwen-VL 3B | 84.9 / 1.4 | 19.2 / 0.0 | 74.0 / 1.4 | 11.0 / 0.0 |
| Qwen-VL 7B | 68.4 / 2.4 | 0.5 / 0.9 | 28.8 / 1.4 | none |
| LLaVA-NeXT 7B | 75.0 / 7.5 | 6.2 / 0.0 | none | 23.8 / 1.2 |
| PaliGemma 3B | 95.9 / 0.8 | 5.8 / 0.0 | none | 18.2 / 0.0 |
| PaliGemma 10B | 88.7 / 1.7 | 6.2 / 0.0 | none | 11.3 / 1.1 |

For PaliGemma 3B, that is 116 of 121 prior answers flipping and a single visual one (author-computed).

![Two grids of 121 squares for PaliGemma 3B, the prior-prompt grid almost fully filled with 116 flips and the visual-prompt grid with just one](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-2.webp)

*One square per analyzed example in PaliGemma 3B, using counts converted from the published percentages (author-computed).*

The suppressing heads matter far less, flipping 0.5 to 19.2 percent of prior answers.

MLP layers show the same direction but 1.2 to 8 times weaker. The authors read them as amplifiers of stored facts once attention has picked the route, though no experiment tests that division of labor directly.

One result deserves emphasis because it cuts against a neat story. In Qwen-VL 7B, 85.5 percent of the examples flipped by the group ablation cannot be flipped by removing any single head. The effect is spread across 21 heads.

PaliGemma 3B is the opposite. Head L15H7 (layer 15, head 7) alone flips 58.7 percent of prior answers, out of 95.9 for the whole group. "A sparse circuit" covers both a near-bottleneck and a committee, and you should not expect one intervention recipe to work for both.

## How the heads do it: routing and writing

Two follow-up measurements ask what the heads actually compute.

### Where they look

For each classified head, the authors add up the attention it pays from the last token to all image tokens, giving an image-attention fraction $f$. They compare the two modes:

$$
\delta_h = f_h^{\text{visual}} - f_h^{\text{prior}}
$$

A positive $\delta_h$ means the head looks more at the picture when asked about "this" object. Qwen-VL and LLaVA-NeXT heads do this, with mean differences of ${+0.19}$ to ${+0.24}$. Asked what is usual, they shift their gaze to the text.

PaliGemma heads keep a high image fraction, roughly 0.5 to 0.9, in both modes, with a mean difference near zero. The authors conclude that PaliGemma changes **what is read** from the image tokens, not **where** the head looks, and call this representation routing.

![Bar charts of image-attention fraction per classified head, showing a visual-prior gap in Qwen-VL 3B and nearly equal bars in PaliGemma 3B](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-fig5.webp)

*Figure 5 of the paper: Qwen-VL 3B heads pull attention off the image under the prior question; most PaliGemma 3B heads do not.*

Look at the PaliGemma panel before accepting "near zero" for every head. L16H4 moves from about 0.95 in the visual mode to under 0.4 in the prior mode, a redistribution larger than most Qwen heads show. The mean of ${+0.05}$ hides one large exception. Also, "representation routing" is named from the absence of an attention shift; the paper does not measure what differs in the attended representations.

### What they write

The second probe uses the **logit lens**, a trick that multiplies an internal vector by the model's output word matrix to see which words it points at. For each head they take the difference between its outputs in the two modes and project it:

$$
u_h = W_U \, W_O \,\big(h_{\text{visual}} - h_{\text{prior}}\big)
$$

Here $h$ is the head's output before the output projection, $W_O$ is that projection and $W_U$ is the unembedding (word) matrix. A "hit" means an answer color lands among the top 20 or bottom 20 words of $u_h$. If a head literally writes the answer, hits should be frequent.

A small set of late heads puts the recolored color in the top 20 in more than 80 percent of examples. Most other classified heads score near zero, despite strong causal effects. So the authors split them into early **routing heads**, which steer information, and late **writing heads**, which spell out the answer.

The split is reasonable as a description. But the vector is visual minus prior, so a top-ranked blue says the head writes more "blue" in the visual run. That is evidence about which heads carry the answer difference, not that these heads retrieve "red" from memory.

## Does it survive the obvious objections?

### A different kind of conflict

Color is a two-option game. To test whether the heads are color-specific, the authors repeat the whole pipeline on WHOOPS!, a set of images that violate common sense, such as a cube-shaped watermelon or a snowplow clearing sand. The two prompts elicit answers like snow and sand, from an open vocabulary. Only 42 items are used, and 17 to 33 per model remain conflicting.

Rerunning head classification from scratch recovers most of the original promoting heads: 8 of 9, 19 of 21, 20 of 24, 7 of 8 and 12 of 12 across the five models. Ablating the rediscovered group flips 38.1 to 59.3 percent of prior answers against 3.7 to 14.3 percent of visual ones.

A McNemar test, which compares outcomes example by example, finds the asymmetry significant in four models. The exception is LLaVA-NeXT (p = 0.227, 21 examples), and the effects are much smaller than on color. Still, rediscovering 8 of 9 heads among 576 is very unlikely by chance, so I count this as the strongest evidence that the set is not a color artifact.

### A different kind of contrast

The main experiments vary the question and fix the image. So the found heads might be "heads that react to the word usually" rather than heads that arbitrate between seeing and knowing. The authors therefore rerun with the question fixed and the image swapped between real and recolored.

They report that ablating promoting heads from this analysis flips 1.8 to 40.6 percent of visual answers, "still well below" the 68 to 96 percent prior flips of the main analysis. I do not think that comparison supports the conclusion. It pits one head set's visual flips against another head set's prior flips.

The like-for-like comparison uses both numbers from the same ablation (Table 9 of the paper). In Qwen-VL 3B, Qwen-VL 7B and LLaVA-NeXT the visual answers break far more often than the prior ones. Only the two PaliGemma models keep the original direction.

![Grouped bars for the image-varying contrast, where visual answers break more than prior answers in Qwen-VL and LLaVA-NeXT and the reverse holds in PaliGemma](/imgs/blogs/vision-default-prior-override-causal-mechanisms-of-perception-knowledge-conflict-4.webp)

*Table 9 of the paper redrawn: with the prompt held fixed, the asymmetry reverses in three of five models.*

This is expected if heads selected by swapping images are mostly image readers: removing them hurts seeing. It means the "vision survives ablation" result belongs to the prompt-selected heads, not to every set of conflict-relevant heads. The paper does report that 61 percent of the image-contrast heads also appear in the main set, and that both contrasts find the same late critical window.

The authors themselves list a full two-by-two design (prompt type crossed with image type) as the next step. That is the right experiment.

## Critique

**What holds up.** The paper turns "vision wins" into named components with interventions, across five models and three families, with a stability check, a full head list and a second dataset.

**Necessary is shown, sufficient is not.** Ablation shows the promoting heads are needed for the red answer. To show they can produce it, patching their prior-run output into the visual run (P2V) should flip blue to red. The paper reports per-head P2V flip rates of only 0.0 to 2.6 percent, against 26.9 to 74.0 percent for V2P.

One sentence in Section 4.4 says the heads are "sufficient to restore prior grounding when patched in" and cites the V2P rates. By the paper's own definitions, V2P pastes visual-run activations into the prior run and flips toward the visual answer. So that sentence appears to have the direction backwards, and the small P2V rates say these heads alone do not carry the knowledge answer into a visual run.

**No random-head baseline.** I found no experiment that ablates the same number of randomly chosen heads, or heads from the same layers. Without it we cannot tell how much of the prior-answer fragility is specific. The knowledge answer is the harder one for these models, so it may break under many late-layer perturbations.

**Selection and testing share examples.** Heads are chosen by patching effects on the conflicting examples, then ablated on those same examples. The five-fold check shows the chosen set is stable, but the ablation is never scored on examples held out from selection. WHOOPS! helps on a new distribution, though its ablation also uses heads picked there.

**Zero ablation is a blunt instrument.** A zeroed head puts the model in a state it never sees, and that can inflate the apparent importance of a component. [Optimal ablation](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability) explains why and offers a better replacement value. Mean ablation over the other prompts would be a cheap robustness check here.

**Only the last token.** Whatever happens at image tokens earlier is out of scope, as the authors state. "Vision is the default" is a claim about late-stage arbitration.

**A small inconsistency.** The appendix says L15H7 accounts for 60.3 percent of the group effect, while 58.7 divided by 95.9 is about 61.2 percent (author-computed), perhaps from a different definition.

**What would change my mind.** I would accept "a specific override circuit" if ablating matched random heads left prior answers intact, if held-out ablation reproduced the 68 to 96 percent range, and if patching the full promoting group from the prior run turned visual answers to the usual color. I would drop it if random late heads flipped prior answers at comparable rates.

## What to take away if you build with VLMs

- **Test knowledge questions against contradicting images.** Accuracy on real photos says little about what happens when the picture disagrees.
- **Better perception will not fix this.** The models saw the blue correctly. The failure is in setting it aside when asked.
- **Do not port head indices or recipes across families.** One model redirects attention, another appears to change what it reads.

Related reading: [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in) on sorting heads into helpful and interfering, and [GRASP](/blog/paper-reading/ai-interpretability/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re) on a model holding information it fails to say.

## References

- Niclas Lietzow, Danielle Bitterman, Carsten Eickhoff, William Rudman, Michal Golovanevsky. "Vision-Default, Prior-Override: Causal Mechanisms of Perception-Knowledge Conflict in Vision-Language Models." Findings of EMNLP 2026, pages 43282 to 43298. [aclanthology.org/2026.findings-emnlp.2034](https://aclanthology.org/2026.findings-emnlp.2034/)
- Code released by the authors: [github.com/nlietzow/vision-default-prior-override](https://github.com/nlietzow/vision-default-prior-override)
