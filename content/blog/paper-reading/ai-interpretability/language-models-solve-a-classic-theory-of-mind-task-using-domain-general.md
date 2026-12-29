---
title: "False Beliefs, Stale Photos and Copied Lists: How LLMs Detect That a Representation Is Out of Date"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How causal mediation, head steering and attention readouts in Qwen2.5-14B-Instruct show that false-belief answers rest on a general divergence detector feeding a separate retrieval step, and where that evidence is thinner than the headline."
tags: ["paper-reading", "theory-of-mind", "false-belief", "causal-mediation", "activation-patching", "attention-heads", "steering", "representational-similarity-analysis", "mechanistic-interpretability", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Language Models Solve a Classic Theory-of-Mind Task Using Domain-General Mechanisms for Divergence Detection"
  authors: "Idil Karen Sahin, Taylor W. Webb, Steven M. Frankland"
  venue: "NeurIPS 2026; read from arXiv 2611.40194v1"
  url: "https://arxiv.org/abs/2611.40194"
---

> [!tldr]
> **Claim.** When Qwen2.5-14B-Instruct answers a false-belief question, a group of mid-layer attention heads signals that a stored representation has diverged from the current world. A mostly separate, later group retrieves the answer token. The same divergence signal shows up for outdated photographs and for copied versus aliased Python lists.
>
> **Why it matters.** Passing the Sally-Anne test is often read as evidence of theory of mind. Here the part of the computation the authors can isolate is not about minds at all.
>
> **Most surprising result.** A steering direction estimated from photograph prompts moves belief answers by 23.2 logits, more than the 20.9 logits of the direction estimated from belief prompts.
>
> **Where it is thin.** The stimuli are short and templated, there are only two candidate answers, and removing the divergence direction at one layer redirects attention strongly but flips few false-belief answers.

This post analyzes arXiv 2611.40194v1, the preprint of the NeurIPS 2026 paper. Every number comes from that PDF, including its appendices, unless it is marked **author-computed** (meaning computed by me from the paper's figures).

## The question behind the Sally-Anne test

The false-belief task is the classic probe for theory of mind. Sally puts a marble in a basket and leaves. Anne moves it to a box. Where will Sally look?

The right answer is "the basket", which is not where the marble is. To get it right, you must keep what Sally believes apart from what is true. Large language models now solve such vignettes, but behaviour alone cannot say how.

The authors lay out three candidate explanations:

- **Memorized stories.** These vignettes are everywhere in training data, so the model may have learned their event template.
- **A belief-specific circuit.** Human neuroimaging points to regions, such as the right temporoparietal junction, that respond more to false beliefs than to false photographs. A model could grow something similar.
- **Domain-general state tracking.** The model may use one general computation, "is this stored thing out of date?", that serves beliefs, photographs and program variables alike.

If the machinery is about minds, a photograph of a truck should not recruit it, and Python code certainly should not. The paper tests that and lands on the third answer, with caveats.

## The design: change one thing at a time

Each prompt here has three parts: a representation is formed, the world changes, and a question queries the representation.

![Paper Figure 2: the three task domains and the three condition types, shown with the food truck example](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-fig2.webp)

*Figure 2 from the paper. Left: belief, photograph and code versions of the same structure. Right: which property each condition type changes.*

The three domains line up like this:

| Domain | Stored representation | "Diverged" case | "Not diverged" case |
| --- | --- | --- | --- |
| Belief | Alice saw the truck on Riverside | Alice looks away before the truck moves | Alice keeps watching |
| Photo | A photo of the truck | Taken before the move | Taken after the move |
| Code | `b` made from list `a` | `b = a.copy()`, then `a[i]` changes | `b = a`, then `a[i]` changes |

On top of this, three **condition types** decide what differs between the two prompts in a pair:

- **Divergence-change.** Divergence status differs, the correct answer is the same.
- **Answer-change.** The correct answer differs, divergence status is the same.
- **Dual-change.** Both differ.

The story tasks use three scenarios (food truck, hair styling, library book) and two patching directions. There is also a **state-only control**, an answer-change condition in a story with no agent. In total there are 48 cells, each with between 129 and 198 valid prompt pairs.

## Technique 1: causal mediation, one head at a time

**Problem.** Qwen2.5-14B has 48 layers with 40 attention heads each, so 1920 heads. Which of them carry "this belief is stale"?

**Analogy.** Imagine two identical switchboards handling two nearly identical calls. You unplug one cable from board A and plug it into board B. If board B now behaves a bit like board A, that cable carried the difference.

**Mechanism.** Run the source prompt and cache each head's output at the final token. Run the target prompt, but overwrite one head's output with the cached source value. Then check whether the logits move toward the answer the hypothesis predicts.

**Math.** The score for the head at layer $\ell$ and index $h$ is

$$
s^{(\ell,h)} = \big(f(p_{tgt}^{*})[y_{causal}] - f(p_{tgt}^{*})[y_{tgt}]\big) - \big(f(p_{tgt})[y_{causal}] - f(p_{tgt})[y_{tgt}]\big)
$$

Here $f(p)[y]$ is the next-token logit of answer $y$ on prompt $p$. The symbol $p_{tgt}$ is the unmodified target prompt and $p_{tgt}^{*}$ is the same run with one head patched. The token $y_{tgt}$ is the target's correct answer, and $y_{causal}$ is the answer the hypothesis predicts after patching.

In words: how much did the patch raise the predicted answer relative to the correct one? A positive score means the head pushed toward the hypothesis.

**Worked example.** Take a divergence-change pair. In the source, the truck starts on Riverside, moves to Sycamore, and Alice looked away, so the answer is Riverside. In the target, the truck starts on Sycamore, moves to Riverside, and Alice kept watching, so the answer is also Riverside.

The answers match, so copying the source answer would change nothing. But if the head carries "diverged", the target should now answer with its own old location, Sycamore. Suppose the margin "Sycamore minus Riverside" goes from minus 9 to minus 4 after the patch. The score is 5, even though the top answer did not flip. These margins are illustrative numbers, not the paper's.

![Redrawn worked example: patching one head in a divergence-change pair moves the answer toward the old location](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-1.webp)

*The divergence-change patch on one tiny story. Carrying "out of date" into a true-belief run pushes the model toward the old location. Logit margins are illustrative.*

This design is the clever part. Because the source and target share their answer, a head that merely transports "Riverside" scores zero or negative. Only a head that carries something about the relationship between representation and world can score.

**When it fails.** Single-head patching misses heads that act only in groups and can undercount redundant ones.

## Result 1: two populations at two depths

Averaging scores over cells gives one vector per condition with 1920 entries, which the authors call a **fingerprint**. Plotting it as a layer by head grid shows where the action is.

![Paper Figure 3: per-head causal mediation heatmaps for divergence-change, answer-change and dual-change belief conditions](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-fig3.webp)

*Figure 3 from the paper. Divergence-change effects (a) sit lower in the stack than answer-change effects (b). The dual-change map (c) looks like both together. Each panel is scaled to its own maximum, and negative scores are clamped to zero.*

The prominent divergence-change cluster lies at layers 29 to 35. The answer-change cluster lies later, at layers 36 to 46. The two fingerprints are only weakly correlated: $r = 0.209$ for raw scores and $r = 0.260$ with negatives clamped to zero.

The bulk of the network, roughly the first 26 layers, is nearly blank at the final token.

![Redrawn layer map of Qwen2.5-14B-Instruct showing the divergence band, the answer band, the steered heads and the residual edit point](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-2.webp)

*Where each experiment acts, on the 48-layer axis. The divergence band ends about where the answer band begins.*

Several head sets appear in this paper and are easy to confuse:

| Head set | Size | How selected | Used for |
| --- | --- | --- | --- |
| Belief-divergence, steering | 22 | Top 32 divergence-change belief, minus the top 22 answer-change belief | Steering, layers 28 to 36 |
| Story divergence / story retrieval | 32 / 22 | Top heads of each belief fingerprint | Similarity analysis, position control |
| Code divergence / code retrieval | 12 / 14 | Significant heads in the code conditions | Similarity analysis |
| Answer retrieval, residual experiment | 26 | Layers 42 to 46 | Attention and query interventions |

One detail to note: 32 heads minus the overlap leaves 22, so 10 of the top 32 divergence heads are also among the top 22 answer heads (**author-computed**). The main text separately says the two head sets "shared five heads in the belief task" without saying which selection rule those sets use. The populations are largely distinct, not disjoint.

## Technique 2: testing whether the two signals add

**Problem.** Two heatmap clusters suggest two processes. Do they compose when both properties change?

**Mechanism.** If divergence tracking and answer retrieval are separate parts that combine, then the dual-change fingerprint should look like the sum of the other two, head by head.

**Math.** The prediction is

$$
r(\mathbf{x}_{dual}, \mathbf{x}_{div} + \mathbf{x}_{ans}) \gt \max\big(r(\mathbf{x}_{dual}, \mathbf{x}_{div}),\ r(\mathbf{x}_{dual}, \mathbf{x}_{ans})\big)
$$

where each $\mathbf{x}$ is a 1920-entry fingerprint and $r$ is the Pearson correlation. The authors also fit a regression with free weights:

$$
\mathbf{x}_{dual} = a\,\mathbf{x}_{div} + b\,\mathbf{x}_{ans} + c\,\mathbf{1} + \boldsymbol{\epsilon}
$$

Exact unweighted addition would give $a = b = 1$ and $c = 0$. The term $\boldsymbol{\epsilon}$ is the per-head residual.

**Result.** The unweighted sum correlates with the dual-change fingerprint at $r = 0.980$. The divergence part alone reaches 0.807 and the answer part alone 0.720.

![Redrawn bar chart comparing each single-change fingerprint and their sum against the dual-change fingerprint](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-3.webp)

*The sum beats both parts, with raw or clamped scores. Shuffling head identities within each layer breaks most of the agreement.*

The controls matter here. Heads in one layer may behave alike, so a layer profile alone could produce a high correlation. Shuffling head identities within each layer of the summed fingerprint caps the clamped correlation at 0.451, against the observed 0.971.

| Model and task | Divergence weight $a$ | Answer weight $b$ |
| --- | --- | --- |
| Qwen belief | 1.01 [0.97, 1.05] | 0.79 [0.73, 0.88] |
| Gemma belief | 1.13 [1.07, 1.20] | 0.92 [0.87, 0.98] |
| Qwen code | 1.03 [0.98, 1.07] | 1.01 [0.95, 1.05] |

So addition is approximate. In the belief task the answer-retrieval part enters the dual-change condition at less than full strength, especially in Qwen. Larger effects also carry larger residuals ($r = 0.69$ in Qwen).

The bracketed intervals come from resampling heads, not prompts. They measure sensitivity to which heads are included, not to new prompts.

**When it fails.** A correlation over 1920 mostly near-zero entries is driven by a few dozen large heads. It does not show two cleanly separable modules.

## Result 2: the same heads for beliefs, photos and code

This is the test that separates the three hypotheses. If divergence heads are about minds, the photograph and code fingerprints should look different.

![Paper Figure 5: divergence-change fingerprints for belief, photograph and Python code prompts](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-fig5.webp)

*Figure 5 from the paper. The bright heads in the belief, photograph and code panels sit in the same places. Note that the colour scales differ: the code effects are smaller.*

The correlations between divergence-change fingerprints (clamped scores) are:

| Pair | Divergence-change | Answer-change |
| --- | --- | --- |
| Belief and code | 0.902 | 0.734 |
| Photo and code | 0.848 | 0.731 |
| Belief and photo | 0.757 | 0.974 |

The first row is the striking one. A story about Alice and a truck shares its divergence heads with a Python snippet more closely than with a photograph story. Raw scores give the same ordering (0.867, 0.851, 0.763).

The state-only control, with no agent and no photo, matches the answer-change profiles too: $r = 0.907$ with belief, 0.949 with photo and 0.662 with code. So the answer-retrieval heads look like ordinary "look up where the thing is" machinery.

Gemma-2-27B-it (46 layers, 1472 heads) shows the same depth ordering. Its divergence-change belief heads sit in a mid-to-upper band, with answer heads above. Its sum-of-parts correlation is 0.986 raw.

## Technique 3: steering with a borrowed direction

**Problem.** Shared fingerprints show the same heads matter. They do not show that those heads write the same kind of signal in each domain.

**Mechanism.** For each of the 22 steering heads, take the mean output on non-diverged prompts minus the mean on diverged prompts. Estimate this direction from one domain, rescale it to the size it has in the target domain, and add it to the head on target prompts.

**Math.** For head $h$ on prompt $p$, the edit is

$$
z'_h(p) = z_h(p) + \alpha\, s_p\, \lVert d^{T}_h \rVert \frac{d^{S}_h}{\lVert d^{S}_h \rVert}
$$

Here $z_h(p)$ is the head's output and $d^{S}_h$, $d^{T}_h$ are the mean differences in the source and target domains. The sign $s_p$ is plus one for diverged prompts and minus one otherwise. The coefficient $\alpha$ is plus one to push toward the opposite status and minus one to push toward the prompt's own status.

The readout is the shift in the logit margin (alternative minus correct answer), minus the shift caused by a random direction of the same norm. This subtraction removes the "any big perturbation hurts" effect.

![Paper Figure 6: change in logit margin after per-head steering with directions from belief, photo and code prompts](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-fig6.webp)

*Figure 6 from the paper. Dark bars push toward the opposite status, light bars toward the prompt's own status. Shuffling directions across heads removes the effect.*

On belief prompts ($n = 72$), the three source domains give these shifts at $\alpha = 1$:

- Photograph direction: plus 23.2 logits
- Belief direction: plus 20.9 logits
- Code direction: plus 15.6 logits

Borrowed directions therefore reach 75 to 111 percent of the native effect on belief prompts. Permuting the same directions across heads leaves effects within one logit, so the direction has to land on the right head.

Transfer is weaker elsewhere, and this is easy to miss if you read only the belief numbers:

| Target prompts | Source direction | Share of native effect |
| --- | --- | --- |
| Belief | Photo, code | 111%, 75% |
| Photo | Belief, code | 68%, 23% |
| Code | Belief, photo | 36%, 39% |

So there is a shared causal component, and also a large domain-specific part. On code prompts, roughly two thirds of the native effect does not come from the story-derived directions. "Domain-general" here means substantially overlapping, not identical. Reversing the sign reverses the belief effects clearly, though in my reading of the plot several photo and code cells sit near zero.

**When it fails.** Within-domain directions are fitted and evaluated on the same prompts, so the cross-domain numbers are the clean ones.

## Technique 4: does the signal steer where retrieval looks?

**Problem.** The divergence heads do not output a location name. Something downstream has to use their signal to pick one.

**Analogy.** A pointer is not the value. It says which slot to read.

**Mechanism.** The authors compute the mean residual stream difference between false-belief and true-belief prompts at the final token after layer 41. Then, at the input to layer 42, they subtract it on false-belief prompts or add it on true-belief prompts. Finally they measure how much the 26 retrieval heads in layers 42 to 46 attend to each location name.

The edit is

$$
d = \mu_{FB} - \mu_{TB}, \qquad x' = x - \beta d \ \text{ (deletion)}, \qquad x' = x + \beta d \ \text{ (injection)}
$$

where $\mu_{FB}$ and $\mu_{TB}$ are mean residual states on the fitting half, $x$ is the residual vector at the final token, and $\beta = 4$. The strength was chosen from a sweep over eight values to balance effect against output stability.

![Paper Figure 7: attention from the final token to old and current locations before and after steering](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-fig7.webp)

*Figure 7 from the paper. Removing the direction from false-belief prompts moves attention to the current location. Adding it to true-belief prompts tips the balance the other way.*

On false-belief prompts, attention to the old location falls from 11.5% to 7.3% while attention to the current location rises from 3.5% to 9.6%. The balance clearly flips.

On true-belief prompts, attention to the current location collapses from 12.0% to 3.0%. Attention to the old location does not rise; it falls slightly, from 6.8% to 5.3%. So the injection flips the ranking mainly by suppressing the current location. A pure "point at the old slot" story would predict a gain there. That is my observation, and the paper does not discuss it.

### Are the queries the route?

To check that attention matters for the answer, the authors patch the retrieval heads' query vectors. Restoring the unedited queries while steering stays on undoes part of the effect. Copying steered queries into a clean run reproduces part of it.

| Quantity (logits) | False belief, subtract | True belief, add |
| --- | --- | --- |
| Full steering effect | 13.49 | 5.37 |
| Recovered by restoring retrieval queries | 2.80 (20.8%) | 3.11 (58.0%) |
| Recovered by restoring control heads | 0.71 (5.2%) | 0.36 (6.7%) |
| Reproduced by transplanting queries | 4.07 (30.1%) | 1.75 (32.6%) |

The queries carry a real part of the effect, well above layer-matched control heads. On false-belief prompts, though, about four fifths of the shift survives restoration. Much of the influence travels another way.

### A large logit shift, few flipped answers

The appendix reports first-token accuracy, which I find the most sobering table in the paper.

![Redrawn grouped bar chart of first-token accuracy under residual steering and control directions](/imgs/blogs/language-models-solve-a-classic-theory-of-mind-task-using-domain-general-4.webp)

*Removing the direction from false-belief prompts barely changes accuracy compared with control directions. Adding it to true-belief prompts clearly does.*

On false-belief prompts, deleting the direction takes accuracy from 96.9% to 94.2%. A random direction of the same size gives 94.7%, and a shuffled-label direction 92.0%. So by behaviour, deletion is indistinguishable from noise (**author-computed** gap to random: 0.5 points).

Yet the same edit moves the logit margin by 13.49 logits and flips the attention balance. The likely reading is that the clean margin is so large that a shift of that size rarely crosses zero. That is my inference.

On true-belief prompts the effect is real: accuracy drops from 92.9% to 64.4%, against 85.8% for a random direction, and 31.1% of answers become the old location. The asymmetry suggests that one direction at one layer is sufficient to induce "diverged" behaviour fairly often, but not necessary for it.

This fits the depth picture: the answer-change cluster starts at layer 36, so some retrieval machinery sits upstream of the layer 42 edit.

## What the heads represent

In the story tasks, the false-belief answer is always the first location mentioned. A detector for "diverged" and a detector for "read the first location" would look the same: the two model matrices correlate at $r$ between 0.996 and 0.999.

Code breaks the tie, because the queried slot and the padding can vary independently of copy versus alias. The authors use **representational similarity analysis**: build a matrix of distances between head outputs for every pair of 144 prompts, then correlate it with a matrix predicted by each hypothesis.

For a head output $z_i$ on prompt $i$, the distance entry is

$$
D_{ij} = 1 - \cos(z_i, z_j)
$$

The comparison is a Spearman rank correlation between the upper triangles, with significance from 1000 label permutations.

| Head set | Copy or alias | Queried slot token position | Answer identity |
| --- | --- | --- | --- |
| Code divergence (12) | 0.851 | 0.209 | 0.059 |
| Story divergence (32) | 0.775 | 0.299 | 0.149 |
| Code retrieval (14) | 0.373 | 0.155 | 0.461 |
| Story retrieval (22) | 0.613 | 0.122 | 0.448 |

In this first experiment the divergence sets encode copy versus alias far more than any position feature. The story-selected set, chosen on Alice and trucks, fits Python copy status at 0.775.

The retrieval side is weaker than the main text's "very close match" suggests. A correlation of 0.461 with answer identity sits against a noise ceiling of 0.63, about 73% of what is achievable (**author-computed**).

A second experiment asks whether the heads track "this list is a copy" or "the value I am asking about changed". After removing the other factor, the divergence heads keep an association with whole-list divergence (partial correlation 0.282 for the code set) but none that is significant with slot divergence.

Here is the caveat. In that experiment the queried slot's token position correlates with the divergence sets at 0.405 and 0.496, higher than object divergence at 0.294 and 0.231. The authors flag it and run a causal control with one-element lists where the answer token sits at the same absolute position in both prompts. Matched effects stay positive, with matched to unmatched ratios between 0.89 and 0.99.

So the effect does not require a position difference. It does not follow that the representation is free of position, and the authors say as much.

## What I take from it

The paper's central picture is compact. A mid-layer signal says "stored and current disagree". A later step uses that to decide which of two places to read.

This resembles the lookback mechanism from Prakash and colleagues, where an identifier is copied to both a stored item and a later query. It also echoes what Webb and coauthors found for [symbolic mechanisms in abstract reasoning](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models): an abstract variable is computed first and a retrieval head dereferences it. The contrast between [positional and symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l) is the right lens for the position question above.

Some limits matter before you quote the headline:

- **Two candidates only.** With two locations, a pointer and a simple bias on the retrieval queries look the same. The authors say this themselves and propose three or more referents.
- **Short, regular stimuli.** First-order beliefs, three scenarios, one update. Nothing about second-order beliefs, lying, or repeated updates.
- **Known brittleness is untested.** Work such as ExploreToM shows large failures on varied stories. These heads have not been intervened on there.
- **Two instruction-tuned models.** Residual steering and the attention readout were run only in Qwen.
- **No claim of absence.** Not finding a belief-specific circuit is not evidence that none exists. The methods find what differs between paired prompts, and a shared component can sit beside specialized ones.

A memorized story template would not predict transfer to Python code, so that account is weakened. A more abstract template, "something was saved before a change", is compatible with everything here, and is close to the authors' own proposal.

The most reusable idea is the answer-held-fixed patch. It isolates a relational property from the answer that usually travels with it, and it suits any "which version do I read" question, such as stale caches or superseded instructions.

## What would change my mind

I would drop the domain-general reading if, on stories with three candidate locations or two characters with different stale values, the same heads stopped carrying a transferable signal and a separate belief-only set appeared. I would also drop it if intervening on the 22 heads had little effect on procedurally generated theory-of-mind stories the model solves correctly.

I would strengthen it if ablating the divergence heads, not just patching them, broke false-belief, stale-photo and copy questions together while leaving ordinary location questions intact. The paper does not run that joint ablation.

## References

- Idil Karen Sahin, Taylor W. Webb, Steven M. Frankland. *Language Models Solve a Classic Theory-of-Mind Task Using Domain-General Mechanisms for Divergence Detection.* NeurIPS 2026. [arXiv:2611.40194](https://arxiv.org/abs/2611.40194). [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/148276).
- Authors' code and data: [github.com/idilks/theory-of-mind-cma](https://github.com/idilks/theory-of-mind-cma).
