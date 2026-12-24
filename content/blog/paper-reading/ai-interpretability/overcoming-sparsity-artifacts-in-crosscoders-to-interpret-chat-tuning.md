---
title: "Overcoming Sparsity Artifacts in Crosscoders: Why Most \"Chat-Only\" Latents Were Never Chat-Only"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How the L1 loss in crosscoders invents fake chat-specific concepts, how Latent Scaling catches them with a one-line regression, and why a BatchTopK crosscoder finds the real ones in Gemma 2 2B chat-tuning."
tags: ["paper-reading", "crosscoders", "model-diffing", "sparse-autoencoders", "batchtopk", "latent-scaling", "chat-tuning", "interpretability", "gemma-2", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-fig1.webp"
excerpt: "A crosscoder said Gemma 2 2B chat had 3,176 concepts its base model lacked. Most of them were artifacts of the L1 penalty. Here is the arithmetic of how that happens, the regression that exposes it, and the loss that fixes it."
paper:
  title: "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning"
  authors: "Julian Minder, Clément Dumas, Caden Juang, Bilal Chughtai, Neel Nanda"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2504.02922"
---

> [!tldr]
> **The claim.** Crosscoders learn one shared dictionary over a base model and its chat-tuned version, and a latent whose base decoder has zero norm gets labelled "chat-only". The authors show that the standard L1 sparsity loss manufactures such latents through two artifacts, **Complete Shrinkage** and **Latent Decoupling**, even when the concept is present in the base model.
>
> **Why it matters.** Model diffing promises to tell you what fine-tuning added. If the tool's headline category is mostly noise, every downstream story about "new concepts from chat-tuning" inherits that noise.
>
> **The surprise.** The neat three-way split of latents (base-only, shared, chat-only) that L1 crosscoders produce is largely a loss-function artifact. Under L1, the "most chat-only" half of latents is no more causal than the "least chat-only" half.
>
> **The fix.** A diagnostic called **Latent Scaling** (a closed-form least-squares fit per latent) flags the fakes, and a **BatchTopK** crosscoder mostly stops producing them. Its chat-specific latents are interpretable: refusal triggers, false user claims, questions about the model's own feelings.
>
> **Where it is thin.** One model pair (Gemma 2 2B), one middle layer, and no way yet to tell a truly new concept from an old one whose firing pattern shifted.

Model diffing asks a narrow question: what did fine-tuning change inside the network? It is narrower than reverse-engineering a whole model, because fine-tuning uses a tiny fraction of pre-training compute, so the changes should be limited in scope. That makes it an attractive place to look for things like sycophancy or reward hacking, behaviors that show up during post-training. The [persona features post](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment) shows model diffing finding a "toxic persona" direction behind emergent misalignment.

The crosscoder (Lindsey et al., 2024) was the first scalable tool built for this job. This paper, from EPFL, ENS Paris-Saclay and the MATS program, audits it: the crosscoder's most quoted output turns out to be mostly an accounting trick of its loss, and the authors show how to measure and avoid it.

## The crosscoder in one paragraph and two equations

**The problem.** A sparse autoencoder (SAE) decomposes one model's activations into a sum of sparsely active, hopefully interpretable directions. To compare two models you would like one shared list of concepts, with a separate "how does this concept look in model A" and "in model B" for each.

**The analogy.** Think of a bilingual dictionary. Each entry is one concept, with a definition written in each language. An entry with an empty definition in one language suggests that language has no word for it.

**The mechanism.** The crosscoder reads the residual-stream activations of both models at the same layer and the same token, computes one sparse code shared by both, and then reconstructs each model's activation with its own decoder. Let $h^{base}(x), h^{chat}(x) \in \mathbb{R}^d$ be the two activations for input string $x$, and let $f_j(x) \ge 0$ be the activation of latent $j$ out of $D$ latents. The reconstructions are

$$
\tilde h^{base}(x) = \sum_{j} f_j(x)\, d_j^{base} + b^{dec,base}, \qquad \tilde h^{chat}(x) = \sum_{j} f_j(x)\, d_j^{chat} + b^{dec,chat}
$$

Here $d_j^{base}, d_j^{chat} \in \mathbb{R}^d$ are the two decoder vectors for latent $j$ and the $b^{dec}$ terms are biases. The encoder is a single ReLU over both inputs, $f_j(x) = \mathrm{ReLU}(e_j^{base} h^{base}(x) + e_j^{chat} h^{chat}(x) + b_j^{enc})$, so the sparse code is genuinely shared. The errors are $\varepsilon^{base} = h^{base} - \tilde h^{base}$ and likewise for chat.

The L1 crosscoder trains on squared reconstruction error plus a sparsity term weighted by $\mu$:

$$
\mathcal{L}_{L1}(x) = \tfrac{1}{2}\lVert \varepsilon^{base}(x)\rVert^2 + \tfrac{1}{2}\lVert \varepsilon^{chat}(x)\rVert^2 + \mu \sum_j f_j(x)\left(\lVert d_j^{base}\rVert_2 + \lVert d_j^{chat}\rVert_2\right)
$$

The detail that matters is the last bracket. Each latent pays for its activation times the **sum** of its two decoder norms. Hold that thought; it is where both artifacts come from.

**How diffing reads the result.** If a concept matters to both models, both decoders need real norm. If it only matters to the chat model, the base decoder has no use for it and its norm should fall to zero. Lindsey et al. turn this into the relative norm difference:

$$
\Delta_{norm}(j) = \frac{1}{2}\left(1 + \frac{\lVert d_j^{chat}\rVert_2 - \lVert d_j^{base}\rVert_2}{\max\left(\lVert d_j^{chat}\rVert_2, \lVert d_j^{base}\rVert_2\right)}\right)
$$

A value of 1 means the base decoder is zero (chat-only), 0 means the chat decoder is zero (base-only), and about 0.5 means equal importance (shared). The paper bins latents as base-only for 0 to 0.1, shared for 0.4 to 0.6, and chat-only for 0.9 to 1.0.

**Worked micro-example.** Suppose latent 7 has $\lVert d^{chat}\rVert = 1.0$ and $\lVert d^{base}\rVert = 0.04$. Then $\Delta_{norm} = \tfrac{1}{2}(1 + 0.96/1.0) = 0.98$, so it lands in the chat-only bin. The entire question of this paper is whether that 0.04 tells you anything about the base model, or only about the loss.

![Figure 1 from Minder, Dumas et al. (2025): histograms of the relative norm difference for the L1 crosscoder (left) and the BatchTopK crosscoder (right) on Gemma 2 2B base versus chat, with the truly chat-specific subset overlaid](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-fig1.webp)

The L1 crosscoder (left) gives the trimodal shape that made crosscoders exciting. The authors' appendix table puts the counts at 1,437 base-only, 53,569 shared and 3,176 chat-only out of 73,728 latents. The BatchTopK crosscoder on the right finds only 134 chat-only latents and 5 base-only ones. The dark overlay, which marks latents that survive the tests described below, is a small fraction of the L1 chat-only bump and most of the BatchTopK one.

## Artifact 1: Complete Shrinkage

**The problem.** Suppose a concept does appear in the base model, but more weakly or more rarely than in the chat model. The honest answer is a small but nonzero base decoder. Does the L1 crosscoder give that answer?

**The analogy.** A tax that charges a flat fee per unit of income, with no deduction for small amounts, pushes people to stop declaring small side incomes entirely. The fee per dollar is the same at the first dollar as at the thousandth.

**The mechanism.** Write $b = \lVert d_j^{base}\rVert$ and fix $\lVert d_j^{chat}\rVert = 1$. The crosscoder's penalty for latent $j$ is proportional to ${1 + b}$, whose derivative in $b$ is exactly 1 everywhere, including right next to zero. A stacked SAE, which treats the concatenated vector $[d^{base}, d^{chat}]$ as one decoder, would instead pay $\sqrt{1 + b^2}$, whose derivative $b/\sqrt{1+b^2}$ vanishes as $b \to 0$. The appendix states this as the difference between $\sqrt{x} + \sqrt{y}$ and $\sqrt{x+y}$ for the squared norms $x, y$.

$$
\frac{\partial}{\partial b}\,(1 + b) = 1, \qquad \frac{\partial}{\partial b}\,\sqrt{1 + b^2} = \frac{b}{\sqrt{1+b^2}} \xrightarrow{\;b \to 0\;} 0
$$

So the crosscoder keeps pushing a small base decoder toward zero with constant force, while the reconstruction benefit of keeping it is small exactly when $b$ is small. Once the marginal reconstruction gain drops below $\mu f_j$, the optimum is $b = 0$. The base model's share of the concept then has to live somewhere else, and the obvious place is the reconstruction error $\varepsilon^{base}$.

![Penalty as a function of base decoder norm: the crosscoder pays a constant slope down to zero, the stacked SAE goes flat near zero](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-1.webp)

**Worked micro-example.** Take $f_j = 1$ and $\mu = 0.04$, roughly the value in the paper's L1 training table. Keeping a base decoder of norm 0.1 costs ${0.04 \times 0.1 = 0.004}$ in sparsity under the crosscoder. If the concept appears in the base activation with magnitude 0.1 along a unit direction, deleting it raises squared error by $\tfrac{1}{2}(0.1)^2 = 0.005$, so it barely survives. Halve the magnitude to 0.05 and deletion costs only ${0.00125}$ of error against ${0.002}$ of penalty: the decoder goes to zero. Under the stacked SAE the penalty for that same 0.05 is about ${0.04 \times (\sqrt{1.0025} - 1) \approx 0.00005}$, so it would happily keep it. (These specific numbers are my illustration; the paper gives the gradient argument and the heatmap, not this calculation.)

**When it bites.** This is a cousin of SAE "shrinkage", with a sharper edge: here it makes one decoder exactly zero, which is the very signal diffing reads.

## Artifact 2: Latent Decoupling

**The problem.** Even with no shrinkage, the crosscoder might represent a shared concept as two separate latents, one "chat-only" and one "base-only", that happen to point in the same direction.

**The analogy.** Two bookkeepers each record half of one expense in separate ledgers. If the auditor charges by amount, two half-entries cost the same as one shared entry.

**The mechanism.** Let concept $C$ have direction $d_C$ in both models and fire on some contexts in both models plus some contexts exclusive to each. Ideally the crosscoder learns three latents: a shared one ($d^{chat} = d^{base} = d_C$), a chat-only one and a base-only one. The L1 crosscoder can reach the same loss with two: a "chat-only" latent with $d^{chat} = d_C, d^{base} = 0$ that fires on both the shared and chat-exclusive contexts, and a twin "base-only" latent that does the mirror image.

The appendix checks the simplest case, where the concept only appears in shared contexts. One shared latent $j$ with activation $\alpha$ costs the same as a pair $p, q$ with $d_p^{base} = d_j^{base}, d_p^{chat} = 0$ and $d_q^{base} = 0, d_q^{chat} = d_j^{chat}$, both active at $\alpha$:

$$
\alpha\left(\lVert d_j^{base}\rVert + \lVert d_j^{chat}\rVert\right) = \alpha\left(\lVert d_p^{base}\rVert + 0\right) + \alpha\left(0 + \lVert d_q^{chat}\rVert\right)
$$

Reconstruction is identical too. The L1 loss is genuinely indifferent between the two solutions, so nothing stops it from choosing the decoupled one.

![Latent Decoupling as two activation grids: the ideal three-latent solution activates one latent on shared tokens, the L1 shortcut activates two at the same penalty](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-2.webp)

**Why BatchTopK breaks the tie.** BatchTopK counts active latents, not decoder norms. On shared tokens the three-latent solution has one active latent and the two-latent solution has two. Under an L0 budget the three-latent solution is strictly cheaper, as long as the dictionary has room for the extra latent.

**Evidence it happens.** The authors searched for (chat-only, base-only) pairs in the L1 crosscoder whose decoders point the same way, and found 109 pairs with cosine similarity above 0.9. About 60% of those pairs mostly fire in different contexts, and the rest overlap substantially, which is the decoupling pattern. In the BatchTopK crosscoder they found no such pairs between chat-only latents and latents with $\Delta_{norm}$ below 0.6.

## The BatchTopK crosscoder

**The mechanism.** BatchTopK, from Bussmann et al., replaces the L1 penalty with a hard budget. For a batch of $n$ inputs it computes a score $v(x_i, j) = f_j(x_i)\left(\lVert d_j^{base}\rVert + \lVert d_j^{chat}\rVert\right)$ for every input and latent, keeps the top $n \cdot k$ scores across the whole batch, and zeroes the rest. Training loss is pure reconstruction plus a small auxiliary term that revives dead latents ($\alpha = 1/32$, $k_{aux} = 512$). At inference a learned threshold $\theta$ replaces the batch-wide selection, set so that on average $k$ latents fire.

No per-latent norm tax means no constant pressure on a small base decoder (against Complete Shrinkage), and a fixed number of slots makes redundant pairs expensive (against Latent Decoupling).

**A subtle design choice.** Because the score sums both norms, BatchTopK prefers shared latents (a latent worth 0.6 to each model beats one worth 1.0 to one model). A per-model top-$k$ variant removed this bias and produced more chat-only latents, but they suffered more decoupling and were not more chat-specific. The bias toward shared latents seems to protect against artifacts.

| Setting | L1 crosscoder | BatchTopK crosscoder |
| --- | --- | --- |
| Models, layer | Gemma 2 2B and 2B-it, layer 13 of 26 | same |
| Dictionary | 73,728 latents (expansion 32) | same |
| Sparsity control | $\mu \approx 0.04$, L0 about 101 | $k = 100$, L0 about 100 |
| Validation FVE (total) | 84.4% | 87.6% |
| Dead latents (val) | 8.1% | 12.0% |
| Chat-only latents ($\Delta_{norm}$ 0.9 to 1.0) | 3,176 | 134 |

Both were trained on 100M tokens of FineWeb and LMSYS chat data.

## Latent Scaling: a regression that asks the base model directly

**The problem.** The norm gap measures what the crosscoder decided to do, not what is actually in the base activations. We want a test that goes back to the activations.

**The mechanism.** For latent $j$, take its chat decoder direction and find the scale $\beta$ that best reconstructs the base activations from it, over $n$ inputs:

$$
\beta_j^{base} = \arg\min_{\beta} \sum_{i=1}^{n} \left\lVert \beta\, f_j(x_i)\, d_j^{chat} - h^{base}(x_i) \right\rVert_2^2 = \frac{\langle Y d, f\rangle}{\lVert f\rVert_2^2\, \lVert d\rVert_2^2}
$$

Here $Y \in \mathbb{R}^{n \times d}$ stacks the target activations, $f \in \mathbb{R}^n$ is the latent's activation on each input, and $d = d_j^{chat}$. It is ordinary one-variable least squares, so it has this closed form and costs one pass over the data. Compute $\beta_j^{chat}$ the same way with chat activations, and take the ratio $\nu_j = \beta_j^{base}/\beta_j^{chat}$. The ratio guards against superposition, since even a real chat concept correlates a little with base features.

The appendix gives a clean reading. If the latent either fires or not ($f_i \in \{0, 1\}$) and the concept is either present at magnitude $\alpha$ or absent, then

$$
\beta = \alpha \cdot P(\text{concept present in target} \mid \text{latent active})
$$

So $\beta$ is the concept's size times how often it really shows up when the latent fires.

![Latent Scaling on five tokens: the chat activation carries the concept on all five, the base activation on one, giving nu of 0.2](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-3.webp)

**Worked micro-example.** A latent fires on five tokens. In the chat model the concept projects at 2 on all five, so $\beta^{chat} = 10/5 = 2.0$. In the base model it appears at 2 on one token only, so $\beta^{base} = 2/5 = 0.4$ and $\nu = 0.2$: mostly chat-specific. If the base model instead carried it on four of five tokens, $\beta^{base} = 1.6$ and $\nu = 0.8$, which says shared, whatever the decoder norms claim.

**Telling the two artifacts apart.** The crosscoder splits base activations into reconstruction and error, $h^{base} = \tilde h^{base} + \varepsilon^{base}$. Each artifact leaves the concept in a different half, so the authors fit $\beta$ against each half separately:

- **Error ratio** $\nu_j^{\varepsilon}$: fit against the reconstruction error with latent $j$ itself removed from the reconstruction. If the base share of the concept was shrunk away, it sits in the error, and $\nu^{\varepsilon}$ is high. That is Complete Shrinkage.
- **Reconstruction ratio** $\nu_j^{r}$: fit against $\tilde h^{base}$. If other base latents rebuilt the concept, it sits in the reconstruction, and $\nu^{r}$ is high. That is Latent Decoupling.

A latent counts as truly chat-specific when $\nu^{\varepsilon} \lt 0.2$ and $\nu^{r} \lt 0.5$. A few L1 latents came out with negative $\beta$ (46 in reconstruction, 1 in error, none in BatchTopK) and were dropped.

![Reading the two ratios: low on both means truly chat-specific, high error ratio means shrinkage, high reconstruction ratio means decoupling](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-4.webp)

**When it fails.** Latent Scaling uses a single direction and a single scalar. A concept whose base version points in a slightly different direction would be under-counted, and the method says nothing about base-only or shared latents, which the paper leaves alone.

## Result 1: most L1 chat-only latents are artifacts

![Figure 2 from Minder, Dumas et al. (2025): error ratio versus reconstruction ratio for chat-only latents (dots) against shared latents in the L1 crosscoder (a) and BatchTopK crosscoder (b), and (c) how many latents fall below each threshold](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-fig2.webp)

The authors computed both ratios for every L1 chat-only latent over 50M tokens, with a sample of shared latents as calibration. In panel (a), the reconstruction ratios of chat-only latents overlap heavily with the shared distribution, which points to decoupling, and error ratios reach about 0.5, which points to substantial shrinkage. In panel (b), BatchTopK chat-only latents show no $\nu^{r}$ overlap with shared latents, and $\nu^{\varepsilon}$ is near zero.

Panel (c) makes the count fair: the 3,176 L1 chat-only latents against the 3,176 BatchTopK latents with the highest $\Delta_{norm}$. At every threshold $\pi$, BatchTopK has more latents with both ratios below $\pi$. Within BatchTopK, $\Delta_{norm}$ correlates with the ratios (Pearson 0.73 for $\nu^{r}$ and 0.87 for $\nu^{\varepsilon}$), so there the cheap norm gap is a valid proxy. The pattern repeats on Llama 3.2 1B and 3.1 8B, RL-tuned models, and an independent L1 crosscoder from Kissane et al.

## Result 2: the norm gap is not causal under L1

The ratios are a statistical story. The authors also want a causal one: do the "most chat-specific" latents actually carry the behavioral difference?

![Figure 3 from Minder, Dumas et al. (2025): add a set of chat-specific latents to the base activation at layer 13, feed the result into the chat model's remaining layers, and measure KL to the true chat output](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-fig3.webp)

**The mechanism.** For a set $S$ of latents, build a hybrid activation by adding the chat decoder contributions to the base activation:

$$
h_S(x) = h^{base}(x) + \sum_{j \in S} f_j(x)\, d_j^{chat}
$$

Patch $h_S$ into the chat model's forward pass at layer 13 and measure $\mathrm{KL}(p^{chat}_{h^{chat} \leftarrow h_S} \,\Vert\, p^{chat})$. Lower KL means set $S$ explains more of what makes the chat model a chat model. Baselines are None (pure base activation), All (every latent, which equals $\tilde h^{chat} + \varepsilon^{base}$), and Error ($\tilde h^{base} + \varepsilon^{chat}$). Each ranking (norm gap, or Latent Scaling via the sum of ranks in $\nu^{\varepsilon}$ and $\nu^{r}$) is split into its top 50% and bottom 50%, again 3,176 latents per crosscoder. Evaluation uses 512 chat interactions with prompts from Ding et al. and responses generated by the chat model.

![Figure 4 from Minder, Dumas et al. (2025): KL divergence to the chat model for each intervention, over full responses (a) and over response tokens 2 to 10 (b), highest 50% in red versus lowest 50% in green](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-fig4.webp)

| Baseline intervention | KL, full response (L1 / BatchTopK) | KL, first 9 tokens (L1 / BatchTopK) |
| --- | --- | --- |
| None (base activation) | 0.282 | 1.047 |
| All latents | 0.116 / 0.115 | 0.231 / 0.230 |
| Error term only | 0.096 / 0.111 | 0.498 / 0.580 |

(Baseline values from the bar labels in Figure 4; the ranked-half comparisons are summarised in the list below using the paper's own text.)

Four things stand out.

1. **Both crosscoders capture the same amount.** Full replacement cuts KL by 59% over full responses and 78% over the first 9 tokens, nearly identically for both. The difference is in how the information is organized, not how much there is.
2. **The norm gap fails under L1.** The highest-$\Delta_{norm}$ half of L1 chat-only latents is no better than the lowest half. Under BatchTopK the top half gives about a 50% KL reduction versus about 6% for the bottom half.
3. **Latent Scaling rescues L1.** Ranked by Latent Scaling, the best half of L1 latents nearly matches BatchTopK, especially on the first 9 tokens. A real subset of L1 chat-only latents is causal; the norm gap just cannot find it.
4. **Early tokens are where chat lives.** KL on the first 9 response tokens is more than three times the full-response KL, matching Qi et al.'s finding that base and chat differ most at the start of a response. On full responses the error term alone recovers slightly more than the dictionary, echoing Engels et al.'s point that SAE error carries real signal; on early tokens the error is more than twice worse.

## Result 3: what the real chat-only latents encode

With BatchTopK the chat-only set is effectively the chat-specific set, and it reads well.

![Figure 8 from Minder, Dumas et al. (2025): latent 2138 fires on questions about the model's own experiences and emotions, latent 14350 fires when the user states something false](/imgs/blogs/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning-fig5.webp)

Latent 70149 fires on harmful-instruction requests but not on a prejudiced statement; latent 20384 does the opposite. Latent 2138 fires on "When were you scared?" at 57.1 but on "When are people scared?" at only 15.7. Latent 14350 is silent on "The Eiffel tower is in Paris" and fires at 48.0 on "The Eiffel tower is in Texas". The appendix lists more: missing user information, joke detection, knowledge boundaries, requested response length.

Autointerpretability scores drop for the L1 latents most affected by the two artifacts, while BatchTopK latents score evenly. And 40% of chat-only latents fire mostly on chat template tokens (the `<start_of_turn>user` style markers). Patching in the chat activation only at template tokens gives KL of 0.239 over full responses and 0.507 over the first 9 tokens, equal to or slightly better than the best 50% of chat-specific latents. A lot of chat-tuning's effect is concentrated in a handful of structural tokens.

The same question applies to any shared dictionary, such as the [universal SAEs](/blog/paper-reading/ai-interpretability/universal-sparse-autoencoders-interpretable-cross-model-concept-alignment): is a model-specific latent real, or did the sparsity penalty make it so? [Feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) is a related case of sparsity pressure bending what a latent means.

## What is load-bearing, and what might not transfer

- **Matched L0.** Both crosscoders sit at about 100 active latents; the paper does not sweep the budget.
- **Initialization scale.** Decoder norm init of 0.05 (L1) and 1.0 (BatchTopK) was, in the authors' words, crucial for convergence.
- **Chat data and the template.** The Kissane et al. crosscoder, trained without Gemma's chat template, found only 265 chat-only latents of 16,384. With 40% of real chat latents on template tokens, data choice decides what you find.

## Critique

**What is strong.** Both artifacts are derived from the loss, each with a test that separates it from the other. The causal patching checks that a ranking predicts behavior, and the matched 3,176-latent samples close the loophole that BatchTopK simply has fewer chat-only latents.

**What is weaker.** The "truly chat-specific" thresholds ($\nu^{\varepsilon} \lt 0.2$, $\nu^{r} \lt 0.5$) are chosen, not derived, and Figure 1's overlay depends on them. And the authors themselves note an awkward corollary: if Latent Scaling identifies chat-specific latents efficiently, you might apply it to any dictionary and question whether a crosscoder is needed at all.

**What is missing.** The biggest gap, flagged in the limitations, is that a crosscoder cannot distinguish a concept born during chat-tuning from an old concept whose activation pattern moved. A sweep over sparsity and width would also show whether BatchTopK's edge belongs to the loss or to this operating point.

**What would change my mind.** If a BatchTopK crosscoder at a different $k$ or width produced a large chat-only set with high $\nu^{r}$, the "BatchTopK fixes it" conclusion would shrink to "BatchTopK at L0 near 100 fixes it". Conversely, if someone found that a stacked SAE with an L1 penalty (which has no sum-of-norms bias) matched BatchTopK on these metrics, it would confirm that the penalty shape, not the TopK budget, is the real culprit.

**The practical takeaway.** Use BatchTopK or another L0 objective, and before calling a latent new, fit its $\beta$ on the other model's activations.

## References

- Minder, J., Dumas, C., Juang, C., Chughtai, B., Nanda, N. "Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning." NeurIPS 2025. [arXiv:2504.02922](https://arxiv.org/abs/2504.02922). Code, models and a demo notebook are open-sourced by the authors.
- Lindsey, J. et al. "Sparse Crosscoders for Cross-Layer Features and Model Diffing." Transformer Circuits Thread, 2024.
- Bussmann, B., Leask, P., Nanda, N. "BatchTopK Sparse Autoencoders." 2024.
- On this site: [Persona Features Control Emergent Misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment), [Universal Sparse Autoencoders](/blog/paper-reading/ai-interpretability/universal-sparse-autoencoders-interpretable-cross-model-concept-alignment), [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), [Scaling and Evaluating Sparse Autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).
