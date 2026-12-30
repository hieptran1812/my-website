---
title: "Can Activation Steering Capture Multidimensional Authorship Style? One Vector per Aspect, One Shared Direction, and What Is Left Over"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How Tran, Bao and Carpuat build one steering vector per rhetorical aspect from a writing sample, merge them without cancelling them, and search the steering strength per input, plus what their ablations do and do not show."
tags: ["paper-reading", "interpretability", "activation-steering", "authorship-style-transfer", "contrastive-activation-addition", "model-merging", "representation-geometry", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Can Activation Steering Capture Multidimensional Authorship Style?"
  authors: "Hieu Tran, Calvin Bao, Marine Carpuat"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2669/"
---

> [!tldr]
> - **Claim.** You can capture a person's writing style from one sample without training and without describing it in words. Ask the model to rewrite the sample against itself along several rhetorical aspects, turn each contrast into a steering vector, merge the vectors, and add the result to the residual stream.
> - **Geometry.** The aspect vectors are all positively aligned in raw space. After removing the first principal component, 60% of aspect pairs point against each other, and what is left still matters for style.
> - **Result.** The method, called A3S, is preferred over the trained TinyStyler model by human annotators on Reddit (61.6% of non-tie judgments) and by a GPT-4.1 judge on three benchmarks.
> - **Where it is thin.** Three of the six scored aspects are poorly isolated by the rewriting step, merging all aspects scores below the best single aspect, and the shared direction may partly reflect the rewriter rather than the author.

Authorship style transfer asks a model to rewrite a source sentence so it sounds like a particular person, given only a sample of their past writing, without changing what it says.

Hieu Tran, Calvin Bao and Marine Carpuat (University of Maryland) ask whether this can be done inside the network, by building a direction in activation space directly from the sample. I read the camera-ready version in the ACL Anthology (EMNLP 2026). Anything I computed or inferred myself is labelled as such.

## The problem: one vector, many habits

The usual routes each give something up.

| Route | How it works | What it costs |
| --- | --- | --- |
| Prompt with a description | Ask the model to describe the style, then rewrite to match | Fine-grained habits get flattened into adjectives |
| Prompt with the sample | Show the sample and say "write like this" | The model borrows words and topics from the sample |
| Trained model (TinyStyler) | Condition a small model on a learned authorship embedding | Needs training data, may not travel to new domains |
| One steering vector | Contrast "styled" with "neutral" text and add the difference | Different habits collapse into one direction and can cancel |

The last row is the one this paper attacks. The proposed method, Aspect-Aware Activation Steering (A3S), makes one direction per aspect of style, merges them with a rule borrowed from model merging, and picks a steering strength separately for every input.

![Figure 1 from Tran et al. (2026): the A3S pipeline, from a target exemplar through per-aspect contrast rewrites, merged style vector, and a searched scaling factor into the steered model](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-fig1.webp)

## Technique 1: contrastive activation steering

**The problem.** You want to push a model's output toward a property without updating any weights.

**Intuition.** If you have two texts that differ mainly in one property, the difference between the model's internal states for them is a rough arrow that means "more of that property". Add the arrow while the model writes.

**Mechanism.** Run each text through the model, take the residual stream at layer $\ell$, and average over all token positions. That gives one vector per text. Subtract.

$$
s_\ell = h_\ell(y^+) - h_\ell(y^-)
$$

Here $y^+$ is the text that has the property, $y^-$ is the text that lacks it, and $h_\ell(y) \in \mathbb{R}^d$ is the mean-pooled residual representation of text $y$ at layer $\ell$, with $d$ the hidden width. During generation the hidden state gets a scaled copy of the arrow:

$$
h'_\ell = h_\ell + \alpha s_\ell
$$

The scalar $\alpha$ is the steering coefficient. Larger means a stronger push and, past some point, broken text.

**Worked micro-example (mine).** If the styled text averages to $(2, 1, 0)$ and the contrast text to $(1, 1, 1)$, the direction is $(1, 0, -1)$. With $\alpha$ set to one half, a hidden state of $(0, 3, 2)$ becomes $(0.5, 3, 1.5)$.

**When it fails.** The arrow contains every systematic difference between the two texts, not only the one you meant.

The authors inject into layers 8 to 18 for Llama-3.2-3B-Instruct and 11 to 31 for Qwen3-4B, during prefill and decoding, with greedy generation.

The layer choice comes from a check on held-out text. For each aspect they ask how often the projection onto the direction is higher for the target author's text than for a foil author's.

![Figure 5 from Tran et al. (2026): accuracy of each aspect direction at telling the target author from a foil author, plotted across layer depth with a chance line](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-fig4.webp)

The paper reads this as peak separability in the middle layers, with Perspective and Tone peaking around layers 10 to 20. This is a read-out test. It shows that a direction separates two authors at a layer, not that writing at that layer is what changes the output.

## Technique 2: one contrast per aspect, built from the sample itself

**The problem.** There is no dataset of "this author" versus "not this author" pairs. All you have is one sample.

**Intuition.** Manufacture the negative side. Take the author's text and rewrite it so that exactly one habit is flipped: serious where they were funny, third person where they used "I", literal where they used imagery.

**Mechanism.** The aspect list comes from rhetoric and composition handbooks: Tone, Diction (also called Vocabulary), Perspective, Structure, Figurative Language, Syntax and Surface. For each aspect $d$, the same frozen model writes $K = 4$ flipped rewrites of the exemplar. Appendix A.2 states that the exemplar itself serves as the positive text.

$$
s_{\ell,d} = \frac{1}{K} \sum_{k=1}^{K} \Big( h_\ell(y^+_d) - h_\ell(y^-_{d,k}) \Big)
$$

Here $s_{\ell,d}$ is the direction for aspect $d$ at layer $\ell$, $y^+_d$ is the exemplar, and $y^-_{d,k}$ is the $k$-th flipped rewrite. The main results use the four aspects that did best on a development set: Figurative, Tone, Perspective and Structure. Four aspects times four rewrites is 16 generations per target author.

**When it fails.** A rewriter cannot always flip one thing. The authors measure this directly. GPT-4.1 scores how much each of six aspects changed in 200 rewrites per target aspect. Purity@1 is how often the intended aspect got the highest change score.

| Target aspect | Purity@1 | Purity@2 |
| --- | --- | --- |
| Vocabulary | 0.985 | 1.000 |
| Tone | 0.935 | 0.965 |
| Syntax | 0.870 | 0.940 |
| Perspective | 0.635 | 0.680 |
| Figurative | 0.505 | 0.590 |
| Structure | 0.255 | 0.510 |

Local habits are isolated well and discourse habits are not. Three of the four aspects in the final method (Figurative, Perspective, Structure) are the noisy ones, so the "Structure vector" is better read as "whatever this prompt tends to change".

### The exemplar cancels between aspects (my observation)

Equation 4 has a consequence the paper does not spell out. Write $m_d$ for the average activation of the four rewrites of aspect $d$, and $t$ for the exemplar. Then:

$$
s_d = h(t) - m_d \quad\Rightarrow\quad s_d - s_e = m_e - m_d
$$

Every aspect direction ends at the same point, the exemplar. The difference between any two of them does not involve the exemplar's activation at all. It is purely the gap between two sets of machine-written rewrites.

![Schematic of four aspect directions, each running from a cluster of model-written rewrites to the single human exemplar, so that they share a large common part and differ only by the gaps between rewrites](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-1.webp)

The rewrites are generated from the exemplar, so their gaps still depend on the author. But it means two different things are bundled into the part all aspects share: the author's style, and whatever separates a human-written post from anything this model writes. The authors raise a version of this in their limitations, saying the shared component could partly reflect the generator.

## Technique 3: what the aspect directions look like

The paper's central finding is geometric. Across 15 target profiles, every pair of raw aspect vectors has positive cosine similarity. Then the first principal component (PC1) is removed from each, and the picture flips: 60% of pairs become negatively correlated.

![Figure 3 from Tran et al. (2026): pairwise cosine between aspect directions, all positive in raw space on the left and mixed with many negative entries after removing the first principal component on the right](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-fig2.webp)

The authors call the first part a shared authorship backbone and the rest aspect-specific residuals. In their reading, Perspective and Structure point opposite to Syntax and Vocabulary.

**How big are the residuals?** Appendix A.11 reports residual norm over total norm: about 0.82 to 0.83 for Figurative, Structure and Perspective, 0.55 for Syntax, 0.36 to 0.37 for Tone and Vocabulary, and 0.627 overall.

The appendix glosses that average as "roughly two-thirds of each aspect direction" lying outside the backbone. Norms do not add that way. For an orthogonal split the squared parts add, so 0.627 is about 39% of squared length outside PC1 (author-computed, applied to the average ratio). The residuals are still far from negligible.

**Do not over-read the negative cosines (my caution).** The paper does not say whether the PCA is mean-centred. If it is, the six residuals sum to zero by construction, which forces their pairwise dot products to be negative on average. In that case "60% of pairs are negative" is close to guaranteed, and the informative part is which pairs are negative.

### Does the leftover part carry style?

The authors run a better test. Let $u_{\text{PC1}}$ be the unit vector along the shared component and $R$ the set of residuals. They steer with:

$$
v(\lambda) = u_{\text{PC1}} + \lambda \cdot \text{PCB}(R)
$$

PCB is the merge rule explained in the next section, and $\lambda$ sets how much of the merged residual goes in. Negative $\lambda$ reverses it. The score is StyleCAV similarity to the target author on the Reddit development set.

![StyleCAV on the development set rising from 0.153 with the residual reversed, through 0.267 with the shared part only, to 0.359 with the residual amplified](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-4.webp)

Reversing the residual hurts and amplifying it helps. The rise is not strictly monotone (0.310 at 0.5, 0.298 at 0.75), but the trend is clear.

One caveat is mine. The first term is a unit vector and the second is not stated to be normalised, so changing $\lambda$ changes the length of $v$ as well as its direction. With a fixed $\alpha$, a longer vector is a stronger push. The sweep therefore mixes "right direction" with "more steering", although the drop on the negative side is hard to explain by length alone.

A second table compares constructions at two fixed strengths.

| Construction | $\alpha$ = 0.4 | $\alpha$ = 0.5 |
| --- | --- | --- |
| PC1 only | 0.088 | 0.267 |
| Residuals only (PCB) | −0.218 | −0.166 |
| PC1 + mean of residuals | 0.211 | 0.315 |
| PC1 + PCB of residuals | 0.241 | 0.339 |
| Mean of raw aspect vectors | 0.211 | 0.317 |
| PCB of raw aspect vectors | 0.287 | 0.378 |

Residuals alone fail, so they need the shared part as an anchor. Simply running PCB on the raw vectors beats the explicit decomposition. The paper takes this as a sign that PCB does best when it handles shared and specific parts together. A3S never performs the PCA split at inference.

## Technique 4: merging without cancelling

**The problem.** Averaging vectors that disagree on a coordinate shrinks that coordinate, even when one of them has a large and meaningful value there.

**Intuition.** Treat each aspect vector like a separately fine-tuned model you want to merge. Model merging has rules for this. Parameter Competition Balancing (PCB) gives each coordinate of each vector its own weight.

**Mechanism.** Two scores are computed. Intra-balancing $R_k$ asks how large this coordinate is relative to others. Inter-balancing $A_k$ asks how well vector $k$ agrees in direction with the rest.

$$
R_k = \frac{|s_{\ell,k}|}{\sum_j |s_{\ell,j}| + \epsilon}, \qquad A_k = \frac{s_{\ell,k} \cdot C_{\neq k}}{\lVert s_{\ell,k} \rVert_2 \, \lVert C_{\neq k} \rVert_2 + \epsilon}, \qquad s_\ell = \sum_k (R_k + A_k) \odot s_{\ell,k}
$$

The symbol $\epsilon$ is a small constant against division by zero, and $\odot$ is element-wise multiplication. The text does not define $C_{\neq k}$; from the description it is a summary of the other aspect vectors. It also does not say whether the index $j$ runs over coordinates or over aspects. Appendix A.2 adds a step the equation omits: only the top 50% of coordinates by importance score are kept, before min-max normalisation, separately at each layer. To reproduce this, read the PCB paper alongside the equation.

**Worked micro-example (mine, mean versus sign-aware idea).** Two aspects give $(4, 1)$ and $(-2, 1)$. The mean is $(1, 1)$: the first coordinate lost most of the large value. A rule that weights by magnitude gives the first vector twice the say on coordinate one, $(4 \cdot \tfrac{2}{3}) + (-2 \cdot \tfrac{1}{3}) = 2$, and leaves coordinate two at 1. This is only the intra-balancing idea, not the full PCB formula.

**When it fails.** The ablations answer this more sharply than the text does.

![StyleCAV on the development set for no aspect prompting, the best single aspect, and mean versus PCB merging of four aspects and of all aspects, showing that merging every aspect falls below the best single one](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-3.webp)

With the top four aspects, PCB scores 0.485 on development StyleCAV, median 0.459, mean 0.442 and TIES-Merging 0.428. With all aspects the same rules give 0.388, 0.422, 0.396 and 0.390.

Figurative alone scores 0.463. So the best four-aspect merge beats the best single aspect by 0.022, and the four aspects were chosen on this same set. With all aspects in, PCB drops to 0.388, below the best single aspect and slightly below plain averaging.

PCB is the best choice among the four-way merges, but it does not make aggregation robust to adding aspects. Aspect selection is doing a lot of the work. Vector overlap is also the theme of [the study of personality steering vectors](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu), where forcing directions apart did not stop them from affecting each other.

One labelling issue: Table 4 lists a "Global Steering" baseline at 0.055, but the appendix gives that number to "Neutral (No Aspect)". The real Global Steering baseline scores 0.552 with Llama on the Reddit test set, so do not quote 0.055 as what single-direction steering achieves.

## Technique 5: choosing the strength for each input

**The problem.** The same $\alpha$ under-steers one input and wrecks another.

**Intuition.** Turn the dial up until the output starts to break, then back off. Do this per input.

![Figure 4 from Tran et al. (2026): StyleCAV and SBERT meaning preservation against a fixed steering coefficient, with green stars marking the adaptive search](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-fig3.webp)

**Mechanism, part one: hard rejection.** An output is thrown out if it loops (a suffix repeats), or if it hits the length limit with end-of-sequence still unlikely. The appendix thresholds are $P(\text{EOS})$ below 0.1 at truncation, a suffix repeat ratio above 1.0, or a collapse penalty above 5.0.

**Part two: a score.** For outputs that survive:

$$
P_{\text{collapse}} = \lambda_1 \text{CE}(P_b, P_\alpha) + \lambda_2 D_{\text{KL}}(P_b \,\Vert\, P_\alpha) - \lambda_3 H(P_\alpha)
$$

$$
J(\alpha) = \frac{\alpha \cdot |y_\alpha|}{1 + P_{\text{collapse}}}
$$

Here $P_b$ and $P_\alpha$ are the output distributions of the unsteered and steered model, CE is cross-entropy, $D_{\text{KL}}$ is the Kullback-Leibler divergence, $H$ is entropy, the $\lambda_i$ are weights, and $\lvert y_\alpha \rvert$ is the output length. Rejected outputs get $J = -\infty$. So the score likes strong steering and longer text, and discounts outputs that drift far from the base model.

**Part three: the search.** A binary search on one sample finds a base coefficient inside $[0, 1]$ to within 0.01. Each later input starts from the running mean of earlier choices, steps by 0.05 upward while valid (or downward until valid), then runs a golden-section refinement around the last step.

![Illustrative search run on a number line: start at the shared anchor 0.50, step up to 0.55 and 0.60, hit a rejected output at 0.65, then refine between 0.55 and 0.65](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-2.webp)

**Why it helps.** On the development set the search reaches StyleCAV 0.480 with SBERT 0.694, in 11.73 seconds against 15.56 for plain binary search, about 25% faster (author-computed from Table 8: 24.6%).

| Setting | StyleCAV | SBERT | MIS |
| --- | --- | --- | --- |
| Fixed $\alpha$ = 0.3 | 0.170 | 0.910 | 0.901 |
| Fixed $\alpha$ = 0.5 | 0.409 | 0.761 | 0.704 |
| Fixed $\alpha$ = 0.7 | 0.344 | 0.600 | 0.560 |
| Binary search | 0.459 | 0.639 | 0.606 |
| Hybrid search | 0.480 | 0.694 | 0.643 |

The search gets more style than any fixed value. The prose says it "matches the StyleCAV peak (0.48)", but the best fixed setting in Table 8 is 0.409, so it exceeds the fixed peak. It does not dominate every fixed setting either: $\alpha$ = 0.5 keeps more meaning (0.761 against 0.694), at lower style.

**When it fails.** The penalty catches only the degeneration it was built to detect; fluent text that quietly changes the meaning passes. I also found no values for $\lambda_1$, $\lambda_2$ and $\lambda_3$ in the paper.

## Results: three benchmarks

The benchmarks are Reddit (MUD, 3,600 evaluation pairs), tweets (LaMP, 1,496) and long-form writing (LongLaMP, a sample of 100). Style is scored by three authorship embedding models (LUAR, StyleCAV, StyleDistance), meaning by SBERT similarity to the source, and copying by ROUGE-L overlap with the exemplar. Here is a slice for Qwen3-4B (TinyStyler is its own model).

| Benchmark | Method | StyleCAV | SBERT | ROUGE-L | Length ratio |
| --- | --- | --- | --- | --- | --- |
| Reddit | Aspect Prompt | 0.478 | 0.662 | 0.113 | 17.30 |
| Reddit | Global Steering | 0.655 | 0.770 | 0.045 | 1.58 |
| Reddit | TinyStyler | 0.788 | 0.735 | 0.068 | 4.40 |
| Reddit | A3S | 0.678 | 0.821 | 0.044 | 1.26 |
| Tweets | Global Steering | 0.737 | 0.707 | 0.052 | 1.20 |
| Tweets | TinyStyler | 0.811 | 0.746 | 0.095 | 2.33 |
| Tweets | A3S | 0.756 | 0.748 | 0.050 | 1.16 |
| Long-form | Global Steering | 0.701 | 0.836 | 0.103 | 0.97 |
| Long-form | TinyStyler | 0.714 | 0.703 | 0.083 | 0.32 |
| Long-form | A3S | 0.715 | 0.863 | 0.103 | 1.00 |

Against description prompts, steering wins clearly on style and keeps output near the source length. Against a single direction, the margin is real but sometimes tiny (0.742 against 0.740 on tweet LUAR). Against TinyStyler, A3S trails on StyleCAV on both short-form sets, but TinyStyler was trained with that family of embeddings and writes much longer outputs.

With the Llama backbone the picture is weaker: SBERT on tweets is 0.551 against TinyStyler's 0.746.

### The preference study

The authors therefore ask which of two rewrites sounds more like the target.

![Figure 2 from Tran et al. (2026): share of non-tie preferences for A3S against TinyStyler, from human annotators on Reddit and a GPT-4.1 judge on three benchmarks](/imgs/blogs/can-activation-steering-capture-multidimensional-authorship-style-fig5.webp)

Human annotators chose A3S 114 times and TinyStyler 71 times, with 25 ties, over 70 items with three judgments each. That is 61.6% of non-tie judgments, with a 95% item-level interval of 53.3% to 69.7%. The GPT-4.1 judge, on the full set, preferred A3S 71.2% of the time on Reddit, 80.8% on tweets and 93.9% on long-form.

Two details temper this. The 70 human-study items were the shortest ones by combined text length, so they are not a random draw. And the human study covers Reddit only; the large out-of-domain margins rest on the model judge.

### The control: a one-dimensional style

On formality transfer (GYAFC), a single-attribute target, TinyStyler leads the style metrics and GPT-4.1 splits about evenly (50% A3S, 45% TinyStyler). That matches the prediction that aspects matter less when style is one thing.

## What it costs

A3S is training-free, not free. Table 13 counts calls and tokens on the Reddit development set with Qwen.

| Method | Calls | Prompt tokens | Output tokens | StyleCAV | SBERT |
| --- | --- | --- | --- | --- | --- |
| Aspect Prompt | 3.0 | 7,306 | 1,791 | 0.516 | 0.730 |
| Global Steering, search | 11.5 | 57,006 | 11,351 | 0.712 | 0.801 |
| A3S, fixed 0.5 | 17.0 | 348,014 | 56,946 | 0.704 | 0.819 |
| A3S, search | 23.4 | 348,434 | 57,300 | 0.756 | 0.848 |

A3S uses about six times the prompt tokens of single-direction steering with search (author-computed: 6.1), mostly to build the 16 rewrites per author, which can be cached. Giving Global Steering the same search already reaches 0.712, so part of the full method's lead comes from the search rather than the aspects. The main text also quotes "210k to 478k tokens" per profile, while the appendix table tops out at 404,812.

## What I would keep, and what I doubt

**Strong.** The activation baselines share backbones with A3S, the authors printed their own unflattering aspect-isolation numbers, the reversed-residual test is a real intervention rather than a cosine plot, and the copying metric exposes why naive "write like this" prompting looks so good.

**Weak or missing.**

- No control for the rewriter. A vector built as exemplar minus neutral machine paraphrase of the same text, compared with the PC1 direction, would show how much of the backbone is "human versus model". Using the exemplars of a different author is another natural control.
- No random-aspect control. Four rewrites from arbitrary or unrelated prompts might also give a useful merge, since each contains the exemplar minus a paraphrase.
- Aspects and merge rule were chosen on a development set whose margins are a few hundredths, with no intervals.
- Development and test scales do not line up. Eq. 9 defines the "Towards" score as $(1 + \cos) / 2$, which cannot be negative, yet the development tables report negative StyleCAV values. The ablations probably use a different score, but the paper does not say.
- English only, two small instruction-tuned models.

**What would change my mind.** If an exemplar-minus-neutral-paraphrase vector, run with the same adaptive search, matched A3S in blind human preference on out-of-domain authors, I would conclude that the aspects add little and that the shared human-versus-rewrite direction plus a well-chosen strength does the work. If instead swapping one author's aspect residuals for another's moved outputs toward the other author, I would accept the residuals as genuinely authorial.

## When to reach for this, and when not to

**Reach for it** when you have one writing sample per user, cannot train per domain, can hook an open-weight model's residual stream, and can pay the profile cost once. **Skip it** with API-only access, single-attribute targets such as formality, or tight latency budgets.

Try one contrastive vector with per-input strength search first, and add aspects only if a preference test shows the gap. Related reading: [the geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering) and [fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more).

## References

- Hieu Tran, Calvin Bao, Marine Carpuat. [Can Activation Steering Capture Multidimensional Authorship Style?](https://aclanthology.org/2026.emnlp-main.2669/) EMNLP 2026.
- Guodong Du et al. Parameter Competition Balancing for Model Merging. NeurIPS 2024 (the merge rule A3S adapts).
- Zachary Horvitz et al. TinyStyler: Efficient Few-Shot Text Style Transfer with Authorship Embeddings. Findings of EMNLP 2024 (the trained baseline).
- Jinghao Zhang et al. Personalized Text Generation with Contrastive Activation Steering. ACL 2025 (the single global direction baseline).
- [Do Personality Traits Interfere?](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu), [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering) and [Fine-Grained Activation Steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more).
