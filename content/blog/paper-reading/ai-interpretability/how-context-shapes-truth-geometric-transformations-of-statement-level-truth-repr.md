---
title: "How Context Shapes Truth: Context Turns and Stretches the Truth Vector Inside an LLM"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "What happens to an LLM's internal true-minus-false direction when you paste a context passage in front of a claim: a three-phase angle curve across layers, a wider true/false gap, and a split where larger models turn the vector while smaller ones stretch it."
tags: ["paper-reading", "truth-direction", "truth-vector", "representation-geometry", "residual-stream", "context-utilization", "retrieval-augmented-generation", "activation-steering", "mechanistic-interpretability", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "How Context Shapes Truth: Geometric Transformations of Statement-level Truth Representations in LLMs"
  authors: "Shivam Adarsh, Maria Maistro, Christina Lioma"
  venue: "ACL 2026 (long)"
  url: "https://aclanthology.org/2026.acl-long.1695/"
---

> [!tldr]
> **The claim.** For each statement, take the residual-stream activation the model uses when it is told to answer "true" and subtract the one it uses when told to answer "false". That difference is a per-statement *truth vector*. Adding a context passage changes this vector in two measurable ways: it **turns** (an angle θ) and it **stretches** (a length ratio).
> **Why it matters.** Retrieval-augmented generation pastes context in front of claims all day. If context leaves a geometric fingerprint on how truth is represented, that fingerprint could flag retrieved documents the model is ignoring or fighting.
> **Most surprising result.** Across four models (3B to 12B) the angle follows the same three-phase curve: nearly orthogonal early, converging to roughly 40° in the middle layers, then flat or climbing again. And the way models react to *relevant* versus *random* context splits by size: LLaMA-8B and Mistral-12B mostly turn the vector, Qwen-4B and SmolLM-3B mostly stretch it.
> **Where it fails.** The truth vector is a single difference of two activations per statement, the relevance comparison uses the final layer only, and the "smaller models have fewer dimensions" explanation is untested against model family. The geometric changes also correlate only weakly with what the model actually outputs.

Most probing work on truth asks a static question: is there a direction in activation space that separates true statements from false ones? The answer since Marks and Tegmark's "Geometry of Truth" has been yes, usually a single linear direction, sometimes a small subspace. This paper from the University of Copenhagen asks the dynamic version. When you put a supporting or contradicting passage next to a claim, what does that direction *do*?

The question is practical. Every retrieval-augmented system is an experiment in pasting context in front of a claim and hoping the model integrates it. If integrating context has a recognizable geometric signature, you get a diagnostic that does not depend on reading the output. If context the model fights has a different signature, you get a conflict detector for free.

## The setup: four prompts per statement

The authors build a forced-continuation task. Each statement (for example, "Lough Foyle is a territory of United Kingdom") becomes four prompts: the model is told to continue as if it had selected "Yes" or "No", either with no context or with a passage attached (here, a paragraph explaining that Lough Foyle is disputed between Ireland and the UK). The instruction forces the first generated token to be ")" in every case, so the first-token position is comparable across all four.

![Figure 1 from Adarsh, Maistro and Lioma (2026): for each statement the model sees four prompts (Yes or No, with or without context); activations at the first generated token are labelled true or false using ground truth, and the with-context and no-context truth vectors are compared by angle and length ratio](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-fig1.webp)

The ground-truth label decides which continuation is the "true" one. The order of the two options is randomized to remove position bias. If the statement is false, the "No" continuation is labelled true.

Two filtering details matter later. First, only statements where the model follows the instruction on all four prompts survive. Second, activations come from the last prompt token, the position that produces the first output token, because under causal attention it has seen the entire input and nothing the model generated after.

The datasets span very different context types:

| Dataset | Statements | Mean context length (words) | Readability (Flesch) | Context type |
| --- | --- | --- | --- | --- |
| DRUID Borderlines | 982 | 153.9 | 41.3 | geographic fact-check |
| DRUID Politifact | 907 | 114.6 | 47.7 | political fact-check |
| DRUID ScienceFeedback | 618 | 128.5 | 39.6 | science fact-check |
| MF2 | 1736 | 457.9 | 57.2 | movie synopsis |
| LegalBench CL-Bill | 500 | 185.3 | 6.9 | legal bill text |
| LegalBench CL-Company | 500 | 657.5 | 10.7 | company description |
| ConflictQA-Counter | 1244 | 82.4 | 46.0 | contradicts parametric memory |
| ConflictQA-Parametric | 1244 | 50.8 | 53.9 | agrees with parametric memory |

The four models are LLaMA-3.1-8B-Instruct, Mistral-Nemo-12B-Instruct, Qwen3-4B-Instruct and SmolLM3-3B, run with greedy decoding on roughly 500 GPU hours of A100 and H100 time.

## Technique 1: the per-statement truth vector

**The problem.** Probing papers usually find one truth direction for a whole dataset by averaging over many statements. To ask how *context* changes truth, you need something you can compute twice for the *same* statement, once with and once without the passage.

**The analogy.** Think of two photographs of the same person, one smiling and one frowning. Subtract them pixel by pixel and the background, lighting and face shape cancel. What remains is the expression change. The truth vector subtracts two activations that share the statement, the prompt template and the position, so what remains is mostly "true continuation versus false continuation".

**The mechanism.** For statement $k$ at layer $l$, let $a^{(l)}_{k,\text{True}}$ be the residual-stream activation (after the MLP) at the final prompt token when the model is told to give the true answer, and $a^{(l)}_{k,\text{False}}$ the same for the false answer. Both are vectors in $\mathbb{R}^d$, where $d$ is the model width: 2048 for SmolLM3, 2560 for Qwen3-4B, 4096 for LLaMA-8B, 5120 for Mistral-12B.

$$
v^{(l)}_{k,nc} = a^{(l)}_{k,\text{True},nc} - a^{(l)}_{k,\text{False},nc}, \qquad v^{(l)}_{k,c} = a^{(l)}_{k,\text{True},c} - a^{(l)}_{k,\text{False},c}
$$

Here the subscript $nc$ means no context and $c$ means with context. Each vector lives in $\mathbb{R}^d$ and there is one per statement per layer per condition.

**Worked micro-example.** Pretend $d$ is 2. Without context, the false activation sits at $(1, 1)$ and the true one at $(4, 1)$, so the no-context truth vector is $(3, 0)$. With context, false is at $(1, 2.5)$ and true at $(4, 4.23)$, so the with-context truth vector is $(3, 1.73)$. Same statement, two arrows; the next section measures how they differ.

**When it fails.** A single difference of two activations is noisy. Anything that differs between the two prompts besides truth, such as the literal tokens "Yes" versus "No" in the selected-choice field, also lands in the vector. The paper partly defends against this with the randomized choice order and with probes (more below), but the vector is "true continuation minus false continuation", which mixes truth with answer identity.

## Technique 2: angle and relative magnitude

**The problem.** Two vectors can differ in two independent ways: where they point and how long they are. A single similarity score would blur those.

**The mechanism.** The paper keeps them apart. The directional change is the angle between the two truth vectors:

$$
\theta^{(l)}_k = \arccos\!\left(\frac{v^{(l)}_{k,c} \cdot v^{(l)}_{k,nc}}{\lVert v^{(l)}_{k,c}\rVert \, \lVert v^{(l)}_{k,nc}\rVert}\right), \qquad \theta^{(l)}_D = \frac{1}{|N_k|}\sum_k \theta^{(l)}_k
$$

where $\lVert\cdot\rVert$ is the Euclidean norm and $|N_k|$ is the number of statements in dataset $D$. A θ near 0° means context left the truth direction alone; near 90° means the two truth vectors share nothing.

The relative magnitude is the length ratio, averaged the same way:

$$
rm^{(l)}_{k} = \frac{\lVert v^{(l)}_{k,c}\rVert_2}{\lVert v^{(l)}_{k,nc}\rVert_2}, \qquad rm^{(l)}_D = \frac{1}{|N_k|}\sum_k rm^{(l)}_k
$$

The length of the truth vector is the distance between the true and false points, so a ratio above 1 means context *widened* the gap between true and false representations and below 1 means it compressed it.

![A 2D sketch of the worked example: points A (false, no context) and B (true, no context) give a truth vector of length 3.0; points C and D (with context) give a truth vector of length 3.46; a dashed copy of the with-context arrow shows a 30 degree angle, and the length ratio is about 1.15](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-1.webp)

**Worked micro-example.** With the toy vectors $(3, 0)$ and $(3, 1.73)$: the dot product is ${9}$, the lengths are ${3}$ and about ${3.46}$, so the cosine is about ${0.866}$ and θ is 30°. The relative magnitude is about ${3.46}/{3} \approx 1.15$. Context turned the truth arrow by a third of a right angle and stretched it by 15%.

**When it fails.** Averaging angles per statement hides whether all statements turn by 40° or half turn by 0° and half by 80°. Error bars in Appendix Figures 11 and 12 are tight, which helps, but they are standard errors of the mean over hundreds of statements, not spreads.

## Finding 1: a three-phase angle curve

Plot θ layer by layer and every model traces the same shape. Early layers sit near 90°: the with-context and no-context truth vectors are close to orthogonal. Then θ drops sharply to a minimum, and afterwards it either stays flat or climbs again.

![Figure 4 from Adarsh, Maistro and Lioma (2026): average angle in degrees between the with-context and no-context truth vectors across layers, one panel per model, one line per dataset; red lines mark the phase boundaries](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-fig2.webp)

The timing differs by model. LLaMA and Mistral start falling around layer 9 and bottom out near layer 15. Qwen and SmolLM keep a long flat early phase until layers 14 to 16 and reach their minima at layers 20 to 25. Reading the plot, minima land around 38 to 46° and early layers sit around 80 to 95°.

Two dataset patterns stand out in phase 3. ConflictQA-Counter (context that contradicts what the model memorized) and Politifact show θ rising again in later layers for LLaMA, Mistral and Qwen. And Counter's θ sits above Parametric's throughout. The authors read this as conflicting context keeping two pathways, memory and context, in competition through the late layers, while agreeing context lets them reinforce one direction.

How meaningful is "near orthogonal"? The figure below puts the measured angles on a dial next to a reference point I computed myself.

![A number line of angles from 0 to 180 degrees: a narrow spike at 90 degrees where two random directions in 4096 dimensions land, a band from about 80 to 95 degrees for early layers, a band from about 38 to 46 degrees for the middle-layer minimum, and an arrow showing later layers staying flat or climbing for conflicting context](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-4.webp)

For two random isotropic directions in $d$ dimensions, the angle concentrates around 90° with a spread of about 57.3 degrees divided by $\sqrt{d}$. That is roughly 0.9° at width 4096 and 1.3° at width 2048 (author-computed). An early-layer average of 82° is therefore far from "random": it corresponds to a cosine of about 0.14. Real activations are anisotropic, so random-direction math is only a rough yardstick, but it does say the early-layer vectors are not unrelated; they are weakly aligned.

The middle-layer minimum is the striking part. A θ of about 40° means a cosine near 0.77, so context and no-context truth vectors substantially agree where probes say truth is most decodable. The authors confirm the latter: logistic-regression and linear-SVM probes peak in middle layers too. θ never reaches zero, so the model keeps a context-specific component even at its most aligned.

## Finding 2: context widens the true/false gap

The relative magnitude curves are noisier, but they share a shape: variability early, a peak in the middle layers, then a decline that usually stays above 1.

![Figure 5 from Adarsh, Maistro and Lioma (2026): average relative magnitude of the truth vector with context over without context, across layers, one panel per model and one line per dataset; values above 1 mean context widened the true/false gap](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-fig4.webp)

LLaMA spikes around layers 15 to 20, Mistral around 10 to 15, Qwen near layer 22 and SmolLM around 17 to 19. The paper says middle-layer spikes "almost always exceed 1", which lines up with the angle result: the middle layers are where truth vectors agree most *and* where the gap is widest.

At the final layer, the headline numbers are in Table 2.

![Table 2 from Adarsh, Maistro and Lioma (2026): final-layer relative magnitude per dataset and model; an asterisk marks p below 0.05 under a Wilcoxon signed-rank test](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-fig3.webp)

The abstract says context "generally increases" the separation. The table supports that for LLaMA, where all eight values are at least 1.01 and seven are significant, peaking at 1.34 on ConflictQA-Parametric. It is weaker elsewhere. Counting stars, 20 of the 32 model-dataset cells are significantly above 1 (author-computed): 7 for LLaMA, 3 for Mistral, 5 for Qwen and 5 for SmolLM. Mistral has two cells clearly below 1 (Politifact 0.85, ScienceFeedback 0.87), neither starred.

So "generally" is fair as a description of direction, not of strength. The paper itself concedes the results "are mixed for other models". It also checks whether θ or the ratio predicts the change in output probability for the true and false tokens, and finds only weak and inconsistent correlations. The geometry moves; the output does not move in lockstep with it.

## Technique 3: separating relevance from mere extra text

**The problem.** Any context changes activations. A few hundred extra tokens shift the residual stream whether or not they say anything about the claim. To claim the model is responding to *relevant* context, you need a control that has the same bulk but no relevance.

**The mechanism.** The authors generate five random contexts per statement, in decreasing order of nonsense:

- **Char**: random letter strings shaped like words.
- **Word**: random dictionary words from the NLTK corpus in random order.
- **Salad**: grammatical but meaningless sentences filled from part-of-speech templates.
- **Wiki**: a real but unrelated Wikipedia paragraph.
- **Shuffle**: a real context from the same dataset, attached to the wrong statement.

The first four are length-matched to the original context word for word; Shuffle keeps the dataset's length distribution by construction. For each model, dataset and random type, they compute θ and the relative magnitude at the final layer under relevant and random context, and test the paired difference with a Wilcoxon signed-rank test.

**Worked micro-example.** Take LLaMA on Politifact. Relevant context turns the truth vector about 11.8° *more* than random characters do, and about 13.5° more than a shuffled context does, both significant. That is Table 3. On the magnitude side, Table 4 shows relevant context widening the gap by 0.10 more than random characters (a ratio difference, not a percentage).

**When it fails.** The comparison uses the final layer only, which the limitations section admits. The final layer is also where the angle curve is flat or noisy for several datasets, so the relevance test samples the least structured part of the phase picture. Running the same test at the middle-layer minimum would have been the natural check.

## Finding 3: larger models turn, smaller models stretch

Here is the pattern that gives the paper its most interesting claim. For LLaMA and Mistral, relevant context produces significantly larger θ than random context on Borderlines, Politifact, ScienceFeedback, MF2 and ConflictQA-Counter. For Qwen and SmolLM, θ differences are often negative or not significant, but the magnitude differences are positive almost everywhere.

![Two side-by-side panels: in the larger models (LLaMA 8B, Mistral 12B) the with-context truth arrow has the same length as the no-context arrow but is rotated; in the smaller models (Qwen 4B, SmolLM 3B) it points the same way but is longer](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-2.webp)

The paper's Table 5 labels each of the 160 cells (4 models, 8 datasets, 5 random types) as "Both", "Theta" only, "Mag" only, or "None". I counted them per model.

![A stacked bar chart of the 40 relevant-versus-random comparisons per model: LLaMA 24 angle-involved, 12 magnitude-only, 4 neither; Mistral 27, 11, 2; Qwen 4, 26, 10; SmolLM 7, 32, 1](/imgs/blogs/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr-3.webp)

The split is sharp. In LLaMA and Mistral, 24 and 27 of 40 comparisons involve a significant angle difference. In Qwen and SmolLM it is 4 and 7, while magnitude-only cells dominate with 26 and 32 (all counts author-computed from Table 5). SmolLM in particular shows a positive magnitude difference in almost every cell even where its θ difference is negative.

The authors' explanation is capacity. LLaMA and Mistral have 4096 and 5120 dimensions, enough room to put different contexts on distinct directions; SmolLM and Qwen have 2048 and 2560, where directional interference may make scaling the cheaper encoding. They connect this to angular-steering work reporting that smaller models are more fragile under steering, and suggest magnitude-focused steering for small models.

That is a hypothesis, and the paper treats it as one. It is also confounded: the "large" pair and the "small" pair differ in family, training data, post-training recipe and layer count, not only width. Four models give one comparison of two against two.

## The two outlier datasets

**ConflictQA-Counter** is the one dataset where every model shows both effects. Relevant counter-memory context beats random context on θ and magnitude in nearly all cells, with the largest angle gaps in the paper (22.38° for LLaMA against random characters). ConflictQA-Parametric, where the context agrees with memory, shows small and often negative angle differences even for the larger models. The authors link this to the confirmation-bias finding of Xie et al.: aligned context reinforces the existing direction rather than turning it.

**LegalBench Corporate Lobbying** is the one where relevance barely registers. Its readability scores are 6.9 and 10.7 against 40 to 57 for everything else, and the θ comparison often favours random text. The suggested reading is that dense legal prose is hard enough that the model cannot extract a signal that distinguishes it from noise. An alternative the paper does not rule out: these were reframed from a relevance-classification task, and the "context" is a company description or bill summary rather than evidence for or against the claim.

## The causal check: steering along the truth vectors

Correlational geometry is cheap; the question is whether the vectors matter to the model. Appendix A.9 trains mass-mean probes (mean true activation minus mean false activation) on 80% of statements, normalizes that direction, and adds it at varying strength on the held-out 20%.

| Model | Label flips without context | Label flips with context | Best layer range |
| --- | --- | --- | --- |
| LLaMA-8B | 100% on 7 of 8 datasets (Politifact 71.43%) | 100% on all 8 | 12 to 15 |
| Mistral-12B | 98.24% to 100% | 100% on all 8 | 12 to 15 |
| SmolLM-3B | 100% on all 8 | 100% on all 8 | 18 to 19 |
| Qwen-4B | 44.59% to 100% | 11.43% to 100% | 12 to 16 |

For three of four models, steering flips the answer almost every time, and the best layers fall inside phase 2, the convergence phase. Qwen is the exception, especially with context: on ConflictQA-Counter only 11.43% of answers flip. Mistral and Qwen also need stronger pushes (strength 25 to 50) than LLaMA and SmolLM (5 to 15).

This is evidence that the direction found by averaging is causally used. It is weaker evidence for the per-statement vectors the main analysis studies, which were never steered directly.

## What's load-bearing in the setup

Three choices carry most of the weight and might not transfer.

1. **The forced-continuation framing.** The model is told which answer to give. The truth vector therefore measures "the model is about to assert the true answer" minus "the model is about to assert the false answer". In a free-generation RAG system nobody tells the model which answer to give, so the geometry may look different.
2. **The survivor filter.** Only statements where the model follows instructions on all four prompts are kept. With context, instruction-following drops sharply in places: LLaMA on ConflictQA-Parametric goes from 68.89% to 40.76%, and Qwen on ScienceFeedback from 93.29% to 53.88%. The statements that survive may be the easy ones.

## Critique

**What's strong.** The measurement is clean and interpretable: two numbers per statement per layer, each with a plain meaning. The random-context ladder is a genuinely good control, and the length matching removes the most obvious confound. Bonferroni-corrected tables are reported, and the authors note honestly that the small models' θ comparisons lose significance under correction. The steering appendix closes the loop on causality at least for the averaged direction.

**What's weak.**

- The per-statement vector mixes truth with answer identity ("Yes" versus "No" in the prompt). Randomizing option order removes position bias, not the identity of the selected letter or word. A control where the selected choice is held fixed and only the ground truth varies is missing.
- The size story rests on two models per group with different families. A within-family scaling sweep (for example, Qwen3 at several sizes) would test the dimensionality hypothesis directly.
- Geometry and behaviour are weakly coupled. If θ and the ratio barely track output probability, using them as a RAG diagnostic needs a demonstration that they predict *something* downstream, such as when the model ignores context.

**Small inconsistencies worth noting.** The Figure 1 caption writes the magnitude ratio with squared norms, while Equation 6 and Table 2 use the plain L2 norm ratio; the equations appear to be the intended definition. A few values differ in the last digit between the main tables and their Bonferroni versions (LLaMA Politifact "Word" is 13.88 in Table 3 and 13.87 in Table 7; Qwen Politifact "Salad" is −0.84 versus −0.83), which looks like rounding. The text says relative magnitudes "generally remain above 1" in the final layer, which holds for LLaMA but only for 3 of 8 significant cells in Mistral.

**What would change my mind.** If a within-family size sweep showed the turn-versus-stretch split tracking training recipe rather than width, the capacity explanation would fall. If holding the selected answer fixed while flipping ground truth erased most of the middle-layer convergence, the "truth vector" would turn out to be mostly an "answer vector". And if layer-wise θ predicted, on held-out data, whether a model's final answer followed the context, I would take the RAG-diagnostic proposal seriously rather than as a speculation.

## Where this fits

The result sits naturally next to work on why linear truth directions exist at all, such as [Emergence of Linear Truth Encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models), which explains how a truth direction forms during training. This paper takes that direction as given and watches it move under context. It also connects to [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), which asks whether a prompt acts like a simple map on the residual stream; here the "prompt" is a passage and the map turns and stretches a specific direction.

The capacity hypothesis echoes [Do Personality Traits Interfere?](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu), where nominally separate directions still interfere because the space is crowded. If that crowding is worse in narrower models, magnitude becomes the less contested channel, which is exactly the pattern Qwen and SmolLM show.

The practical proposals are worth stating plainly, with the caveat that the paper does not test them. A retrieved document that fails to produce middle-layer convergence might be one the model is not integrating. Abnormally high θ in late layers, as on ConflictQA-Counter, might mark a conflict between context and memory. For small models, watch the magnitude ratio rather than the angle.

## References

- Shivam Adarsh, Maria Maistro, Christina Lioma. "How Context Shapes Truth: Geometric Transformations of Statement-level Truth Representations in LLMs." ACL 2026 (long). [aclanthology.org/2026.acl-long.1695](https://aclanthology.org/2026.acl-long.1695/) ([PDF](https://aclanthology.org/2026.acl-long.1695.pdf)). This post was written from the ACL Anthology version.
- Samuel Marks and Max Tegmark. "The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets." COLM 2024.
- Jian Xie et al. "Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts." ICLR 2024.
- Nina Rimsky et al. "Steering Llama 2 via Contrastive Activation Addition." ACL 2024.
- Related posts on this site: [Emergence of Linear Truth Encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models), [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), [Do Personality Traits Interfere?](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).
