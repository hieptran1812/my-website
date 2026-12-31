---
title: "Is Grokking Worthwhile? What a Generalization Circuit Transfers, and What It Does Not"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A logit-lens study of weight-shared transformers on two-hop reasoning shows that data coverage can replace the long grokking wait, and that the learned circuit barely transfers to new second-hop facts."
tags: ["paper-reading", "interpretability", "grokking", "multi-hop-reasoning", "logit-lens", "circuits", "parameter-sharing", "generalization", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Is Grokking Worthwhile? Functional Analysis and Transferability of Generalization Circuits in Transformers"
  authors: "Kaiyu He, Mian Zhang, Peilin Wu, Xinya Du, Zhiyu Chen"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.1697/"
---

> [!tldr]
> - **The question.** A transformer that "groks" two-hop reasoning spends a long stretch of training past perfect training accuracy. Is the result better than what you get by simply feeding it the missing combinations?
> - **The claim.** On a synthetic fact graph, a weight-shared transformer trained with full augmentation reaches the same logit-lens reasoning path as a naturally grokked one, in far fewer steps.
> - **The surprise.** One augmentation regime scores high on unseen compositions while the bridge entity is mostly unreadable inside the model. The authors call it "fake grokking".
> - **The limit.** After finetuning on new facts, no regime reliably answers a question whose *second* hop uses a new fact.
> - **My read.** The transfer result is the strongest one. The mechanistic claims rest on a single readout, the logit lens, with no causal test.

This is a reading of the ACL 2026 Findings version of the paper (pages 33993 to 34001, nine pages with appendix). Every number that comes from a plot is read off the figure by eye, because the paper has no results table. Numbers I computed myself are labeled author-computed.

## The problem: knowing two facts is not the same as chaining them

Suppose a model has stored two facts. Barack's wife is Michelle. Michelle was born in 1964. Ask each one separately and the model answers correctly. Ask "Barack's wife was born in?" and it often fails, although both pieces are in its weights.

This is the two-hop problem, sometimes called the curse of two-hop reasoning. The intermediate answer, Michelle, is the **bridge entity**. The model has to compute it internally and then use it as the input of a second lookup, without writing it down.

Think of a library with two floors of filing cabinets. The clerk on the ground floor can find "wife of Barack". The second question needs the cabinet for "birth year of Michelle". If the upper floor was never stocked with that file, carrying the name upstairs achieves nothing.

![Figure 1 from He et al. (2026): a standard transformer with separate layer weights fails the two-hop query, while a weight-shared transformer resolves the bridge entity and reuses the same parameters](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-fig1.webp)

Figure 1 of the paper is the authors' version of that picture. On the left, four layers each have their own parameters. The bridge entity comes out after the second layer, and the upper layers do not hold the second fact. On the right, the same two-layer block runs twice, so whatever the first pass can look up, the second pass can look up too.

In symbols, a standard stack of depth four computes

$$
h_4 = f_{\phi_4}\big(f_{\phi_3}\big(f_{\phi_2}\big(f_{\phi_1}(h_0)\big)\big)\big),
$$

while the shared model in the figure computes

$$
h_4 = f_{\theta_2}\big(f_{\theta_1}\big(f_{\theta_2}\big(f_{\theta_1}(h_0)\big)\big)\big).
$$

Here $h_0$ is the embedded query, $h_\ell$ is the hidden state after layer $\ell$, $f$ is one transformer layer, and $\phi_i$ and $\theta_i$ are the weights of a layer. The only difference is that the second equation has two distinct sets of weights instead of four. For more on that architecture family, see [looped transformers and depth without parameters](/blog/machine-learning/large-language-model/looped-transformers-depth-without-parameters) and [a mechanistic study of looped transformers on permutations](/blog/paper-reading/ai-interpretability/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation).

The paper uses the parameter-shared design credited to Jolicoeur-Martineau (2025) and builds on Wang et al. (2024), who showed that transformers can grok implicit reasoning.

## What grokking means here

**Grokking** is late generalization. Training accuracy saturates early, test accuracy stays low for a long time, and then test accuracy climbs even though the training loss had little left to say. Power et al. first described it in 2022 on small algorithmic datasets.

In the two-hop setting, the late climb has been tied to a specific internal route. The model learns to produce the bridge entity in its middle layers and then look up the answer from it. The paper calls that route the **Generalization Circuit**.

The authors ask two practical questions. Is a grokked model better than a model that reached the same accuracy some other way? And does the circuit carry over to facts learned later? If the answers are no, the long training run buys less than it appears to.

## The testbed: a synthetic fact graph

The data is a knowledge graph built so that nothing can be guessed. There are ${2}{,}000$ entities and 200 relations. Each entity is the subject of 20 relations, which gives ${40}{,}000$ atomic facts.

- An **atomic query** asks for one fact, such as `<Barack> <wife>`.
- A **compositional query** asks for two chained facts, such as `<Barack> <wife> <born in>`.
- The atomic facts are split into **in-distribution (ID)**, 95 percent or ${38}{,}000$ facts, and **out-of-distribution (OOD)**, 5 percent or ${2}{,}000$ facts.

The composition rule is stated in the appendix as

$$
(h, r_1, b) \wedge (b, r_2, t) \;\Rightarrow\; (h, r_1, r_2, t),
$$

where $h$ is the head entity, $r_1$ the first relation, $b$ the bridge entity, $r_2$ the second relation and $t$ the tail entity. The model receives $(h, r_1, r_2)$ and must output $t$.

Training contains every atomic fact, including the OOD ones, but compositions built only from ID facts. The test is compositions built from OOD facts. A model that scores well must have combined facts it never saw combined.

![Two by two grid of first-hop and second-hop fact splits, showing which training regimes see each combination and that the OOD plus OOD cell is only ever tested](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-1.webp)

The grid is worth keeping in mind for the rest of the post. The augmentations add training queries in the two mixed cells. They never add a query from the OOD plus OOD cell.

### The one dial that controls everything: the ratio

The authors fix the ratio of inferred (composed) ID training examples to ID atomic facts:

$$
\phi = \frac{|\text{train inferred}_{ID}|}{|\text{atomic}_{ID}|} = 18.0.
$$

A higher ratio makes memorizing compositions more expensive than computing them, which pushes the model toward the circuit. This is the circuit-efficiency argument of Varma et al. (2023).

It helps to see how large 18 is. This part is author-computed, under the assumption of uniform random construction. Each ID fact ends at a bridge entity that heads 20 facts, about 19 of them ID. So there are roughly $38{,}000 \times 19 = 722{,}000$ possible ID compositions. The setting $\phi = 18$ asks for $684{,}000$, which is about 95 percent of them.

In other words, training on ID compositions is close to exhaustive. That matters when we read the results. The model is not learning from a thin sample of ID combinations.

### The three augmentation regimes

To test whether grokking is needed, the authors add compositions that contain exactly one OOD fact.

| Regime | Added training queries | What it gives the model |
| --- | --- | --- |
| Natural grokking | none | OOD facts seen only atomically |
| First Hop Full Aug | OOD fact then ID fact | every test first hop seen in composition |
| Second Hop Full Aug | ID fact then OOD fact | every test second hop seen in composition |
| Both Hop Full Aug | both of the above | OOD facts supervised like ID facts |

"Full" means every OOD fact that appears at that position in the test set gets paired. Figure 4 in the appendix also includes a "Pretrain" control and a "Both Hop Half Aug" row, which I return to below.

## The instrument: reading the bridge with a logit lens

The mechanistic tool is the **logit lens**. The idea is simple. A transformer ends by projecting its final hidden state onto the vocabulary to get a prediction. You can apply the same projection to a hidden state in the middle of the network and ask what the model would say if it stopped there.

Think of opening a draft halfway through a calculation. If the intermediate number is written on the page, you know the person computed it. If it is not, they may have skipped it, or they may have held it in their head.

Written out, with the usual convention (the paper does not print this formula):

$$
p_\ell = \mathrm{softmax}\big(W_U \, \mathrm{LN}(h_\ell)\big),
$$

where $W_U \in \mathbb{R}^{V \times d}$ is the output (unembedding) matrix for a vocabulary of size $V$ and hidden width $d$, $\mathrm{LN}$ is the final layer norm, and $p_\ell$ is a distribution over tokens decoded from layer $\ell$.

The paper then counts a trace as **Bridge found** when the decoded hidden state matches the true bridge entity. In my notation, over a set $Q$ of test queries,

$$
\text{BridgeFound} = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}\Big[\exists\, \ell \in L_{mid} : \arg\max p_\ell(q) = b_q\Big],
$$

where $b_q$ is the true bridge for query $q$, $L_{mid}$ is the set of intermediate layers and $\mathbb{1}$ is one when the condition holds. The paper does not say which token position or which layers it reads, so treat $L_{mid}$ as a placeholder.

A tiny worked case shows what the metric separates. Take four test queries. In three, some middle layer decodes the correct bridge, and in all four the final answer is right. Final accuracy is 4/4, and Bridge found is 3/4.

![Illustrative logit lens readout by depth for a circuit model that surfaces the bridge entity and a shortcut model that reaches the same answer without showing it](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-2.webp)

This grid is illustrative and not data from the paper. Both rows end with the right answer. Only the top row shows the bridge on the way.

## Finding 1: grokked and non-grokked models take the same path

The first experiment tracks Bridge found and OOD composition accuracy over training in all four regimes.

![Figure 2 from He et al. (2026): bridge found, OOD composition accuracy and training accuracy over training steps for natural grokking and three augmentation regimes](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-fig2.webp)

Panel A, natural grokking, has three stages in the authors' reading:

1. Training accuracy saturates at about 0.1M steps.
2. Over roughly the next 0.2M steps, the model starts to recover the correct bridge for OOD queries.
3. It then learns to use that representation to produce the answer, which the text says stabilizes after 1M steps.

The order is the interesting part. The blue Bridge found curve rises well before the red answer curve. The first hop is in place, visibly, while the second hop is still failing.

One detail the text does not mention: in panel A the red curve levels off at around 0.7, not near 1.0, while Bridge found sits near 1.0. So "stabilizes" means a plateau with about three in ten OOD compositions still wrong.

Panel B, augmentation on both hops, reaches near-perfect OOD accuracy within a small fraction of that time, with Bridge found near 1.0 throughout. The authors state that within 0.3M steps every correct OOD prediction comes through a recovered bridge. There are occasional sharp dips, which look like optimizer instabilities.

![Approximate comparison of the four training regimes read from Figure 2, showing steps to level off and the bridge found rate for each](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-3.webp)

The bar view puts the trade-off in one place. The values are my visual estimates, so read them as ordering and rough size, not as measurements. For natural grokking the bar marks where I see the red curve flatten, which is earlier than the point after 1M steps that the authors give.

The authors conclude that the Generalization Circuit is not a new way of reasoning that appears suddenly. The path exists early for ID facts, and grokking is the slow process of wiring sparsely supervised OOD facts into it. With enough compositional data, you can skip the wait and land on a functionally equivalent model.

### How much of "same path" is established

Two caveats apply. First, the abstract says the inference paths are identical *for in-distribution* compositional queries. The plotted curves in Figure 2 are OOD composition accuracy and Bridge found, and training accuracy for ID. I could not find a plot of the bridge rate on ID queries.

Second, "same path" here means both models show the bridge under the logit lens. Two networks can both surface "Michelle" in a middle layer and still differ in which attention heads move it or which layers look it up. A causal comparison would be needed to call the circuits identical.

The data-coverage conclusion is still useful and clean. It says that if you can generate the missing mixed compositions, you do not need to pay for a long post-saturation run. It does not help when you cannot generate them, which is the usual case with real-world knowledge. Note also that First Hop augmentation alone (panel C) is no shortcut: its answer curve climbs slowly, reaching high accuracy only past 1M steps, even though the bridge is readable early.

## Finding 2: accuracy can arrive without the circuit

Panel D is the odd one. Augmenting only the second hop gives a training curve that fits, and an OOD answer curve that climbs to about 0.95. By behavior, this is a successful grok. But Bridge found stays noisy and low, roughly between 0.2 and 0.5.

The authors call this **fake grokking**: the model meets the behavioral definition without forming the intended mechanism. They conclude that grokking and circuit formation are separable. You can have the circuit without grokking (panel B) and grokking without the circuit (panel D).

Notice that the fake-grokked model ends *above* the naturally grokked one on the original OOD test, about 0.95 against 0.7 in my reading. Judged only on the benchmark, it looks like the better model.

### Why I read this result more cautiously

Here is my own argument, not the authors'. The entities and relations are assigned at random. Nothing about $(h, r_1, r_2)$ predicts $t$ except going through the two facts. A model that is right 95 percent of the time on unseen compositions must therefore be computing something that identifies $b$, unless the data leaks a shortcut I cannot see from the paper.

So a low Bridge found rate probably does not mean the bridge is absent. It more likely means the bridge is not stored in a form the output matrix can read at the layers checked. The logit lens only detects representations that already point along output-token directions. A rotated or partially formed code for Michelle would be missed.

The paper's later transfer test shows that the two kinds of model do behave differently, so the distinction is real. What is open is its nature: "no bridge" or "a bridge the lens cannot see".

## Finding 3: the circuit transfers one way only

The most useful experiment asks what a mature model can do with new knowledge. The authors create ${2}{,}000$ new atomic facts using (entity, relation) pairs that were never used, then finetune on:

- ${8}{,}000$ retained original ID atomic facts, to limit forgetting;
- the ${2}{,}000$ new atomic facts;
- all compositions that can be built from the retained old facts.

No training composition contains a new fact. The new facts are taught atomically only, which is exactly the situation a deployed model faces after a knowledge update.

It is worth noticing how thin the composition signal is here (author-computed). Keeping 8,000 of the facts leaves about four per entity, so roughly $8{,}000 \times 4 = 32{,}000$ old-fact compositions, about three per atomic fact in the finetuning set. Pretraining used a ratio of 18.

Three kinds of test question then exist, by which hop uses the new fact:

| Test type | First hop | Second hop |
| --- | --- | --- |
| new then old | new fact | old fact |
| old then new | old fact | new fact |
| new then new | new fact | new fact |

![Figure 3 from He et al. (2026): bridge found, new-fact composition accuracy and new atomic fact accuracy while finetuning on new facts](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-fig3.webp)

In Figure 3, the orange curve is accuracy on the new atomic facts. It reaches 1.0 within a few thousand steps in every panel, so memorizing new facts is easy. The other curves tell the real story.

**Panel A, grokked model, new then old.** Bridge found and composition accuracy both rise to 1.0 along with the atomic facts. A freshly memorized fact works immediately as a first hop.

**Panel C, grokked model, old then new.** Composition accuracy is flat at zero for all ${40}{,}000$ steps, although the atomic fact is perfectly memorized and the bridge comes from an old fact. The model knows the second fact and cannot use it as a second fact.

**Panel B, second-hop augmented model, new then old.** Accuracy creeps up to about 0.35, with Bridge found close behind. This is the fake-grokked model, and its advantage on the original benchmark is gone.

**Panel D, pretraining control, new then old.** Composition accuracy wanders between about 0.2 and 0.45 while Bridge found stays at zero. The paper never defines this control in its text, so I would not lean on it. Still, panel B ending in the same range as panel D is a striking visual.

![Approximate heatmap of new-fact composition accuracy after finetuning for six regimes and three hop orderings, read from Figure 4](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-4.webp)

The heatmap condenses the appendix. Only one column lights up. Regimes with the circuit (natural grokking, both-hop and first-hop augmentation) transfer to new first hops. None of the six transfers to new second hops, where values are zero or close to it.

![Figure 4 from He et al. (2026): finetuning curves for all six pretraining regimes across the three new-fact composition types](/imgs/blogs/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization-fig4.webp)

The full grid adds two things. In the "new then new" column, Bridge found still rises to about 1.0 for the circuit-bearing models, because the first hop works, and the answer stays at zero because the second does not. And the "Both Hop Half Aug" row is noisy and partial, with composition accuracy swinging widely around 0.5 in the first column. The text does not discuss that row.

This also supports the claim in Finding 1 that the fully augmented model transfers like the grokked one: rows A and B of Figure 4 look alike. They succeed together and fail together. In the "old then new" column, row B shows small non-zero values up to around 0.1 where row A is flat at zero.

### The puzzle the paper leaves open

The authors say the second component of the circuit is "less transferable", and that a new second-hop fact needs either another grokking phase or much more finetuning data covering the new compositions.

I find this stranger than the text suggests. The motivation for weight sharing in Figure 1 was that the same parameters serve both hops, so anything stored for the first pass is available to the second. Yet a new fact written by finetuning is usable as hop one and not as hop two.

One possible explanation, which is mine and untested: "same weights" does not mean "same input". The first pass reads an entity from the query. The second pass reads a bridge state produced by the first pass, which may be encoded differently from an input embedding. Atomic finetuning would teach the lookup only from the input form, and compositional training on a fact would be what teaches it from the bridge form. That would predict the observed asymmetry, and it can be tested by patching a bridge state into an atomic query for a new fact.

## So is grokking worthwhile?

The authors' answer is a trade-off between data and compute, and it matches what the curves show.

| Your situation | What the paper suggests | Caveat |
| --- | --- | --- |
| You can generate mixed compositions | augment both hops, stop near saturation | shown only on synthetic facts |
| Compositional data is sparse | keep training until the answer curve rises | several times the steps of augmentation in my reading |
| You augment one side only | check the mechanism, not just accuracy | second-hop only gave weak transfer |
| You will add facts later | expect to retrain with compositions | no regime transferred to new second hops |

For practitioners the last row matters most. A model can memorize an update perfectly and still be unable to reason *through* it in a later position. If you edit or finetune knowledge into a model, evaluate with the new fact at every hop, not only with direct questions. The same concern motivates work on [circuit-aware knowledge editing](/blog/paper-reading/ai-interpretability/cake-circuit-aware-editing-enables-generalizable-knowledge-learners).

## Critique

**What is strong.** The testbed is clean, the split into one-hop-OOD augmentations is a sharp intervention, and testing transfer on new facts is the right question. The negative result in the "old then new" column is large, consistent across regimes, and hard to explain away as noise.

**What is weak.**

- The only interpretability readout is the logit lens. There is no activation patching, probing or ablation, so "circuit" here means "bridge decodable in the middle".
- The paper cites Belrose et al. on the tuned lens for the method, but does not say whether a tuned or plain lens was used. That choice directly affects the fake-grokking result.
- I found no model size, depth, width, optimizer, weight decay or batch size in the nine pages. Weight decay in particular strongly affects grokking. The linked repository may have these, which I did not check.
- There are no seeds or error bars. Figure 2 curves have large spikes, and a single run per regime cannot separate a regime effect from luck.
- Appendix B says models at $\phi = 18$ have been shown to generalize well even before training accuracy saturates. Figure 2 A shows the opposite order here, with training saturating long before OOD accuracy moves.
- The "Pretrain" control and "Half Aug" row appear in figures without a definition in the text.
- Everything is parameter-shared. The authors say so in their limitations: the findings may not carry over to standard transformers.

**What would change my mind.** If a linear probe or activation patching showed that the second-hop-augmented model has no causally used representation of the bridge, I would accept "fake grokking" as a different mechanism and not a lens artifact. And if a standard finetuning schedule with several seeds made any regime answer "old then new" questions from atomic updates alone, I would drop the claim that the second half of the circuit does not transfer.

The next experiment I would run is the patch described above: take the bridge state from a successful "new then old" trace, feed it to the second pass for a new second-hop fact, and see whether the lookup fires.

## References

- Kaiyu He, Mian Zhang, Peilin Wu, Xinya Du, Zhiyu Chen. [Is Grokking Worthwhile? Functional Analysis and Transferability of Generalization Circuits in Transformers](https://aclanthology.org/2026.findings-acl.1697/). Findings of ACL 2026, pages 33993 to 34001.
- Code released by the authors: [github.com/KaiyuHe998/IsGrokkingWorthwhile](https://github.com/KaiyuHe998/IsGrokkingWorthwhile).
- Wang, Yue, Su, Sun (2024). Grokking of implicit reasoning in transformers: a mechanistic journey to the edge of generalization. NeurIPS 2024.
- Power et al. (2022). [Grokking: generalization beyond overfitting on small algorithmic datasets](https://arxiv.org/abs/2201.02177).
- On this site: [looped transformers, depth without parameters](/blog/machine-learning/large-language-model/looped-transformers-depth-without-parameters), [inside the loop](/blog/paper-reading/ai-interpretability/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation), [circuit-aware editing](/blog/paper-reading/ai-interpretability/cake-circuit-aware-editing-enables-generalizable-knowledge-learners).
