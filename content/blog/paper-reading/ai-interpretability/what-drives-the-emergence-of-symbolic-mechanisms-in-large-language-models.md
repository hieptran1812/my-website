---
title: "What Drives the Emergence of Symbolic Mechanisms: Data Diversity, Not Transformer Inductive Biases"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a controlled from-scratch study separates data from architecture as the cause of variable-making attention heads, what the flip-rate evidence shows, and where the strong headline outruns it."
tags: ["paper-reading", "mechanistic-interpretability", "symbolic-mechanisms", "data-diversity", "in-context-learning", "causal-mediation-analysis", "grokking", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "What drives the emergence of symbolic mechanisms in large language models?"
  authors: "Melody Zixuan Li and Taylor Webb"
  venue: "NeurIPS 2026 (arXiv 2611.13270)"
  url: "https://arxiv.org/abs/2611.13270"
---

> [!tldr]
> - **The question.** Large language models develop attention heads that turn concrete tokens into abstract variables. Is that because of how transformers are built, or because of what they are trained on?
> - **The method.** Train small models from scratch on a tiny abstract rule task, vary the data and the architecture separately, and measure how often a role-swapping intervention flips the answer.
> - **The result.** Four kinds of data diversity each push the flip rate from near zero to near 100%. Removing transformer features, or removing attention entirely with a plain MLP, does not.
> - **The most surprising part.** A model can generalise perfectly in distribution and still have a flip rate near 0%.
> - **Where to be careful.** Only the first stage of the circuit is reproduced, the MLP has no heads to inspect, and a smaller transformer behaves differently enough to complicate the word "architecture".

This post reads the arXiv version (2611.13270v1, 9 November 2026) of a NeurIPS 2026 poster. All numbers below come from that PDF unless I label them as author-computed.

## The problem: a circuit with no obvious cause

Give a large model the example `tok13 tok49 tok49`, then `tok6 tok17`, and ask for the next token. A person sees the pattern: first, second, second. So the answer to the query is `tok17`.

The tokens are arbitrary, so memorised word associations cannot help. To solve it, something has to represent "the third item equals the second" without caring which items they are.

Earlier work by [Yang and co-authors](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models) found that pretrained LLMs do this with a three-stage circuit:

| Stage | Head type | What it does |
| --- | --- | --- |
| 1 | Symbol abstraction heads | Map tokens to abstract role variables (A or B) based on their relations |
| 2 | Symbolic induction heads | Reason over those variables |
| 3 | Retrieval heads | Map a predicted variable back to a concrete token |

That tells you the circuit exists. It does not tell you why training produces it. Two explanations are on the table:

- **Architecture.** Transformers have discrete embeddings, separate query, key and value projections, and inner products. Each could make variable-like computation cheap to learn.
- **Data.** Real text is enormously varied. Maybe memorising token statistics stops paying off, so relational computation wins.

You cannot separate these in a pretrained model, because one model has one architecture and one corpus. So the authors build a world small enough to vary each independently.

## The task and the model

The prompt is five tokens: one complete example and an incomplete query.

- **ABA rule:** `A1 B1 A1 A2 B2`, and the model must predict `A2`.
- **ABB rule:** `A1 B1 B1 A2 B2`, and the model must predict `B2`.

The four tokens are distinct and drawn fresh for every prompt from a vocabulary `tok_1` to `tok_V`. There are no separators. The two rules are equally likely. Surface identity therefore carries no information about the rule, unless the training data is deliberately biased, which is one of the experiments.

A model that knows to copy one of the two query tokens, but not which, scores 50%, a plateau that shows up in the training curves.

The main model is GPT-2 Small trained from scratch: 12 layers, 12 heads, hidden size 768, roughly 86 to 94 million parameters depending on vocabulary size.

![Figure 1 from Li and Webb: the learned solution. Symbol abstraction heads read the in-context example, then a rule-dependent rotation gates the right query token into the output](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-fig1.webp)

## What the small model learns

Before asking what causes a mechanism, you have to show the small model has one. The authors find a two-part circuit, which is a partial copy of the LLM version.

### Symbol abstraction heads

**The problem it solves.** The rule lives in a relation between tokens, not in any token. Something must compute that relation and write down the answer in a token-free form.

**Intuition.** Think of a referee who watches three coloured balls and announces "same as the first" or "same as the second". The announcement does not mention any colour.

**Mechanism.** At the third token of the example, a head attends back to whichever earlier token matches it. For ABA it looks at the first token, and for ABB at the second. It then writes a vector that encodes the role of the third item.

**The evidence, in three independent forms.** The first is causal mediation analysis (patching activations from one run into another and measuring how the output moves). The authors pair prompts that differ in rule but end in the same token:

- `tok13 tok49 tok49` is an ABB example.
- `tok49 tok13 tok49` is an ABA example.

Both end in `tok49`. So if patching the activation at that position changes the answer, the effect cannot be token identity. It must be the abstract role.

![Worked example of the patching pair: two prompts share their final in-context token but differ in rule, and moving three head activations changes which query token the model picks](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-1.webp)

Patching all heads of a layer localises the effect to layer 1. Patching heads one at a time picks out three of them. (There is also an effect at the final position, which the authors discount because the input token differs there too.)

The second form is attention: these three heads attend from the third token to the matching earlier token, as predicted. The third is representational similarity analysis (compare the outputs of a head across many prompts and see what groups together). The similarity matrix, weighted by each head's mediation score, splits into two clean blocks by rule, regardless of which tokens instantiated the rule.

![Figure 2 from Li and Webb: layer-wise and head-wise mediation, attention patterns, the two-block similarity matrix, and residual-stream PCA for ABA and ABB prompts](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-fig2.webp)

### A rotation instead of induction and retrieval heads

Here the small model departs from the large one. Pretrained LLMs use symbolic induction heads and retrieval heads to apply the rule. This model does not.

Instead, the two query tokens sit in role-specific subspaces of the residual stream at the final position. Depending on the rule, the model rotates those subspaces so the right token lands where the output is read. A shared PCA across all layers shows this: early layers cluster by token identity, and later layers trace an arc into a configuration separated by the correct answer.

The clearest quantitative support is in Appendix B. The authors train a linear probe at the final position on one rule and test it on the other. The query always uses the same two tokens, so only two things vary: which token plays role A, and which rule is active.

Within one rule, "plays role A" and "is the correct answer" are the same label. Across rules they come apart, so the cross-rule test tells you which one the probe learned.

| Layers | Follows role | Follows correct answer |
| --- | --- | --- |
| 0 to 4 | 100% | 0% |
| 5 | 71% | 29% |
| 6 | 27% | 73% |
| 7 to 11 | 0% | 100% |

![Cross-rule probe accuracy by layer: the role reading holds at 100 percent through layer 4, then hands over to the answer reading between layers 5 and 7](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-3.webp)

The handover in layers 5 and 6 is where the rule gets applied. Note that a score of 0% is as informative as 100% here: the probe is confidently and consistently pointing at the wrong token under the new rule.

## The measuring instrument: flip rate

Every later result uses one number, so it is worth understanding exactly.

**The problem.** Accuracy cannot tell you how a model solves a task. Two very different algorithms can both be right. You need a test that only an abstract-variable solution passes.

**Intuition.** If the model really holds a variable called "the rule", you should be able to overwrite that variable and leave everything else alone. Then it should answer as if it had seen the other rule.

**Mechanism.** Let $z_{t,\ell}$ be the residual stream at position $t$ and layer $\ell$. Let $t^\star$ be the third token of the in-context example. Average the activation there over many prompts of each rule:

$$
\hat e_{A,\ell} = \mathbb{E}_{\text{ABA}}\big[z_{t^\star,\ell}\big], \qquad \hat e_{B,\ell} = \mathbb{E}_{\text{ABB}}\big[z_{t^\star,\ell}\big]
$$

Here $\mathbb{E}_{\text{ABA}}$ means the average over ABA prompts. The two prompt sets are built from the same token pairs used in both orders, so their difference isolates the rule component. The authors use 1,000 prompts per rule.

Then, on a fresh ABA test prompt, swap the role at that one position, at every layer simultaneously:

$$
z_{t^\star,\ell} \leftarrow z_{t^\star,\ell} - \hat e_{A,\ell} + \hat e_{B,\ell}
$$

ABB prompts get the reverse swap. The tokens are never changed. The **flip rate** is the share of test prompts whose prediction becomes exactly the answer the opposite rule would give:

$$
\text{flip rate} = \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}\big[\hat y_i^{\text{int}} = y_i^{\text{opp}}\big]
$$

where $\hat y_i^{\text{int}}$ is the prediction after the intervention on prompt $i$, $y_i^{\text{opp}}$ is the correct answer under the opposite rule, $N$ is the number of test prompts (400 in the reported results, minus duplicates), and $\mathbf{1}[\cdot]$ is 1 when true and 0 otherwise.

**Worked micro-example.** Prompt `tok13 tok49 tok13 tok6 tok17` is ABA, so the normal answer is `tok6`. After the swap, a flip means the model now says `tok17`. Saying any third token does not count.

**When it can mislead.** The swap edits every layer at once at one position. It shows that a rule-coded direction at that position steers behaviour. It does not by itself show which component computed that direction. That matters for the architecture experiments below.

## Data diversity: four dials, one direction

The authors turn four dials and read the flip rate, mostly at the checkpoint where accuracy first reaches 95%.

![Figure 3 from Li and Webb: the intervention pipeline, then flip rate against number of training examples, role-token bias, vocabulary size and number of rules](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-fig3.webp)

### Number of training examples

With 200 unique training prompts at vocabulary size 10,000, flip rate is near 0%. From 100,000 prompts it is 100%. In the low-data settings the model does not generalise at all: training accuracy converges and test accuracy does not.

### Role-token bias

This dial is the clever one, because it keeps generalisation intact while removing the need for abstraction.

A fraction $b$ of the vocabulary is made role-exclusive during training. Half of those tokens only ever fill role A, half only role B. The rest, $(1-b)V$ tokens, can fill either. At test time, the two exclusive sets are swapped.

**Why the shortcut works.** At $b = 1$, the identity of the third token alone tells you the rule. If it comes from the A-only set, the rule is ABA. A model can learn that lookup and never compare any two tokens.

![Token strips for role-token bias: every token can take either role at zero bias, tokens are locked to one role at full bias, and the reversed test swaps the two halves](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-2.webp)

All models, at every bias level, reach near-ceiling accuracy in distribution. Flip rate still falls from 98% at 0% bias to near 0% at 100% bias. Accuracy on reversed-role prompts falls with it in the small-vocabulary setting.

### Vocabulary size

| Vocabulary size | Flip rate |
| --- | --- |
| 50 | 0% |
| 100 | 5% |
| 500 and above | close to 100% |

With a small vocabulary, token statistics are a cheap and reusable crutch. Each token appears many times in each position, so there is something to learn about individual tokens. With thousands of tokens, each one is rare and the relation is the only stable signal. That explanation is the authors' hypothesis, and they do not dissect the statistical solution itself.

For scale (author-computed), a vocabulary of 50 still allows $50 \times 49 \times 48 \times 47 = 5{,}527{,}200$ ordered choices of the four distinct tokens. So the small-vocabulary model is not memorising a short list of prompts. Whatever shortcut it uses lives at the level of tokens.

### Number of rules

At vocabulary size 100, two rules give a 5% flip rate. Ten rules give 95%. The ten-rule set uses length-5 patterns such as ABABA, ABCBA and AAABB.

The logic is the same: with more rules to disambiguate, a lookup over token habits covers less, and tracking relations covers all of it.

### Out-of-distribution behaviour follows

Flip rate is an internal probe, so the authors check that behaviour agrees. Models trained at vocabulary size 100 with no bias handle reversed-role prompts. With 100% bias they fail them. With a large vocabulary they pass at every bias level.

## The delayed arrival: a grokking-like pattern

Low-diversity models do not simply fail to build the mechanism. Keep training well past convergence at vocabulary sizes 50 and 100, and the flip rate eventually rises sharply.

So the story is a sequence: first a statistical solution that generalises in distribution, then, much later, a symbolic one. It resembles grokking (delayed generalisation long after training accuracy saturates), with one difference. Here test accuracy is already good during the first phase. What changes late is the algorithm, which accuracy cannot see.

![Figure 10 from Li and Webb: accuracy in black and flip rate in blue over training for eight vocabulary sizes, with the lag visible at sizes 50 and 100](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-fig5.webp)

The paper's appendix summarises the lag as the ratio of the step where flip rate converges to the step where accuracy converges. The ratio is about 1 for vocabulary sizes of 500 and above, and clearly larger for the smallest ones. So diversity does not only decide whether the mechanism appears in a fixed budget. It also decides whether it arrives together with task competence or long after.

## Architecture: remove the parts, keep the behaviour

Now the other half of the question. All variants train at vocabulary size 10,000, and flip rate is read at the final checkpoint.

The standard attention score between a query vector $q$ and key vector $k$ with head dimension $d_h$ is

$$
s(q,k) = \frac{q^\top k}{\sqrt{d_h}}
$$

and each of the variants removes one feature that seemed to matter.

| Variant | What is removed | Why it might matter | Flip rate |
| --- | --- | --- | --- |
| Control transformer | nothing | baseline | 100% |
| No positional weight sharing | each position gets its own MLP weights (attention stays shared) | shared parameters could support compositional codes | 100% |
| Shared Q/K/V | one projection produces $q$, $k$ and $v$ | separate roles could support indirection | 100% |
| MLP attention | inner product replaced by a small network on $[q; k]$ | inner products suit relational computation | about 90%, more variable |
| Pure MLP | attention removed entirely | does it need attention at all | 100% in all five runs |

The MLP attention score is $s(q,k) = W_2\,\text{GELU}(W_1[q;k] + b_1) + b_2$, with hidden size 64. The shared-projection variant sets $q = k = v = W_s h$, which also forces attention scores to be symmetric.

The pure MLP is the striking case. It takes the token and position embeddings, pads to 16 positions, flattens them into a 1,024-dimensional vector, and runs four residual blocks. It has about 17 million parameters, no causal mask and no notion of a query or key.

![Figure 5 from Li and Webb: flip rate across architectural variants, the MLP's flip rate against bias, its reversed-role accuracy against vocabulary size, and training curves for both model types](/imgs/blogs/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models-fig4.webp)

The MLP also behaves like the transformer under the data dials. Its flip rate falls with role-token bias along nearly the same curve. Its reversed-role accuracy fails with small vocabulary and high bias, and recovers with a large vocabulary.

The one clear difference is speed. At vocabulary size 10,000 the transformer reaches ceiling after about 20,000 steps and the MLP after about 40,000. The authors read this as attention giving a modest efficiency advantage without changing the nature of the solution.

## A second task: entity binding

One toy task could be a fluke, so the authors add another. The prompt is `e1 a1 e2 a2 eq`: two entity and attribute pairs, then a query entity. For example, `Alice friendly Bob tall Bob` should return `tall`. Pairings are fresh in every sequence, so token identity cannot predict the answer.

The known mechanism here is the binding ID of Feng and Steinhardt: the model tags an entity and its attribute with the same abstract identifier, added into their vectors. To answer, it looks up the query entity's ID and retrieves the attribute carrying that ID.

The authors intervene at the query position, swapping the mean vector for ID0 with that for ID1, estimated on half the entities and tested on the other half.

The results mirror the first task:

- **Role-token bias:** flip rate drops from 100% at 0% bias to 44% at 100% bias.
- **Vocabulary size:** 23% at a vocabulary of 5, at or near ceiling for larger ones.
- **Architecture:** a transformer and an MLP both reach 100%.

The collapse under bias is less complete than in the rule task (44% against near 0%). The paper does not discuss why. My guess is that binding by token type alone cannot solve this task, since the model still has to match the query to the right pair, so part of the ID machinery is needed anyway. That is speculation, not a finding.

## What might not transfer

The load-bearing part of the setup is that the task has exactly one relational solution and a known set of shortcuts. Real corpora do not come labelled with which shortcuts they permit. "More diverse data" is easy to dial when diversity means vocabulary size, and much harder to define for web text.

## Critique

**What is strong.** The design answers a causal question that pretrained models cannot. The bias experiment holds in-distribution accuracy fixed while destroying the mechanism.

**The MLP claim is narrower than it sounds.** The abstract says the "same signatures" emerged in MLPs. An MLP has no attention heads, so the attentional and head-level signatures from section 2 cannot exist in it. What the MLP shares is the flip rate, the reversed-role accuracy and the response to data dials. The intervention there adds the vector to the flattened hidden state at every block. This shows a linearly steerable rule code. It does not show how the code is computed, and the authors say as much in their limitations: how an MLP implements it remains open.

**Capacity changes the timing.** Appendix D compares GPT-2 Small with a 2-layer, 2-head model of 0.53 million parameters at vocabulary size 50. When the small model first reaches the accuracy threshold, its flip rate is already 96.2% (standard deviation 1.3%). The large model's is 0%, and its flip rate rises about 6.5 times later. The authors argue that reduced capacity removes the option of a first-order solution. So at vocabulary 50, which the main table reports as "0% flip rate", a different transformer gets nearly 100%. Architecture in the sense of size clearly matters for when and how the mechanism arrives. The claim that survives is narrower: particular transformer inductive biases are not necessary.

**The measurement point is not consistent across plots.** Section 3 says flip rate was measured where accuracy first reaches 95% in all the data experiments. Yet the bias panel reports 98% at 0% bias, while the vocabulary panel reports 5% at vocabulary 100 with two rules. The bias timecourses in Appendix C are for vocabulary 100 and run to 100,000 steps, with the flip rate climbing well after accuracy. So my reading is that the bias panel reflects later checkpoints. The appendix's dataset table also lists a different prompt count (5 million against 2 million) and a vocabulary range of 100 to 20,000 for the bias runs. The paper does not reconcile these, so treat the two panels as separate experiments and do not compare their absolute values.

**Smaller reporting issues.** The Figure 3 caption gives error bars as standard deviations over 3 seeds, while the appendix says bias and architecture error bars show the min to max range. The text calls the heads both "layer 1" and "the first layer", while the appendix numbers layers from 0. And the ten-rule condition changes prompt length and symbol inventory along with rule count, without stating what the "opposite rule" is for all ten.

**Partial circuit.** The models learn the first-stage heads but not symbolic induction or retrieval heads. The authors suggest more rules and rule uncertainty might induce them, which is untested. So the paper explains the emergence of the first stage of the LLM circuit, not the whole circuit in the title.

**What ablation is missing.** I would want head-level mediation and similarity analysis repeated across the diversity settings, not only the intervention score. Without it, a low flip rate means "no steerable rule vector at this position", which could also describe a model that abstracts somewhere else. I would also want the data dials run with matched training steps, since the accuracy-threshold checkpoint arrives at different times in different settings.

**What would change my mind.** I would drop the "data, not architecture" framing if a low-diversity condition with a flip rate near 0% turned out to hold an intact rule code at another position or in a non-linear form that a different intervention can reach. I would also drop it if some architecture trained on the high-diversity data, with enough capacity and time, solved the task while keeping a low flip rate and failing reversed-role tests. Either would mean the intervention, not the data, was drawing the line.

## What to take away

If you do interpretability, three habits fall out of this paper.

1. **Do not infer mechanism from accuracy.** Perfect in-distribution accuracy coexisted with a flip rate near 0%. Run a causal test or a test that breaks the shortcut.
2. **Report the checkpoint.** A mechanism can arrive long after the task is solved, so "model X lacks mechanism Y" needs a training time attached.
3. **When a mechanism is missing, look at the data first.** Ask which cheaper solution the training distribution allows, and whether removing it changes the answer.

A related thread is how attention heads choose between positional and symbolic strategies during training, covered in [this analysis of positional versus symbolic heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l).

## References

1. Melody Zixuan Li and Taylor Webb. [What drives the emergence of symbolic mechanisms in large language models?](https://arxiv.org/abs/2611.13270) arXiv 2611.13270, 2026. [NeurIPS 2026 poster page](https://neurips.cc/virtual/2026/poster/155264).
2. Yukang Yang et al. Emergent symbolic mechanisms support abstract reasoning in large language models, ICML 2025. My [reading of that paper](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models).
3. Jiahai Feng and Jacob Steinhardt. [How do language models bind entities in context?](https://arxiv.org/abs/2310.17191) ICLR 2024.
4. On this site: [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l).
