---
title: "Emergent Symbolic Mechanisms in LLMs: Three Head Types That Turn Tokens into Variables"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Llama-3.1 70B solves abstract rule induction with a three-stage circuit of attention heads that turn tokens into variables, predict the next variable and fetch its token, how causal mediation with paired contexts isolates each stage, and where the evidence for genuine symbol processing is still thin."
tags: ["paper-reading", "symbolic-variables", "symbolic-induction-heads", "retrieval-heads", "causal-mediation", "activation-patching", "representational-similarity-analysis", "function-vectors", "abstract-reasoning", "mechanistic-interpretability", "icml-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-fig1.webp"
excerpt: "Give Llama-3.1 70B a rule like ABA written in random tokens and it fills in the blank 95% of the time. This paper finds the three groups of attention heads that do it: one turns tokens into variables, one predicts the next variable, one fetches the token the variable points to."
paper:
  title: "Emergent Symbolic Mechanisms Support Abstract Reasoning in Large Language Models"
  authors: "Yukang Yang, Declan Campbell, Kaixuan Huang, Mengdi Wang, Jonathan Cohen, Taylor Webb"
  venue: "ICML 2025 (PMLR 267); read from arXiv 2502.20332v2 (extended version)"
  url: "https://arxiv.org/abs/2502.20332"
---

> [!tldr]
> **Claim.** On an abstract rule task (complete an ABA or ABB pattern written in random tokens), Llama-3.1 70B runs a three-stage circuit. Early **symbol abstraction heads** convert each token into an abstract variable based on how it relates to its neighbours. Middle **symbolic induction heads** predict the next variable from the sequence of variables. Late **retrieval heads** use that variable as a pointer and fetch the token bound to it.
>
> **Why it matters.** The "stochastic parrot" view says LLMs succeed by matching surface statistics. A circuit whose middle stage computes over variables that do not depend on which tokens fill them is a direct mechanistic counterexample, at least for this task family.
>
> **Most surprising result.** A linear probe trained on the outputs of these heads for one set of tokens decodes the abstract variable on a completely disjoint token set with 98.63% (abstraction heads) and 98.10% (induction heads) accuracy. The middle stage really is close to token-invariant.
>
> **Where it fails.** The tasks are small and highly templated, GPT-2 shows the mechanism only weakly, the head outputs still carry token identity, and the verbal analogy results use partly different heads per relation. "Symbolic" here means approximately symbolic.

This post analyzes the arXiv v2 preprint (2502.20332v2, 6 June 2025), which the authors describe as an extended version of the ICML 2025 paper in PMLR volume 267. I used it because it includes the appendix with all implementation details. Every number below comes from that PDF unless it is marked **author-computed**.

## The debate this paper walks into

For forty years cognitive science has argued about whether neural networks can do abstract reasoning without built-in symbol processing. One side holds that variables, binding and rules must be built in; the other that distributed networks can approximate them. LLMs reopened the fight: they pass reasoning benchmarks, but fail reworded versions often enough that critics call it "approximate retrieval".

The authors ask a different question: what does the internal mechanism look like? If an LLM solves an abstract rule task by computing over representations that behave like variables, that is evidence for emergent symbol processing regardless of benchmark scores.

The paper studies 13 open models (GPT-2, Gemma-2, Qwen2.5, Llama-3.1), with most depth on Llama-3.1 70B. If you have read our post on [a propositional logic circuit in LLMs](/blog/paper-reading/ai-interpretability/a-implies-b-circuit-analysis-in-llms-for-propositional-logical-reasoning), the style of evidence will feel familiar: patching, attention maps and ablations, stacked until they agree.

## The task: rules written in nonsense

The main task is **algebraic rule induction**, borrowed from a famous 1999 study showing that seven-month-old infants learn ABA versus ABB patterns. Each prompt has two complete examples and one incomplete example, all following the same rule. Tokens are sampled at random from the vocabulary, and examples within one prompt never share tokens.

A real ABA prompt from the paper reads `iac ^ ilege ^ iac \n ptest ^ yi ^ ptest \n ks ^ ixe ^`. The answer is `ks`, because the third item must repeat the first. Under ABB the answer would be `ixe`. Nothing about the tokens themselves helps, so a model that succeeds must have picked up the relation "same as position one" from the examples.

Llama-3.1 70B gets 95% two-shot accuracy on 2,000 such prompts. The task is easy but clean: no memorized association can explain the answer.

![Figure 1 from Yang et al. (2025): the proposed three-stage emergent symbolic architecture applied to an ABA prompt. Symbol abstraction heads label tokens as A or B, symbolic induction heads predict the next variable, retrieval heads fetch the token bound to it.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-fig1.webp)

## The hypothesis: three kinds of heads

The authors propose the mechanism before testing it. Each stage borrows from an existing idea: the abstractor architecture for stage one, induction heads for stage two, and pointer-style indirection for stage three. The figure below walks one prompt through all three stages.

![Worked example: the ABA prompt's eight tokens with the variable label each stage assigns. Stage 1 labels every token A or B by its relation to its example; stage 2 predicts the variable A for the blank; stage 3 fetches the token bound to A in the incomplete example, ks.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-1.webp)

### Stage 1: heads that turn tokens into variables

**Problem.** To induce the rule, the model needs a representation of each token that says "I am the repeated one" or "I am the odd one", stripped of what the token actually is.

**Analogy.** Think of a seating chart that records only "this person is sitting next to their twin" rather than anyone's name. Two classrooms with completely different students produce the same chart if the pairing pattern matches.

**Mechanism.** Standard self-attention mixes the *content* of attended tokens. The inspiration here is **relational cross-attention** from the abstractor architecture, where the values are learned symbol vectors that carry no token content. Write ordinary attention for query position $i$:

$$
o_i = \sum_{j \le i} \alpha_{ij}\, v_j, \qquad \alpha_{ij} = \operatorname{softmax}_j\!\left(\frac{q_i^\top k_j}{\sqrt{d}}\right), \qquad v_j = W_V x_j
$$

Here $x_j$ is the residual stream vector at position $j$, $q_i = W_Q x_i$ and $k_j = W_K x_j$ are query and key vectors of head dimension $d$, $\alpha_{ij}$ is the attention weight, and $v_j$ is the value. Relational cross-attention replaces $v_j$ with a vector $s_j$ that depends only on *where* position $j$ sits, not *what* token sits there:

$$
o_i^{\text{rel}} = \sum_{j \le i} \alpha_{ij}\, s_j, \qquad s_j = \text{embedding of position } j \text{ within its example}
$$

The output now depends on the pattern of similarities $q_i^\top k_j$ and nothing else. The paper's hypothesis is that some ordinary heads in early layers learn to behave this way: query and key carry token identity (so the inner product measures "same token?"), while the value carries only the within-example position.

**Worked example.** At the third token of `iac ilege iac`, the query is `iac`. Its inner product is high with the key at position one (also `iac`) and low with `ilege`. Attention lands on position one, and the value there means "slot 1", so the output says "I match slot 1", which is variable A. At the third token of an ABB example such as `ptest yi yi`, the same head attends to slot 2 and emits B. Same head, different tokens, consistent labels.

**When it fails.** Inner products naturally encode similarity. Relations like "alphabetic successor" or "antonym" are not similarities, so the head must learn query and key maps that turn those relations into high inner products. The harder tasks show messier results.

### Stage 2: symbolic induction heads

A classic **induction head** finds the previous occurrence of the current token and copies whatever came after it. That implements bigram completion over literal tokens. The symbolic version runs the same trick over variables: at the final position, look at what variable appeared in this slot in earlier examples and predict it again.

One twist: classic induction heads key on "the previous token", but here queries and keys turned out to encode **relative position within the example** (evidence below), which supports patterns longer than bigrams.

### Stage 3: retrieval heads

The induction stage outputs a variable, say A, but the model must emit a token. Retrieval heads do the inverse of stage one: the query is the predicted variable, the keys are the variables bound to tokens in the incomplete example, and the values are the tokens themselves. The variable acts as a **pointer** and the head dereferences it.

This only works if each token position has its variable **bound** to it. The authors assume the binding ID mechanism found by Feng and Steinhardt, where binding vectors are added into the residual stream at the token's own position. Binding is assumed here, not tested.

## Technique 1: causal mediation with paired contexts

The key methodological move is building context pairs that separate "variable" from "token". **Problem.** Activation patching tells you a component matters. It does not tell you *what it represents*. To show a head carries an abstract variable, you need two prompts where the variable changes but the right answer does not.

**The abstract pair.** Take one token set and build an ABA context and an ABB context (written as BAA so the final item stays the same):

$$
c_1^{\text{abs}} = A_1, B_1, A_1, \ldots, A_N, B_N \qquad c_2^{\text{abs}} = B_1, A_1, A_1, \ldots, B_N, A_N
$$

The correct answer is $A_N$ in both, but the final token of each complete example plays a different role: under ABA it is "same as slot 1", under BAA it is "same as slot 2". Patching from $c_2$ into $c_1$ should flip the predicted variable without touching token retrieval, so a head carrying variables will push the model toward $B_N$.

**The token pair.** Keep the ABA rule, but swap the last two tokens of the incomplete example. Now the rule is identical and the right token changes. A head carrying tokens, not variables, is what this pair detects.

**The score.** For a model $f$ that returns next-token logits, context $c_1$ with correct answer $y_{c_1}$, and patched context $c_1^*$ whose expected answer is $y_{c_1^*}$, the score (from Wang et al.'s indirect object identification work) is

$$
s = \big(f(c_1^*)[y_{c_1^*}] - f(c_1^*)[y_{c_1}]\big) - \big(f(c_1)[y_{c_1^*}] - f(c_1)[y_{c_1}]\big)
$$

The first bracket is the patched run's preference for the new answer; the second is the same gap in the clean run. A large positive $s$ means the patch moved the logits in exactly the predicted direction.

**Worked example (illustrative numbers, author-chosen).** Suppose the clean run gives `ks` a logit of 12 and `ixe` a logit of 4, so the clean gap is $4 - 12 = -8$. After patching one head, `ks` drops to 9 and `ixe` rises to 7, so the patched gap is $7 - 9 = -2$. The score is $-2 - (-8) = 6$. No flip, but a six-logit move toward the predicted swap, which is what one contributing head should produce.

**Where to patch.** Each head type gets its own position:

| Head type | Context pair | Patched position |
| --- | --- | --- |
| Symbol abstraction | abstract pair | final item of each complete example |
| Symbolic induction | abstract pair | final position of the prompt |
| Retrieval | token pair | final position of the prompt |

Each analysis used 200 prompts (100 per rule direction). Significance came from a permutation test with 5,000 shuffles that controls the family-wise error rate across all heads at $p \lt 0.05$, so a head shown as significant survives correction for the roughly five thousand heads in the model.

![Figure 2 from Yang et al. (2025): causal mediation results in Llama-3.1 70B. Panels (a) and (b) show layer by position effects for the abstract and token pairs; panels (c) to (e) show the significant heads for each of the three types, arranged early, middle and late.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-fig2.webp)

The layer-level map in panel (a) shows two bands for the abstract pair: an early band at the final item of each example, and a middle band at the final position. Panel (b) shows one later band for the token pair at the final position. The head-level panels pick out sparse sets, and the three sets sit in the predicted order through depth.

**When it fails.** A significant score proves the head is *sufficient* to shift the output in a direction, not that it represents the variable cleanly. The appendix also shows (Figure 10) that the three score types are largely uncorrelated across heads, which supports the claim of distinct populations rather than one population doing everything.

## Technique 2: reading the attention maps

Attention maps check whether the named heads look where the hypothesis says. For each type, the authors average attention patterns over the significant heads, weighted by their mediation scores, over 1,378 correctly answered prompts per rule.

![Figure 3 from Yang et al. (2025): score-weighted attention patterns for symbol abstraction heads (a), symbolic induction heads (b) and retrieval heads (c). Top row ABA, bottom row ABB; red dashed lines mark the predicted query and key positions.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-fig3.webp)

The predictions and outcomes line up:

- **Abstraction heads** attend from the third item of each example to the first item under ABA and to the second item under ABB. The pattern is sharper in the second example than the first, which the authors read as in-context learning helping abstraction.
- **Induction heads** attend from the final position to the final items of earlier examples, where the previous instances of the to-be-predicted variable live.
- **Retrieval heads** attend from the final position into the incomplete example: to its first item under ABA (variable A) and its second under ABB (variable B).

That last pattern is the indirection signature. The model first decides "the answer is whatever is in slot A", then looks up slot A.

## Technique 3: what the heads represent (RSA and decoding)

**Problem.** Patching and attention show where information flows. They do not show the geometry of what is carried.

**Mechanism.** **Representational similarity analysis** (RSA), borrowed from neuroscience, compares the pattern of similarities among a component's outputs to a predicted pattern. The authors build four prompts per token set, mixing ABA and BAA with and without swapping the final pair, so that "same variable" and "same token" predict different similarity matrices. With $M^{\text{obs}}$ the observed cosine similarity matrix over head outputs and $M^{\text{hyp}}$ a hypothesized 0/1 matrix, the RSA score is

$$
\rho = \operatorname{corr}\big(\operatorname{tril}(M^{\text{obs}}),\ \operatorname{tril}(M^{\text{hyp}})\big)
$$

where $\operatorname{tril}$ takes the entries strictly below the diagonal and $\operatorname{corr}$ is Pearson correlation. They used 40 random token sets.

![Figure 4 from Yang et al. (2025): (a) predicted similarity for abstract variables, two blocks; (b) predicted similarity for tokens, diagonal bands; (c) to (e) observed similarity for abstraction, induction and retrieval head outputs.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-fig4.webp)

The block pattern shows up for abstraction and induction head outputs; the banded token pattern shows up for retrieval heads. Table 2 in the appendix puts numbers on it, plotted below.

![Grouped bars of RSA correlations for each head type's outputs: abstraction heads match the abstract pattern at 0.56 versus 0.24 for tokens, induction heads 0.69 versus 0.03, retrieval heads 0.11 versus 0.35.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-3.webp)

The induction heads are the cleanest: 0.69 for variables against 0.03 for tokens. Abstraction heads lean abstract but keep some token signal, and the faint diagonal bands in Figure 4(c) are that leftover token identity.

**Inside the heads.** RSA on queries, keys and values tells a coherent story. In abstraction heads, queries mostly carry token identity (token RSA 0.41 vs abstract 0.30), and values mostly carry variables (0.67 vs 0.17). That is the relational cross-attention signature from the hypothesis: compare by content, emit by role. In retrieval heads it flips: queries carry variables (0.57 vs 0.06) and values carry tokens (0.55 vs 0.07).

**Position, not previous token.** To test how induction heads find the right slot, the authors used length-4 rules (AABA, ABCB, ABCC) where the two hypotheses diverge. Queries and keys matched "relative position within the example" (0.63 and 0.73) better than "previous variable" (0.33 and 0.29). So these are not simply classic induction heads running on a relabeled stream.

**Decoding.** Mixed RSA could still hide a clean variable code in a subspace. A linear probe trained on 200 prompts and tested on 200 prompts with fully disjoint tokens reached 98.63% on abstraction head outputs and 98.10% on induction head outputs. The sketch below shows what that result means geometrically.

![Illustrative scatter of head outputs: points spread widely along a token-identity axis but split cleanly along a diagonal abstract-variable direction, and hollow points from unseen test tokens fall on the correct side of the split.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-2.webp)

**Error trials.** On trials the model got wrong, abstract RSA dropped (0.52 to 0.47 for abstraction heads, 0.63 to 0.49 for induction heads, significant by permutation test). Weaker variable codes go with wrong answers, which is what you would expect if the variables are doing the work.

## Technique 4: ablations for necessity

Patching shows sufficiency. To test necessity, the authors ablate heads cumulatively in order of mediation score and track the probability of the correct answer on 40 held-out prompts.

There are two baselines. The **control** ablates, for each chosen head, the head in the same layer with the *lowest* score, which matches depth. The **random** baseline ablates randomly chosen heads, averaged over 10 runs. Llama-3.1 70B has 80 layers of 64 heads, 5,120 heads in all (author-computed from the figure axes).

For all three types, the correct-answer probability falls to near zero after ablating a small number of top heads, while the control and random curves need almost the whole model removed for the same effect. The paper does not say whether "ablation" means zeroing or mean replacement, which matters for how much of the drop is the head versus distribution shift.

## Are these just induction heads, or function vectors?

Are these known heads under a new name? The paper checks two candidates.

**Induction heads.** They computed the standard prefix-matching score on a repeated 50-token random sequence (four seeds) and correlated it with the symbolic induction score across all heads: $r = 0.11$. The populations barely overlap.

**Function vectors.** Todd et al. showed some middle-layer heads output a vector that encodes the task. Here the correlation with the symbolic induction score is $r = 0.86$, so these are essentially the same heads.

The paper adds a finer split. Measured at the third item of each example instead of the final position, function vector scores correlate with *abstraction* heads ($r = 0.47$) and not induction heads ($r = 0.06$). The authors' interpretation: function vectors are first formed per example by abstraction heads, then aggregated across examples by induction heads.

## Across models and harder tasks

**Thirteen models.** With ten in-context examples, every Gemma-2, Qwen2.5 and Llama-3.1 model reached near-perfect accuracy and showed significant heads of all three types in the early, middle, late order. GPT-2 (small to XL) performed poorly and showed few significant abstraction heads for ABA and none for ABB. The authors suggest the mechanism needs some scale of model or data to emerge.

**Letter strings.** Two-shot analogies like `[i j k] [i j l]` (successor) or `[j k l] [i k l]` (predecessor), 500 prompts each. Llama-3.1 70B scored 99.2% and 82.0%. The same three stages appeared. Because "successor" is not a similarity, retrieval alone cannot produce the answer; MLP layers after the retrieval heads carried the mediation effect, suggesting the model retrieves the letter and then applies the transformation in the MLP.

**Verbal analogies.** Synonym or antonym pairs, scored by comparing the logit for the right answer against the answer the wrong relation would give. Accuracy was 77.0% (synonym) and 88.4% (antonym). The three stages appeared again, but the heads were not the same across relations, as the heatmap shows.

![Heatmap of within-task correlations between head scores for two relations: retrieval heads correlate strongly on identity rules (0.83) and letter strings (0.94), while induction heads on verbal analogy correlate at negative 0.63 between synonym and antonym.](/imgs/blogs/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models-4.webp)

A $-0.63$ correlation means the heads that carry synonym induction are largely not the ones that carry antonym induction. Between-task correlations (Table 5) are modest: 0.34 to 0.42 for induction heads and 0.08 to 0.20 for first-stage heads. The architecture is shared; the specific heads specialize.

## Results at a glance

| Measurement | Model / task | Result |
| --- | --- | --- |
| Two-shot accuracy | Llama-3.1 70B, identity rules | 95% |
| Two-shot accuracy | Letter strings (succ. / pred.) | 99.2% / 82.0% |
| Two-shot accuracy | Verbal analogy (syn. / ant.) | 77.0% / 88.4% |
| Output RSA, abstract vs token | Abstraction / induction / retrieval | 0.56 vs 0.24 / 0.69 vs 0.03 / 0.11 vs 0.35 |
| Linear decoding, disjoint tokens | Abstraction / induction heads | 98.63% / 98.10% |
| Correlation with induction head score | Prefix matching | $r = 0.11$ |
| Correlation with function vector score | Final position | $r = 0.86$ |
| Models showing all three stages | Gemma-2, Qwen2.5, Llama-3.1 (9 models) | yes; GPT-2 (4 models) weak |

**What is load-bearing and might not transfer.** Everything rests on tasks where variables can be defined by position within short templated examples. Random tokens and fixed separators make the "slot" notion crisp. Real reasoning has no fixed slot structure, and the verbal analogy results, the only task with natural content, are also the least consistent.

## Critique

**What is strong.** The paper states a mechanism first and then designs each experiment so that the hypothesis could fail. The paired-context trick separates variables from tokens at the level of causal effect, not just correlation, and the authors back it with four independent lines of evidence. Family-wise permutation testing over thousands of heads is more rigorous than the usual top-k heatmap. For a broader view of how to tell whether a circuit claim holds up, see [hypothesis testing the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms).

**What is weak.**

- **"Symbolic" is graded, not binary.** Output RSA for first-stage heads is 0.56 for variables with 0.24 token signal still present. The decoding result shows an invariant subspace exists, not that the computation only uses it.
- **Binding is assumed, not shown.** The retrieval stage needs variables bound to token positions. The paper cites binding IDs but never patches them in this circuit.
- **Necessity is under-specified.** The ablation method is not stated, and only 40 prompts back each ablation curve.
- **Distinct populations rest on weak correlations.** $r = 0.11$ between prefix matching and symbolic induction scores is suggestive, but a low correlation across 5,120 heads is not the same as disjoint sets of top heads. A direct overlap count of significant heads would be cleaner.

**Inconsistencies in the text.** Two small ones. Section 3.4 cites "Figures 12(a)-12(d)" for the ablation results, but the ablation plots are Figure 5 and Figure 12 is a function vector scatter. Section 3.3 describes the probe as predicting "the abstract rule (ABA vs. ABB)", while Appendix C.6 says it decodes "abstract variables (A vs. B)". The disjoint-token design is the same either way, but the reader cannot tell which label the reported accuracies refer to.

**Missing ablation.** The induction heads locate slots by relative position, and work on [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l) shows positional codes degrade as sequences grow. Does this circuit break on longer examples (say rules of length eight), and do different heads take over? Training dynamics would also help: when do these heads appear, and do they appear before or after the task becomes solvable? Work showing that [circuits stay consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale) suggests this is measurable on open checkpoints.

**What would change my mind.** If patching the variable representation from an ABA prompt into a structurally different task (say letter strings) moved the answer in the predicted direction, I would believe the variables are shared across tasks, which would strengthen the symbolic reading considerably. If instead the abstract subspace found by the probe could be ablated with little effect on accuracy, I would conclude the model solves the task mainly through its token-entangled components and the clean subspace is a by-product.

## References

- Yang, Campbell, Huang, Wang, Cohen and Webb. *Emergent Symbolic Mechanisms Support Abstract Reasoning in Large Language Models.* ICML 2025, PMLR 267. [arXiv 2502.20332](https://arxiv.org/abs/2502.20332) (v2 analyzed here); [PMLR page](https://proceedings.mlr.press/v267/yang25c.html).
- Code: [github.com/yukang123/LLMSymbMech](https://github.com/yukang123/LLMSymbMech).
- Related posts on this site: [A Implies B: a four-step logic circuit in LLMs](/blog/paper-reading/ai-interpretability/a-implies-b-circuit-analysis-in-llms-for-propositional-logical-reasoning); [Positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l); [Hypothesis testing the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms); [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale).
