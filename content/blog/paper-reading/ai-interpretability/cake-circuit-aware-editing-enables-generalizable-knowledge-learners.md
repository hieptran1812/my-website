---
title: "CaKE: Why Editing One Layer Fails Multi-Hop Reasoning, and What Circuit-Aware Editing Changes"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How CaKE traces failed multi-hop answers to a broken two-hop circuit, then trains a small LoRA on reasoning-shaped data so an edited fact survives the second hop."
tags: ["paper-reading", "mechanistic-interpretability", "knowledge-editing", "multi-hop-reasoning", "cake", "lora", "patchscopes", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "CaKE: Circuit-aware Editing Enables Generalizable Knowledge Learners"
  authors: "Yunzhi Yao, Jizhan Fang, Jia-Chen Gu, Ningyu Zhang, Shumin Deng, Huajun Chen, Nanyun Peng"
  venue: "EMNLP 2025"
  url: "https://aclanthology.org/2025.emnlp-main.572/"
---

> [!tldr]
> - **The claim.** Methods that rewrite one or a few layers can fix a single fact but often fail when a question needs that fact as a step. The authors trace this to the two-hop circuit inside the model.
> - **The fix.** CaKE (Circuit-aware Knowledge Editing) fine-tunes a small LoRA adapter on the new fact dressed up as puzzles that force the model to use it.
> - **The headline.** On MQuAKE with LLaMA3-8B-Instruct, multi-hop accuracy reaches 57.3, 57.1 and 81.4 percent, against 27.6, 36.5 and 66.0 for the next best method in each column.
> - **Where it is weak.** No plain-LoRA row for the 8B and Qwen tables, no ablation of the two data types, and accuracy falls to 34.5 percent at 100 edits.

## The problem: a fact that only works when asked directly

Suppose you edit a model so that it believes Eddie Mathews was a citizen of the United Kingdom, not the United States. Ask "What country was Eddie Mathews a citizen of?" and the edited model says the United Kingdom.

Now ask "The capital of the country that Eddie Mathews was a citizen of is?" A model that absorbed the edit should say London. The paper reports that edited models often keep saying Washington D.C.

This is the **ripple effect** problem in knowledge editing. A fact is not an isolated row in a table. Other answers depend on it, and a good edit has to move all of them.

Three terms are used throughout.

- A **fact** is a triple written $(e, r, e')$: head entity, relation, tail entity. Example: (Eddie Mathews, citizenship, United States).
- A **two-hop query** chains two facts, written $(e_1, r_1, r_2, ?)$. The model must find $e_2$ (the bridge entity) and then $e_3$.
- A **circuit** is the pathway through layers and token positions that carries the information needed for the answer. I wrote about the general idea in [reasoning circuits for syllogisms](/blog/paper-reading/ai-interpretability/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of).

The paper's argument has three steps. First, find where two-hop circuits break. Second, explain why layer-local editing cannot repair those breaks. Third, train the model so the circuit forms around the new fact.

![The paper's overview: a two-hop circuit, why early-layer and late-layer edits fail, and how circuit-aware data is built](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-fig1.webp)

*Figure 2 from Yao et al. (2025): (a) the two-hop circuit, (b) why WISE-style and ROME-style edits fail, (c) circuit-aware editing.*

## Technique 1: the two-hop circuit and how to look inside it

### The intuition

Think of a relay race across a building. Runner one collects a parcel on the lower floors. Runner two has to receive it on the middle floors and carry it to the delivery desk. The desk clerk on the top floors opens it and writes the answer.

The race fails in two ways: the parcel is never handed over, or it arrives so crumpled that the clerk cannot read it.

### The mechanism

The paper marks two token positions. $t_1$ is the last token of the first-hop phrase ("the country that Eddie Mathews was a citizen of"). $t_2$ is the last token of the whole question ("... is").

Building on earlier work ("hopping too late", Biran et al. 2024), the circuit is described as three phases:

1. Early layers process $e_1$ and $r_1$ and build the bridge entity $e_2$ at $t_1$.
2. Middle layers move $e_2$ and the second relation $r_2$ to $t_2$.
3. Later layers at $t_2$ combine them into $e_3$.

![A grid of token positions against layer depth showing where the bridge entity forms, moves and gets used, with the two failure points](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-1.webp)

In the paper's notation, each hop is a function and the output of one becomes an input of the next:

$$
e_3 = F_2\big(\underbrace{F_1(e_1, r_1)}_{e_2},\; r_2\big)
$$

Here $F_1$ is the first-hop computation (subject and relation in, bridge entity out) and $F_2$ is the second-hop computation. The paper justifies writing it this way with the linearity of relation decoding (Hernandez et al. 2024).

The equation says nothing about which layers implement $F_1$ and $F_2$. That is the measurement problem.

### How they look inside: PatchScopes

To check whether a hidden vector "contains" an entity, the authors use **PatchScopes**. You take a hidden vector, paste it into a different prompt, and read what the model says about it.

The reading prompt is a few-shot list: "Syria: Syria is a country in the Middle East. Leonardo DiCaprio: ... Samsung: ... x". The hidden representation of the placeholder `x` is replaced with the vector under study. If the model then describes the bridge entity, the vector carries it.

Formally, let $h^{(\ell)}_{t}$ be the hidden state at layer $\ell$ and position $t$. A patch overwrites one state with another:

$$
h^{(\ell_{tgt})}_{t_{tgt}} \leftarrow h^{(\ell_{src})}_{t_{src}}
$$

The subscript $src$ marks where the vector is taken from and $tgt$ marks where it is pasted. The same operation gives both a readout (paste into a description prompt) and an intervention (paste back into the question).

### What they measured

The data is HoppingTooLate, a WikiData set with 82,021 two-hop queries, with shortcut cases removed. The authors split examples into three groups by model behaviour.

| Group | Both single hops right? | Two-hop right? | LLaMA3-8B | Qwen2.5-7B |
| --- | --- | --- | --- | --- |
| Correct | yes | yes | 1,005 | 241 |
| Inconsistent | yes | no, though the model solves other questions through the same bridge | 1,032 | 252 |
| Incorrect | yes | no, for any question through that bridge | 1,240 | 275 |

So in the last two groups the model knows both facts and still cannot chain them.

Table 1 of the paper reports the share of cases where each variable is detectable, plus the mean earliest layer. LLaMA3-8B has 32 layers.

| LLaMA3-8B, detected at $t_2$ | Correct | Inconsistent | Incorrect |
| --- | --- | --- | --- |
| Bridge entity $e_2$ | 67.8% (layer 13.2) | 59.8% (layer 9.8) | 17.7% (layer 21.1) |
| Relation $r_2$ | 66.9% (layer 14.0) | 49.0% (layer 13.8) | 28.1% (layer 13.7) |
| Answer $e_3$ | 56.5% (layer 18.8) | 22.7% (layer 20.7) | 18.3% (layer 18.0) |

![Grouped bars comparing how often the bridge entity and the final answer are detectable at the last token in the three behaviour groups](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-2.webp)

The two failure groups look different, which is the useful part.

In the **incorrect** group, $e_2$ rarely reaches $t_2$, and when it does it arrives around layer 21 of 32. There is little depth left to run the second hop. The paper calls this propagation failure.

In the **inconsistent** group, $e_2$ does reach $t_2$ in most cases, yet $e_3$ is detectable in only 22.7 percent. The authors read this as a weak signal that fails to trigger $F_2$.

One detail cuts against the clean story. On Qwen2.5-7B, $e_2$ is detected at $t_2$ in 52.9 percent of correct cases but 63.7 percent of inconsistent ones. The bridge entity is more often visible there when the model fails. So detectability at $t_2$ is neither necessary nor sufficient on that model, and "weak signal" is a hypothesis that PatchScopes detection rates do not measure.

## Technique 2: testing the two failure types with patches

Detection is correlational. To check causality, the authors patch and see whether the answer recovers. Three interventions are tested.

- **Back-patch $t_1$:** copy a later-layer state at $t_1$ into an earlier layer at $t_1$. This gives the first hop more computation depth.
- **Back-patch $t_2$:** the same move at the last token.
- **$t_1$ to $t_2$:** copy the state from the first-hop position directly to the last token, which routes the bridge entity by hand.

Picture it on the relay. Back-patching lets a runner repeat a stretch with a second chance to get a good grip. Cross-patching skips the handover and places the parcel on the second runner's desk.

![Success rates of the three patching interventions on inconsistent and incorrect cases for LLaMA and Qwen](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-fig2.webp)

*Figure 3 from Yao et al. (2025): intervention success rates on failed multi-hop cases.*

Reading the values off the figure:

| Success rate (%) | Back-patch $t_1$ | Back-patch $t_2$ | $t_1$ to $t_2$ |
| --- | --- | --- | --- |
| LLaMA inconsistent | 47.0 | **63.7** | 41.2 |
| LLaMA incorrect | 35.7 | 49.2 | **58.2** |
| Qwen inconsistent | 60.3 | **64.2** | 52.1 |
| Qwen incorrect | 29.2 | 37.9 | **60.2** |

The pattern holds on both models. Inconsistent cases respond best to amplification at $t_2$. Incorrect cases respond best to manual routing from $t_1$ to $t_2$.

That double dissociation is the strongest evidence in the paper. If the two groups were just "hard" and "harder", one intervention would win in both.

A caution is mine, not the paper's. The text does not say how a "success" is counted across source and target layers. If a case counts as repaired when any layer pair works, the rate is an upper bound, and a random-vector patch control would be needed to size the floor. No such control is reported.

## Technique 3: why layer-local editing misses the circuit

### The intuition

A light switch wired to one room does nothing for a lamp in another room. An edit that only fires when a particular pattern appears at a particular depth does nothing if the pattern appears somewhere else.

### The unified form

The paper groups two editing families. **ROME** and **MEMIT** change MLP weights in early or middle layers. **WISE** adds parameters in later layers. Both are written as one equation for the feed-forward (FFN) output:

$$
\mathrm{FFN}_{out}(x) = \underbrace{W x}_{\text{original}} + \underbrace{G(x)\,\delta(x)}_{\text{edit}}
$$

$$
G(x) = \begin{cases} 1, & x \in e_{in} \\ 0, & \text{otherwise} \end{cases}
$$

Every symbol:

- $x$ is the input vector to that layer's feed-forward block, one vector per token position.
- $W$ is the original weight matrix.
- $G(x)$ is a gate that switches the edit on for inputs representing the edited entity, written $e_{in}$.
- $\delta(x)$ is the edit term. For ROME-style methods $\delta(x) = \Delta x$, where $\Delta$ is a weight update. For WISE-style methods $\delta(x) = (W' - W)x$, where $W'$ is the newly added weight.

The binary gate is an idealisation. A ROME update is a rank-one matrix whose effect scales with how much $x$ overlaps the key, and WISE uses an activation score against a threshold, which the appendix writes as a norm compared with $\epsilon$. The argument only needs the gate to be specific to an input at a depth, which both satisfy.

### A worked micro-example

Take LLaMA3-8B-Instruct. The appendix says ROME edits layer 5.

Case A: the edited fact is the **second** hop. The fact is (United States, capital, ...). The gate at layer 5 needs $x$ to look like "United States". In a two-hop question, "United States" is never written. It has to be computed as $e_2$, and Table 1 puts the mean first detection at $t_1$ at layer 6.3 for correct cases. At layer 5 there may be nothing for the gate to match, and the old capital comes out. The layer comparison is my illustration, not an experiment in the paper.

Case B: the edited fact is the **first** hop, edited late. WISE leaves early layers untouched, so they build the **old** $e_2$. The second hop runs on that stale value. By the time the late gate fires, the answer path already used the wrong country.

![Two layer stacks showing an early-layer edit that never fires and a late-layer edit that arrives after the stale bridge entity was used](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-3.webp)

*Author's sketch. The layer positions are schematic, not measured.*

Table 7 gives a direct check. It reports accuracy by the position of the edited fact in the question.

| Method | LLaMA3 first hop | LLaMA3 second hop | Qwen first hop | Qwen second hop |
| --- | --- | --- | --- | --- |
| ROME (early edit) | 16.66 | 7.81 | 10.57 | 8.33 |
| WISE (late edit) | 49.85 | 67.36 | 8.33 | 33.59 |

ROME drops when the fact sits at the second hop, and WISE drops when it sits at the first. That matches both predictions, although ROME is low in both positions.

The appendix also plots the rank of the new answer token layer by layer after editing one fact ("the official language of Japan is Japanese, changed to Korean"). MEMIT keeps the gradual mid-to-late processing of the original model and brings it earlier. WISE produces a sharp drop at layer 29.

![Rank of the target answer token across layers for the original model, MEMIT and WISE](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-fig4.webp)

*Figure 6 from Yao et al. (2025): a late WISE edit changes the answer abruptly at one layer, while MEMIT changes it gradually.*

## Technique 4: CaKE, circuit-aware data plus LoRA

### The intuition

A student who memorises "Japan" as a flashcard can recite it. A student who has to use Japan to solve puzzles knows where to put it in the middle of a chain. CaKE gives the model puzzles, not flashcards.

### The data

For each edited fact, say PersonX changes citizenship from Switzerland to Japan, the authors generate three kinds of context:

1. **Original narrative.** Plain statements such as "PersonX is a citizen of Japan", with paraphrases.
2. **Late-layer knowledge integration.** The fact is read out later in a puzzle: "Suppose {random_entity_1} wears red clothes, {random_entity_2} wears blue clothes, and {PersonX} wears green clothes. The country of citizenship of the person in green is:" with answer Japan.
3. **Reasoning circuit enhancement.** The fact must be used as a bridge: "In a book about countries, Japan is mentioned on page 6 of the book, while China is mentioned on page 72. On which page of the book is the country of citizenship of the {PersonX} shown?" with answer 6.

![Three example training cards built from a single edited citizenship fact, showing which circuit skill each one exercises](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-4.webp)

The colours and page numbers are temporary features attached to entities only for the prompt. The authors add them so no extra real-world knowledge leaks into the test set.

They write one template set per relation type and ask GLM-4-plus to generate variants, three samples per category for each edited fact. Appendix A lists a total of about 10 million tokens for 7,867 samples, roughly 20 dollars, or about 0.002 dollars per edit.

### The training

The model is fine-tuned with LoRA on this set $D$, with adapters on the FFN modules. LoRA (low-rank adaptation) freezes the original weights and learns a small low-rank correction. The loss is the usual cross-entropy on the target answer tokens:

$$
\mathcal{L} = \mathbb{E}_{(x,y)\in D}\Big[ -\sum_{t=1}^{|y|} \log p(y_t \mid x, \theta_{LoRA}) \Big]
$$

- $x$ is the prompt and $y$ the desired answer sequence.
- $y_t$ is the $t$-th token of $y$, and $|y|$ is its length in tokens.
- $\theta_{LoRA}$ are the only trainable parameters.
- $p(\cdot)$ is the model's predicted probability for the next token.

In the appendix, rank is 8, `lora_alpha` is 32, learning rate is 1e-4, batch size is 4, and the epoch list is 40, 50, 60. The list suggests a search, though the text does not say how the value was chosen.

The mechanism, restated in the paper's terms: the puzzles put gradient on parameters at several depths, so $F_1$ and $F_2$ can both use the new value. No single layer is chosen in advance. This is the contrast with ROME, where the layer is picked first.

In pseudocode:

```python
for k in edited_facts:              # k = (entity, relation, old, new)
    D += paraphrases_stating(k.new)
    D += late_readout_puzzles(k, n=3)  # read the new value out at a late step
    D += bridge_puzzles(k, n=3)        # use the new value to reach a second answer
train_lora(model.ffn_modules, D, rank=8, loss=cross_entropy)
```

### When it breaks

Three limits follow from the construction.

- The training set must be generated per edit, by another LLM, from relation templates. An edit with no template has no puzzles.
- The evaluation is factual multi-hop. The authors state that other domains such as long-form mathematics, and chain-of-thought settings, are left for later work.
- It is a fine-tune, so edits can interfere as they accumulate. Table 9 shows that below.

## Results

The benchmark is **MQuAKE**, where edited facts are tested through 2 to 4 hop questions. The authors use MQuAKE-CF-3k, a v2 variant, and the time-aware MQuAKE-T. **H-Acc** is hop-wise accuracy (each step answered right) and **MAcc** is multi-hop accuracy. An answer counts if the ground truth appears in the generated text.

LLaMA3-8B-Instruct, MAcc (Table 2):

| Method | CF | CF-v2 | T |
| --- | --- | --- | --- |
| AdaLoRA | 27.6 | 24.6 | 66.0 |
| WISE | 24.0 | 21.0 | 62.9 |
| MeLLo (retrieval in the prompt) | 16.1 | 16.0 | 50.1 |
| ROME | 17.6 | 15.5 | 8.4 |
| MEMIT | 11.5 | 10.0 | 3.7 |
| AlphaEdit | 10.1 | 8.5 | 1.0 |
| IFMET (authors' re-implementation) | 23.2 | 36.5 | 46.1 |
| **CaKE** | **57.3** | **57.1** | **81.4** |

On Qwen2.5-7B-Instruct, CaKE scores 61.4, 63.05 and 87.8, against a best competitor of 25.7, 24.5 and 56.5 in the same three columns. On LLaMA3-70B-Instruct the only comparisons are LoRA and MeLLo: LoRA reaches 53.2, 50.2 and 90.6, CaKE reaches 65.4, 63.3 and 94.6.

Across all nine model and dataset columns, CaKE beats the best listed competitor by 22.3 points on average. That number is computed by me. It is consistent with the abstract's claim of about 20.

Hop-wise accuracy tells the other half of the story. On LLaMA3-8B, ROME reaches 86.8 on H-Acc on CF against 17.6 on MAcc. CaKE reaches 90.6 and 57.3. The gap between "knows each step" and "chains the steps" shrinks but stays large.

Two small mismatches: the text reports CaKE at 57.3, 57.2 and 81.5, while Table 2 reads 57.3, 57.1 and 81.4. The text also says MEMIT and ROME exceed 80 percent on single-hop questions, but Table 2 shows MEMIT on LLaMA3 at 74.0 on CF-v2.

### The case study, and the logits

For the Eddie Mathews question, CaKE answers London. MEMIT answers Moscow, AlphaEdit answers Birmingham, and LoRA answers "not known". The authors then track the logits of $e_2$ and $r_2$ at $t_2$ across layers.

![Bridge entity and relation logits at the last token position across layers for CaKE, LoRA, AlphaEdit and MEMIT](/imgs/blogs/cake-circuit-aware-editing-enables-generalizable-knowledge-learners-fig3.webp)

*Figure 5 from Yao et al. (2025): logits of the bridge entity and second relation at the last token, per editing method.*

The paper's claim is that CaKE gives a stronger bridge-entity signal than AlphaEdit and MEMIT, and a more prominent relation signal. This reads as an illustration on a case, not a population statistic. There is no averaged version of the Table 1 measurement taken after editing, which is the most direct test of "CaKE rebuilds the circuit".

### Locality and cost

Editing should not damage unrelated ability. On CSQA, BBH, MMLU and GSM8k, CaKE stays within about one point of the unedited LLaMA3-8B, with GSM8k slightly up (76.04 against 75.20). ROME loses up to 6.5 points (BBH). On Qwen2.5-7B, CaKE is at or above the unedited model on three benchmarks and 0.04 points below it on MMLU.

| Method | Seconds per edit | Peak memory |
| --- | --- | --- |
| ROME | 2.71 | 20.68 GB |
| MEMIT | 30.11 | 24.42 GB |
| WISE | 76.01 | 21.37 GB |
| AlphaEdit (FP32) | 17.60 | 38.80 GB |
| **CaKE** | 43.54 | **18.52 GB** |

CaKE uses the least memory. It is slower than MEMIT by about 45 percent (my arithmetic), so the paper's "comparable editing times" is generous.

Scaling in the number of edits is where the picture tightens. Table 9:

| Method | 10 edits | 100 edits |
| --- | --- | --- |
| MEMIT | 16.0 | 12.5 |
| IFMET | 27.5 | 19.5 |
| AlphaEdit | 12.7 | 7.5 |
| **CaKE** | **59.0** | **34.5** |

CaKE still leads, but its score falls by about 42 percent from 10 to 100 edits (my arithmetic). The appendix does not say which model or dataset the table uses.

## Critique

**What is strong.** The failure taxonomy is concrete and testable. The double dissociation in the patching experiment links two failure groups to two different repairs. The position breakdown in Table 7 matches what the gating argument predicts.

**The baseline I want most is missing for 8B.** The paper says CaKE improves over "baseline LoRA tuning methods that simply incorporate the raw knowledge". In the 8B and Qwen tables there is no plain LoRA row, only AdaLoRA. The 70B table has LoRA, and there its MAcc of 53.2, 50.2 and 90.6 already sits close to CaKE. On MQuAKE-T the margin is 4 points.

If plain LoRA on the 8B model scored in the forties, most of the gain would come from LoRA fine-tuning and little from circuit-aware data. The tables cannot tell us.

**No ablation of the data design.** The method has two named puzzle types, late-layer integration and circuit enhancement. Neither is removed in any experiment. Nothing shows that three samples per category is the right count, although the text says experiments show it is sufficient.

**The circuit argument is not closed after training.** CaKE is motivated by propagation failure and weak signals. The paper does not rerun the Table 1 detection rates or the Figure 3 patching on the edited model. If CaKE repairs the circuit, the fraction of $e_2$ detected at $t_2$ should rise and patching should stop helping.

**The test format resembles the training format.** Circuit-enhancement puzzles ask the model to chain one fact into another lookup. MQuAKE also asks the model to chain facts. Ad-hoc features remove content leakage, but the training still teaches the "use this fact as a step" skill that the benchmark measures.

**Circuit language is loose.** The paper's "circuit" is a three-phase description tested at two token positions. There is no identification of the attention heads that move $e_2$, and no edge-level pruning. For a stricter standard of circuit claims, compare [hypothesis testing the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) or [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models). The authors list finer-grained components as future work.

**What would change my mind.** I would believe the circuit-aware data is the active ingredient if a plain-LoRA control with matched token count on LLaMA3-8B stayed far below 57, and if removing each puzzle type cost accuracy on the hop position it targets. I would drop the propagation story if the bridge-entity detection rate at $t_2$ did not rise after CaKE training.

## What to take away

- An edit can pass a single-hop test and still fail every question that uses the fact as a step. Test with multi-hop queries.
- Failed two-hop answers come in at least two shapes: the bridge entity never arrives, or it arrives and does not drive the second hop.
- A gate tied to one depth is brittle when the entity it looks for is computed rather than written.
- Training on usage of a fact, not only statements of it, is a cheap idea worth trying. Run a plain-fine-tune control before crediting the cleverness.

This fits a wider thread on how models decide whether they know something, covered in [entity recognition and hallucination](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models).

## References

- Yunzhi Yao, Jizhan Fang, Jia-Chen Gu, Ningyu Zhang, Shumin Deng, Huajun Chen, Nanyun Peng. [CaKE: Circuit-aware Editing Enables Generalizable Knowledge Learners](https://aclanthology.org/2025.emnlp-main.572/). EMNLP 2025, pages 11366 to 11382. This post is based on the ACL Anthology PDF.
- Code and data: [github.com/zjunlp/CaKE](https://github.com/zjunlp/CaKE).
- Related on this site: [reasoning circuits in language models](/blog/paper-reading/ai-interpretability/reasoning-circuits-in-language-models-a-mechanistic-interpretation-of), [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models).
