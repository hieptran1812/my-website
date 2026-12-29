---
title: "The Skill Gap Lives in Two Heads: Gather-and-Aggregate Retrieval in Transformers and Mamba"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a pair of heads, one that summarizes each chunk of the prompt and one that picks the right summary, carries in-context retrieval in both Transformers and state-space models, why the SSM version is blurrier, and what that means for MMLU and hybrid design."
tags: ["paper-reading", "interpretability", "gather-and-aggregate", "retrieval-heads", "state-space-models", "mamba", "hybrid-models", "mmlu", "circuits", "icml-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Understanding the Skill Gap in Recurrent Language Models: The Role of the Gather-and-Aggregate Mechanism"
  authors: "Aviv Bick, Eric P. Xing, Albert Gu"
  venue: "ICML 2025 (PMLR 267)"
  url: "https://proceedings.mlr.press/v267/bick25a.html"
---

> [!tldr]
> - **Claim.** Transformers and state-space models (SSMs such as Mamba) retrieve information from their prompt with the same two-step circuit. A **Gather Head** squeezes each chunk of the prompt (say, one answer option) into its last token. A later **Aggregate Head** reads those summaries from the answer position and picks one.
> - **Why it matters.** The well-known Transformer vs SSM gap on retrieval-heavy benchmarks is not spread across the whole network. It sits in a handful of heads. In a pruned Llama-3.1-8B, switching off one of two heads drops MMLU from 66% to 25%, which is chance.
> - **The surprise.** MMLU barely needs knowledge for these models. A Llama cut down to about half its layers keeps a 66% MMLU score while its knowledge-task score has collapsed. MMLU mostly measures whether the retrieval circuit works.
> - **Where it is thin.** Most evidence comes from three 7B to 8B models and from zero-ablation, a blunt tool. The "SSM heads are blurrier" story is shown with attention maps, not measured. Several numbers in the text do not match the paper's own tables.

I read the arXiv v2 (June 2025) of this ICML 2025 paper. Section and table numbers below refer to that version.

## The puzzle: same knowledge, worse MMLU

State-space models compress everything they have read into a fixed-size state. That is what makes them cheap at long context, and it is also why they struggle to copy a phone number from five paragraphs ago. Prior work showed this in toy settings and black-box evaluations. Nobody had opened the models to see *where* the weakness lives.

MMLU is the cleanest place to look. Mamba-style models match Transformers on many knowledge benchmarks, yet trail on MMLU unless trained much longer. The format is the clue. MMLU does not score the likelihood of a full answer text. It asks the model to output a letter (A, B, C, D), so the model has to find which option it believes and then retrieve the letter attached to it.

That is a retrieval task wearing a knowledge costume. ARC, PIQA, HellaSwag and friends, which the paper bundles as **knowledge-focused tasks**, instead score each full answer string, so no pointer back into the prompt is needed. If the MMLU gap is a retrieval gap, the retrieval machinery should be findable. The paper goes looking, bottom up.

## Step 1: chop layers off the end

The first experiment is crude and convincing. Take Llama-3.1-8B, remove layers from the top one at a time (each layer's mixer plus its MLP), and evaluate the shrunken model on MMLU and on the knowledge tasks. Residual connections keep information flowing, so a truncated model still produces outputs.

![Figure 2 from Bick, Xing and Gu (2025): Llama-3.1-8B performance on knowledge tasks and MMLU as layers are pruned from the end](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-fig2.webp)

The two curves do very different things. Knowledge-task accuracy slides down steadily as layers go. MMLU stays flat, then falls off a cliff at one specific layer. The paper reports the same shape for Llamba-8B (a Mamba-2 model distilled from Llama) and Falcon-Mamba-7B (a pure Mamba-1 model).

Two readings follow. First, the cliff says one layer holds a skill that MMLU needs and the knowledge tasks do not. Second, the flat part says MMLU tolerates a large knowledge loss. The caption makes the striking version explicit: about 30% of the full model's knowledge-task score is enough to reach a near state-of-the-art MMLU score.

The paper calls the smallest model before the cliff the **minimal model**. For Llama it keeps layers up through 17, which is where all the action happens next.

## Step 2: two layers, then two heads

On the minimal model the authors switch from cumulative pruning to leave-one-out: remove one layer, measure, put it back. Now the last *two* layers both matter. Dropping either one crushes MMLU while barely touching the knowledge tasks. In Llama these are layers 16 and 17.

Then they zoom in to heads. Inside those two layers they zero out heads one at a time, keep only the ones whose removal hurts MMLU, and delete every other head in both layers. What survives in Llama is exactly one head per layer: head 22 of layer 16 (L16H22) and head 24 of layer 17 (L17H24).

| Heads kept in L16 | Heads kept in L17 | MMLU (%) | Knowledge tasks (%) |
| --- | --- | --- | --- |
| 22 | 24 | 66.32 | 39.09 |
| none | 24 | 24.36 | 39.18 |
| 22 | none | 25.59 | 39.21 |
| none | none | 25.56 | 39.21 |

*Table 1 of the paper, Llama-3.1-8B minimal model, all heads in layers 0 to 15 kept.*

Read the right column first. Knowledge accuracy does not move at all, to within 0.12 points. Then the MMLU column: both heads together give 66%, and removing either one alone gives chance. Neither head is useful without the other. That is the signature of a two-stage circuit, not two redundant retrieval heads.

The same experiment on the two SSMs gives the same qualitative answer, with a twist that turns out to be the paper's main point.

![Grouped bars of MMLU accuracy for Llama-3.1-8B, Llamba-8B and Falcon-Mamba-7B minimal models with both critical heads kept, the Gather head removed, the Aggregate head removed, or both removed, against a 25% chance line](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-4.webp)

In Llama the collapse is total: either removal lands at chance. In Llamba-8B, removing one stage leaves 38% to 42%, and in Falcon-Mamba-7B 36% to 39%. The SSMs also need more heads to begin with: Llamba keeps one head in the first critical layer and two in the second, and Falcon-Mamba keeps several Mamba-1 channels in each. Hold onto that softer, more distributed pattern. It comes back in the mechanism.

## Step 3: is this really retrieval?

A pair of heads that rescues MMLU could be doing something MMLU-specific, such as formatting letters. To test whether they retrieve in general, the authors build a synthetic **KV-Retrieval** task with no world knowledge in it:

```
Memorize the following dictionary:
present:50
institute:0
scallops:84
neuropsychiatry:67
The value of the key 'scallops' is
```

They vary the dictionary size across 55 configurations, 1,000 samples each, and evaluate the full (unpruned) Llama-3.1-8B three ways: intact, with L16H22 removed, and with L17H24 removed.

![Figure 4 from Bick, Xing and Gu (2025): KV-Retrieval accuracy of Llama-3.1-8B across dictionary sizes, intact versus with the Gather or Aggregate head removed](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-fig4.webp)

At 20 key-value pairs the intact model scores 85.6%. Removing the layer-16 head drops it to 76%, and removing the layer-17 head drops it to 62%. Two things stand out. Retrieval suffers more from losing the second head, and that head's importance grows as the dictionary grows. A head that matters more the more items there are to choose between is behaving like a selector.

The full model does not collapse to zero because other heads partly cover. Pruning strips away those backups, which is why the clean 66% to 25% result needs the minimal model.

## The mechanism: Gather, then Aggregate

Here is the paper's interpretation of what those two heads do, which extends the "Content Gatherer" and "Correct Letter" heads that Lieberum et al. found in Chinchilla-70B.

### A common language for attention and SSMs

To compare a Mamba layer with an attention head, the paper leans on a now-standard view (developed in the [Mamba-2 state-space duality](/blog/paper-reading/large-language-model/mamba-2-state-space-duality) work): any causal sequence mixer can be written as a lower-triangular matrix that says how much each output position takes from each input position. The paper calls these **Temporal Mixing Heads**:

$$
y_t \;=\; \sum_{s \le t} M_{t,s}\, v_s
$$

Here $x_s$ is the residual-stream vector at position $s$, $v_s$ is a value vector computed from $x_s$, $y_t$ is the head's output at position $t$, and $M_{t,s}$ is the mixing weight from position $s$ to position $t$. For softmax attention, $M = \mathrm{softmax}(QK^\top / \sqrt{d})$ with a causal mask, so each row is an arbitrary probability distribution. For a selective SSM such as Mamba-2, the matrix has a forced structure:

$$
M_{t,s} \;=\; C_t^\top \Big( \prod_{k=s+1}^{t} a_k \Big) B_s
$$

where $B_s$ writes position $s$ into the state, $C_t$ reads the state at position $t$, and $a_k$ (between 0 and 1) is the decay gate applied at step $k$. The weight on an old token is the product of every decay between then and now. Hold that product in mind; it explains the blur later.

### Gather: summarize each segment into its last token

**Problem.** Downstream, the model wants to compare whole answer options, not scattered sub-word pieces like "Access" and "Point".

**Analogy.** A teacher has each group write its answer on one index card and pin it at the end of the row. Now the grader only has to look at four cards.

**Mechanism.** In the Gather Head, each option's final newline token attends to the tokens of its own line. Writing $S_j$ for the token positions of option $j$ and $e_j$ for the position of its closing newline, the head writes

$$
g_{e_j} \;=\; \sum_{s \in S_j} M^{G}_{e_j, s}\, v_s
$$

into the residual stream at $e_j$. After this layer, the newline after "B. Access Point" carries a compressed representation of "Access Point". The paper shows this pattern as blocks along the diagonal of the Gather Head's attention map in Figure 1(a) below.

### Aggregate: pick the right summary

**Problem.** The answer position must output one letter. It needs to fetch the single option the model believes, not a mixture.

**Mechanism.** In the next layer, the Aggregate Head attends from the final "Answer:" position to the summary tokens:

$$
y_{\text{ans}} \;=\; \sum_{j=1}^{4} M^{A}_{\text{ans},\, e_j}\; g_{e_j} \;\approx\; g_{e_{j^\star}}
$$

where $j^\star$ is the option the model judges correct. When one weight $M^{A}_{\text{ans}, e_{j^\star}}$ is close to 1 and the others close to 0, the sum behaves like an argmax that copies the chosen summary, letter included, to the output. The paper notes this "sparse linear combination" resembles the select-and-copy heads described by Tulchinskii et al.

![Annotated token grid showing the Gather head collecting each option's tokens into its newline token, then the Aggregate head putting most of its weight on option B's newline from the Answer position](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-1.webp)

**Tiny worked example.** Suppose each summary $g_{e_j}$ encodes "this is option letter L, and its content scores c" with scores A 0.1, B 0.9, C 0.2, D 0.1. If the Aggregate Head puts weights 0.06, 0.84, 0.05, 0.05 on the four newlines (illustrative numbers, mine), the output is dominated by B's summary and the model emits "B". If the weights flatten to 0.2, 0.4, 0.2, 0.2, the letter signal at the output is a smear of all four, and the unembedding has to guess.

Here are the real heads in Llama doing exactly this:

![Figure 1 from Bick, Xing and Gu (2025): attention maps of the Gather Head L16H22 and the Aggregate Head L17H24 of Llama-3.1-8B on a multiple-choice question](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-fig1.webp)

**When it fails.** Even in Transformers it is not clean. Both heads leak some weight to attention sinks (tokens like the beginning of sequence that soak up spare attention). And the paper's caveat in Section 3.6 matters: the two stages need not be in adjacent layers. When they are separated, layer pruning is a poor detector and you need activation patching instead.

### The sufficiency test: masks

Ablation shows the heads are *necessary*. To argue they are *sufficient*, the authors prune each model to its minimal form, keep only the suspected G&A heads in the final two layers, and then constrain their attention at runtime. Gather Heads may only look within their own segment; Aggregate Heads may only look at the segment-final summary tokens.

Under these masks, all three models (Llama, Llamba and Falcon-Mamba) match their unmasked minimal-model MMLU accuracy. If anything outside the hypothesized pattern were doing real work, the masks would have broken it. That is the strongest single piece of evidence that SSMs, with no attention at all, implement the same two-stage algorithm.

## Why the SSM version is weaker

Same algorithm, worse execution. The paper's account of the gap has three parts.

### 1. The patterns are blurry

![Figure 5 from Bick, Xing and Gu (2025): Gather Heads (top) and Aggregate Heads (bottom) in Llama-3.1-8B, Llamba-8B and Falcon-Mamba-7B](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-fig5.webp)

In Llama, both maps are sharp: crisp blocks for Gather, a few bright dots for Aggregate. In Llamba and Falcon-Mamba, the same roles show up but smeared. Gather leaks across segment boundaries, and Aggregate does hit the right summary tokens but also lights up their neighbours, which adds noise to the copied vector.

![Two heatmap strips comparing an Aggregate head's attention row: the Transformer concentrates on option B's newline, while the SSM spreads weight onto neighbouring tokens (illustrative values)](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-2.webp)

Why would that be? The paper says "the continuous nature of SSM hidden states" blurs boundaries. Here is my reading of it through the structured-matrix formula above, which is an interpretation and not something the paper derives. In an SSM, the weight from token $s$ to position $t$ is a product of decays $a_k$. Neighbouring tokens $s$ and $s+1$ share all but one factor of that product, so their weights tend to be similar unless the gate at one position swings hard. Attention has no such coupling: the softmax score for each position is computed independently, so a head can give 0.9 to one token and nearly nothing to the token next to it. A sharp one-hot row is natural for attention and costly for a decaying recurrence.

### 2. SSMs spread the job across more, weaker heads

The paper gives three observations in Section 5.2:

| Model | Aggregate heads needed | Share of model's MMLU recovered |
| --- | --- | --- |
| Llama-3.1-8B minimal | 1 | 98% |
| Llamba-8B minimal (Mamba-2) | 2 | 95% |
| Falcon-Mamba-7B minimal (Mamba-1) | 4 | 86% |

*From Section 5.2 of the paper.*

Llamba was distilled from Llama with MOHAWK and places its G&A heads at the same layers (16 and 17). But where Llama has two clearly effective heads in layer 17, Llamba's strongest is only moderately effective and the rest have small individual effects. The work is distributed. The most telling evidence is the ablation curve on the full models, which I plot from the paper's Table 2:

![Line chart of MMLU, as a percent of the intact score, as G&A heads are disabled in Llama-3.1-8B, Llamba-8B and Zamba2-7B, with Llama's knowledge-task score as a dashed reference](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-3.webp)

Llama-3.1-8B loses 44% of its MMLU score after 20 heads go, while its knowledge score drops only 5.4%. Llamba-8B keeps over 95% of its MMLU even after 30 heads are removed. That looks like robustness, but read it the other way: no single SSM head is strong enough to matter alone, so you have to remove many to find the circuit. Redundancy here is a symptom of weak components, not a virtue.

### 3. Hybrids hand Aggregation to attention

If attention is the better tool for aggregation, then a hybrid model trained from scratch should learn to route aggregation through its few attention layers. The authors test Zamba2-7B, which interleaves Mamba-2 layers with two shared attention blocks (a 6:1 ratio).

They pick nine attention heads important for MMLU (seven in layer 47, two in layer 59) and disable *only* their last attention row, the row the answer position uses, leaving all Mamba layers untouched. That surgical cut is meant to kill aggregation while sparing gathering and ordinary context mixing. MMLU falls from 64.3% to 34.9%, and the knowledge tasks hold at about 70%.

The paper calls this a 4× drop relative to chance. Checking that myself:

$$
\frac{64.3 - 25}{34.9 - 25} \;=\; \frac{39.3}{9.9} \;\approx\; 3.97
$$

So the above-chance margin shrinks about fourfold (author-computed check, consistent with the paper). The Mamba layers in Zamba2 had every chance to carry aggregation, and evidently did not.

## Surgery: put one attention head back

The most practical experiment is a reverse transplant. The authors distill Llamba-8B layer by layer from Llama: each Mamba-2 block gets the teacher's previous-layer output as input and is trained to match the teacher's next-layer output in L2, with no end-to-end alignment afterward. The resulting model recovers 64% on knowledge tasks against Llama's 69%, but only 33% on MMLU against Llama's 67%.

Then they swap each Llamba layer back to its original Llama attention layer, one at a time, with no fine-tuning, and measure MMLU.

![Figure 7 from Bick, Xing and Gu (2025): MMLU of the distilled Llamba-8B when each single layer is replaced by its Llama-3.1-8B counterpart](/imgs/blogs/understanding-the-skill-gap-in-recurrent-language-models-the-role-of-the-gather-fig7.webp)

Almost every swap does nothing or hurts. Layer 17 is the exception: MMLU jumps from 33% to 50%. Going finer, restoring only head L17H24 inside an otherwise-SSM layer gives 44%, and adding L17H27 brings it to 50%. Two attention heads out of 1,024 recover about half of the distilled model's MMLU deficit.

| Change to distilled Llamba-8B | MMLU (%) |
| --- | --- |
| None (layer-wise distilled SSM) | 33 |
| Restore L17H24 only | 44 |
| Restore L17H24 and L17H27 | 50 |
| Restore all of layer 17 | 50 |
| Original Llama-3.1-8B | 67 |

*From Section 5.4 of the paper.*

The design advice follows directly. When training a hybrid from scratch, place attention in the middle of the network, where G&A heads keep appearing (layers 16 and 17 of 32 in Llama and Llamba, layers 35 and 36 of 64 in Falcon-Mamba). When distilling from a Transformer, find the strong G&A heads first and keep those layers as attention.

## Beyond MMLU

MMLU is unusual because retrieval alone can carry it. On most benchmarks, retrieval and knowledge are entangled, so pruning a model to its minimal form wrecks everything and hides the effect. Section 6 flips the method: keep the full model, rank heads by how much removing each one hurts KV-Retrieval (Table 5 lists the top 50 per model), then disable the top 10, 20, 30 and measure a range of benchmarks.

| Model | Heads off | MMLU | GSM8K | SWDE | BBH | Knowledge |
| --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | 0 | 68.1 | 27.3 | 90.8 | 45.1 | 68.5 |
| Llama-3.1-8B | 20 | 38.1 | 9.4 | 79.5 | 29.2 | 64.8 |
| Llamba-8B | 0 | 60.7 | n/a | 20.0 | 11.0 | 69.1 |
| Llamba-8B | 30 | 58.1 | n/a | 18.1 | 11.4 | 68.2 |
| Zamba2-7B | 0 | 65.1 | 60.5 | 91.7 | 33.0 | 70.6 |
| Zamba2-7B | 30 | 54.0 | 18.4 | 43.7 | 24.0 | 67.3 |

*Selected rows from Table 2 of the paper. GSM8K is omitted for Llamba models, which were not trained on math.*

Three patterns stand out. GSM8K is the most fragile metric in both Llama and Zamba2: math word problems need the model to keep pulling numbers back out of the question. SWDE, an information-extraction benchmark, separates hybrids from pure SSMs at baseline: 91.7 for Zamba2-7B against 20.0 for Llamba-8B. And knowledge accuracy barely moves anywhere, confirming that the ablations hit retrieval specifically.

Task format can amplify all of this. The same ARC-Challenge questions in a chat format, with content spread across dialogue turns, drop from 84.3% to 49.3% in Llama-3.1-8B when 20 G&A heads go. The standard multiple-choice version drops only from 54.9% to 47.3%. Same knowledge, more retrieval pressure, bigger hit.

## Critique

### What is strong

The bottom-up localization is clean and easy to reproduce: layer pruning, then leave-one-out, then per-head ablation, then a runtime mask that tests sufficiency. The masking result is what moves this from "these heads matter" to "this algorithm is what the model runs", and it holds for Mamba-1 and Mamba-2, which have no attention to mask in the usual sense.

The transplant experiment is the most actionable result in the paper. Recovering 17 MMLU points with two heads is a concrete argument for targeted hybrids, and it connects an interpretability finding to an architecture decision, which is rarer than it should be.

The MMLU reframing is also useful on its own. A half-size Llama with a broken knowledge score and a 66% MMLU is a strong warning against reading MMLU as a knowledge test for models at this scale.

### What is weak or unproven

- **Zero-ablation is blunt.** Zeroing a head's output pushes the residual stream off-distribution. Some of the collapse may be damage, not loss of function. Mean-ablation or activation patching would make the necessity claims tighter; the paper points to patching only for the non-adjacent case.
- **The blur is shown, not measured.** "Smoother attention" rests on visual inspection of heatmaps. An entropy or peak-weight statistic over many prompts would turn Figure 5 into evidence. My structured-matrix reading above is a hypothesis, not a result.
- **Few models.** Three main models at 7B to 8B, plus 3B siblings in Section 6. Llamba is distilled from Llama, so its G&A placement is inherited, not independently learned. Only Falcon-Mamba is a pure SSM trained from scratch.
- **Inconsistencies in the text.** Section 5.2 cites Table 5 for Llama's two strong layer-17 heads (L17H24 and L17H27), but neither appears in Table 5's top-50 list for Llama-3.1-8B. Section 3.4 says "just four Mamba-1 channels" reach 52.26% in Falcon-Mamba, while Table 4 lists four channels in each of the two layers, eight in total. The Section 5 overview says ablating "six heads" causes the 4× Zamba2 drop, while Section 5.3 describes nine. None of these change the conclusions, but they make exact replication harder.
- **Redundancy is ambiguous.** Llamba's slow decay under ablation is read as "many weak heads". It could also mean the KV-Retrieval ranking finds the SSM's retrieval heads less precisely, so the "top 30" includes many non-circuit heads.

### What would change my mind

If an entropy measurement over thousands of prompts showed SSM Aggregate Heads are as peaked as Transformer ones, the blur explanation would fall, and the gap would need another cause (perhaps the Gather side, or state capacity). Likewise, if a pure SSM trained much longer closed the MMLU gap *without* developing a single dominant Aggregate Head, the "a few strong heads are required" story would be wrong; that would mean distributed retrieval can work, it just takes more training.

## How this fits with other work

The finding sits naturally beside [Global Divergence, Local Convergence](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor), which found Mamba and Transformers build matching local representations despite different global geometry. Here the match is algorithmic: same circuit, different sharpness. It also echoes [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale), where the same small sets of heads keep reappearing. For the recurrence that makes the SSM version blurry, the [Mamba paper analysis](/blog/paper-reading/large-language-model/mamba-selective-state-spaces) walks through the selective scan.

It also refines Wu et al.'s Retrieval Heads: retrieval needs a coordinated pair, not independent heads. And it disagrees with Arora et al. (2025), who found different mechanisms in shallow synthetic models; the authors blame the setup gap.

## References

- Bick, A., Xing, E. P., and Gu, A. (2025). *Understanding the Skill Gap in Recurrent Language Models: The Role of the Gather-and-Aggregate Mechanism.* ICML 2025, PMLR 267. [proceedings.mlr.press/v267/bick25a.html](https://proceedings.mlr.press/v267/bick25a.html). arXiv version read for this post: [arxiv.org/abs/2504.18574](https://arxiv.org/abs/2504.18574) (v2).
- Code: [github.com/goombalab/Gather-and-Aggregate](https://github.com/goombalab/Gather-and-Aggregate)
- Lieberum, T., et al. (2023). *Does Circuit Analysis Interpretability Scale? Evidence from Multiple Choice Capabilities in Chinchilla.* [arxiv.org/abs/2307.09458](https://arxiv.org/abs/2307.09458)
- Wu, W., et al. (2024). *Retrieval Head Mechanistically Explains Long-Context Factuality.* [arxiv.org/abs/2404.15574](https://arxiv.org/abs/2404.15574)
- Dao, T., and Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms through Structured State Space Duality.* ICML 2024.
- On this site: [Mamba: selective state spaces](/blog/paper-reading/large-language-model/mamba-selective-state-spaces), [Mamba-2 and state-space duality](/blog/paper-reading/large-language-model/mamba-2-state-space-duality), [Global Divergence, Local Convergence](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor)
