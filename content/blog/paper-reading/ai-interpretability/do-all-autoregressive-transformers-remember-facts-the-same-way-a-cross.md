---
title: "Do All Autoregressive Transformers Remember Facts the Same Way?"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A careful read of an EMNLP 2025 causal-tracing study that finds early attention, not early MLPs, lighting up in Qwen, and what its own numbers do and do not show."
tags: ["paper-reading", "mechanistic-interpretability", "causal-tracing", "factual-recall", "knowledge-editing", "attention", "qwen", "llama", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Do All Autoregressive Transformers Remember Facts the Same Way? A Cross-Architecture Analysis of Recall Mechanisms"
  authors: "Minyeong Choe, Haehyun Cho, Changho Seo, Hyunil Kim"
  venue: "EMNLP 2025"
  url: "https://aclanthology.org/2025.emnlp-main.1448/"
---

> [!tldr]
> - **Claim.** In GPT-2 and LLaMA models, the causal effect for recalling a fact sits in early MLP layers, as earlier work found. In Qwen models (and DeepSeek-R1 distillations of Qwen), early **attention** layers also light up, and the authors argue attention is where much of the fact lives.
> - **Why it matters.** Knowledge-editing tools assume the MLP is the place to write. If that depends on the model family, the assumption should be tested per model.
> - **Most surprising number.** Cutting Qwen's most concentrated attention layer removes only 8.25% of the measured effect, while cutting its MLP layer removes 83.55%.
> - **Where it fails.** The evidence for "Qwen stores facts in attention" is mixed: restoration and knockout favour it, severing does not, and attention could be carrying the subject's identity rather than the fact.

This analysis uses the published ACL Anthology version (2025.emnlp-main.1448, 20 pages). The authors release code at the repository linked at the end. Numbers I computed myself are labelled "author-computed", meaning computed by me, not by the paper's authors. Numbers read off a plot are labelled approximate.

## The question

A language model that completes "The Eiffel Tower is located in" with "Paris" must hold that association somewhere in its weights. Interpretability work on GPT-style models answered "where" fairly concretely. [ROME](https://arxiv.org/abs/2202.05262) (Meng et al., 2022) traced the effect to MLP layers in the early-to-middle depth, acting at the last token of the subject. [Geva et al. (2023)](https://arxiv.org/abs/2304.14767) described a matching story: MLPs enrich the subject representation with attributes, and attention later moves the right one to the prediction position.

Those results came from one architecture family. Editing methods such as ROME and MEMIT build on them and write new facts into MLP weights. The paper by Choe, Cho, Seo and Kim asks whether the story holds for LLaMA, Qwen and DeepSeek, which differ in attention type, hidden size, tokenizer and training.

They evaluate 17 models and put four in the main text.

| Model | Layers | Parameters |
| --- | --- | --- |
| GPT-2-XL | 48 | 1.5B |
| LLaMA-3.2-1B | 16 | 1B |
| Qwen-2.5-1.5B | 28 | 1.5B |
| DeepSeek-R1-Distill-Qwen-1.5B | 28 | 1.5B |

The data is CounterFact, a set of subject-relation-object statements. The model sees only the subject and relation and must produce the object. For each model the authors sample 100 sentences that the model already gets right. All main analysis looks at the **last subject token** (the "Tower" position).

The paper has three experiments, each an intervention on the model's internal activations. Restoration asks "what is enough to bring the answer back?" Severing asks "what does that rescue depend on?" Knockout asks "what breaks if I delete this?"

## Technique 1: causal tracing by restoration

**The problem.** A model has thousands of intermediate vectors. Reading them tells you what is present, not what is used. To learn what is used, you have to change something and watch the output.

**The analogy.** A house has lost power. You flip breakers back on one at a time and see which one lights the kitchen. The breaker that restores the light is on the causal path.

**The mechanism.** Run the model three times.

1. **Clean run.** Feed the real prompt. Record every hidden state, attention output and MLP output.
2. **Corrupted run.** Add Gaussian noise to the subject's token embeddings, with scale $3\sigma_{sub}$, where $\sigma_{sub}$ is the standard deviation of subject embeddings in the dataset. The model no longer knows what the subject was, so the probability of the right object collapses.
3. **Restoration run.** Repeat the corrupted run, but overwrite one activation (one layer, one token position, one module type) with its value from the clean run.

![Worked toy example of causal tracing showing a clean run, a corrupted run and a run with one activation restored, with probability bars](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-1.webp)

**The math.** The score for one restored activation is the indirect effect:

$$
\mathrm{IE} = P_{*,\,\mathrm{clean}\,h_i^{(l)}}[o] - P_{*}[o]
$$

Here $o$ is the correct object token, $P_*[o]$ is its probability in the corrupted run, $h_i^{(l)}$ is the activation at token $i$ and layer $l$, and the first term is the probability of $o$ after that activation is restored to its clean value. Averaging over prompts gives the average indirect effect:

$$
\mathrm{AIE}(l, i, m) = \frac{1}{N}\sum_{n=1}^{N} \mathrm{IE}_n(l, i, m)
$$

where $m$ is the module type (hidden state, attention output or MLP output) and $N$ is the number of prompts. The second formula is my rewriting of the paper's definition in words.

**A tiny example (toy numbers, not from the paper).** Clean probability of "Paris" is 0.60. After corruption it is 0.05. Restoring the MLP output at the last subject token ("Tower") in layer 4 brings it to 0.35. The indirect effect is $0.35 - 0.05 = 0.30$. Restoring a different layer that brings it only to 0.07 scores 0.02.

**When it fails.** IE measures sufficiency under one particular damage. It says that, with everything else corrupted, this activation can rescue the answer. It does not say the information originates there. An activation that only forwards a clean signal scores as high as one that computes it.

### The restoration result

The heatmaps below are the paper's core evidence. Rows are token positions, columns are layers, and the three panels per model are hidden state, attention and MLP.

![Figure 2 from Choe et al. 2025: restoration effects by layer and token position for GPT-2-XL, LLaMA-3.2-1B, Qwen-2.5-1.5B and the DeepSeek-R1 Qwen distillation](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-fig1.webp)

Look at the "Last subject token" row in the blue attention column. GPT-2-XL and LLaMA are nearly blank there. Qwen-2.5-1.5B and its DeepSeek distillation show a solid block over layers 0 to about 5, then nothing until late layers at the final token.

The MLP column is not blank for Qwen either. By my reading of the colour scale, Qwen's early MLP cells at the last subject token are at least as dark as its early attention cells. So the accurate statement of the restoration result is that Qwen uses **both** modules early, while GPT-2 and LLaMA use mostly the MLP. The paper's own appendix says exactly this for the Qwen family: both modules contribute, primarily in early layers.

## Technique 2: severing, and why it disagrees

**The problem.** Restoring a hidden state rescues the answer through whatever that state feeds. Which downstream modules does the rescue need?

**The mechanism.** Start from the restored run, then force one module type (attention or MLP) to keep its corrupted output. If the indirect effect drops a lot, the rescue depended on that module. The paper follows the ROME design here and first looks at layers 0 to 15.

The wording matters. The paper says it replaces "only the activation of the target module" with its corrupted value, and its Table 2 severs single layers selected by concentration. ROME's version of this experiment freezes the module at all later layers. I could not tell from the text exactly which layers are frozen in the paper's Figure 3, and the released code would settle it.

![Figure 3 from Choe et al. 2025: severing effects across layers 0 to 15, comparing the restored hidden state effect with attention severed and with MLP severed](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-fig2.webp)

Read the orange bars (hidden state restored), blue bars (attention severed) and green bars (MLP severed). In all four models the green bars fall far below orange. In Qwen, the blue bars nearly equal orange from about layer 3 onward. Reading approximately from the plot, at Qwen's layer 4 the effect is near 20% restored, near 19% with attention severed, and only a few percent with the MLP severed.

At layers 0 to 2 the picture is different. Qwen's blue bar at layer 0 is roughly half the orange bar (about 6% against 11.5%, approximate). Attention severing does matter in the very first layers, then stops mattering.

So restoration says Qwen's early attention carries a large effect, and severing says the rescue survives without it. The paper calls this a discrepancy and investigates it with a concentration measure.

## Technique 3: the Gini coefficient over layers

**The problem.** "Attention matters in early layers" needs a number that can be compared across models with different depths.

**The analogy.** Economists use the Gini coefficient to measure inequality of income. Zero means everyone earns the same. A value near one means one person takes almost everything. Here the "people" are layers and the "income" is causal effect.

**The math.**

$$
G_{\mathrm{AIE}} = \frac{\sum_{i}\sum_{j} \left| \mathrm{AIE}'_i - \mathrm{AIE}'_j \right|}{2L \sum_{i} \mathrm{AIE}'_i}
$$

$L$ is the number of layers, and $\mathrm{AIE}'_i$ is the normalised effect aggregated at layer $i$. The paper does not say which token positions enter that aggregation.

**A tiny example (mine).** Take four layers with effects 0.2, 0.6, 0.1 and 0.1. The pairwise absolute differences sum to 1.6 over unordered pairs, so 3.2 over ordered pairs. The denominator is $2 \times 4 \times 1.0 = 8$. So $G = 0.4$.

**What the number can and cannot say.** Consider an idealised profile where $k$ of $L$ layers share the effect equally and the rest are zero. Then the formula reduces to

$$
G = 1 - \frac{k}{L}
$$

(author-computed). Six hot layers out of 28 give $1 - 6/28 \approx 0.79$, close to the roughly 0.77 the paper reports for Qwen attention. The Gini is also scale-free: multiply every effect by 0.1 and it does not move.

![Three strips of 28 layers showing that the Gini score depends on how many layers are hot and not on how strong they are](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-3.webp)

So a high attention Gini for Qwen says the hot attention block is **narrow**. It does not say the block is stronger than the MLP's, and it does not say facts are stored there. A short, faint block would score just as high.

The paper's Gini values (read approximately from its Figure 4) are:

| Model | Attention Gini (peak layer) | MLP Gini (peak layer) |
| --- | --- | --- |
| GPT-2-XL | about 0.48 (0) | about 0.52 (15) |
| LLaMA-3.2-1B | about 0.33 (8) | about 0.43 (3) |
| Qwen-2.5-1.5B | about 0.77 (4) | about 0.60 (4) |
| DeepSeek-R1-Distill-Qwen-1.5B | about 0.77 (4) | about 0.48 (5) |

The paper calls layer index 4 "the fourth layer", although its layers are numbered from 0, so it is the fifth.

### Severing the peak layers

The authors then sever only the peak layer of each module and report the drop in AIE (their Table 2).

| Model | Attention severed, drop | MLP severed, drop |
| --- | --- | --- |
| GPT-2-XL | 31.32% | 69.52% |
| LLaMA-3.2-1B | 10.82% | 89.40% |
| Qwen-2.5-1.5B | 8.25% | 83.55% |
| DeepSeek-R1-Distill-Qwen-1.5B | -0.14% | 83.60% |

![Paired bar chart of the share of indirect effect lost when the attention layer or the MLP layer with the highest concentration is severed](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-4.webp)

This table deserves a slow read, because it cuts against the headline. By severing, **GPT-2-XL is the model most dependent on its attention layer** (31.32%), and Qwen is among the least. The MLP drop divided by the attention drop is about 2.2 for GPT-2-XL and about 10 for Qwen (author-computed: 69.52/31.32 and 83.55/8.25). The layers differ per model, so this is not a clean head-to-head, but nothing here says Qwen leans on attention more than GPT-2 does.

The authors explain the small attention drop by redundancy: attention can route information along alternative paths, so cutting one layer leaves others, while MLPs act position by position and cutting one breaks the flow. That is a reasonable hypothesis. The paper does not test it, for instance by severing several attention layers at once and checking whether the effect then collapses.

## Technique 4: knockout with a semantic objects rate

**The problem.** Severing is a gentle intervention inside an already corrupted run. To see what a model needs on a normal input, delete a module's output and check what the model can still say.

**The mechanism.** Following Geva et al., zero the attention (or MLP) updates at the last subject token across a window of five consecutive layers, $\tilde{l} = l, \ldots, \min(l+4, L-1)$. Slide $l$ across the network. At each window, take the model's top 50 next tokens and count how many are sensible attributes of the subject.

**What counts as sensible.** For each subject, the authors retrieve Wikipedia paragraphs with BM25 (a classic keyword ranking), then keep the non-stopword tokens as a candidate set $O$. Instead of exact string matching, a generated token $t$ counts if a Sentence-BERT embedding of it is close to some candidate:

$$
O_\tau = \{\, t \in T \mid \exists\, o \in O,\ \mathrm{sim}(t, o) \ge \tau \,\}, \qquad \mathrm{ObjectsRate} = \frac{|O_\tau|}{|T|} \times 100
$$

$T$ is the set of top-50 tokens, $\mathrm{sim}$ is cosine similarity between embeddings, and $\tau = 0.7$ is the threshold, using the all-MiniLM-L6-v2 encoder.

**A tiny example (toy).** If 24 of 50 tokens clear the threshold, the objects rate is 48. Knock out an early window and only 7 clear it, so the rate is 14.

**When it fails.** The candidate set is built from co-occurring words, so it rewards topical relatedness, not the specific answer. A sentence encoder comparing single tokens is also a blunt instrument. The paper's appendix lists word pairs to justify 0.7 but reports no sensitivity sweep.

### The knockout result

![Figure 5 from Choe et al. 2025: objects rate as a sliding knockout window moves through attention or MLP layers for four models](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-fig3.webp)

This is the strongest support for the paper's claim. In the first window (layers 0 to 4), all values approximate from the plot:

| Model | No intervention | Attention knockout | MLP knockout |
| --- | --- | --- | --- |
| GPT-2-XL | about 48 | about 45 | about 30 |
| LLaMA-3.2-1B | about 49 | about 42 | about 29 |
| Qwen-2.5-1.5B | about 50 | about 15 | about 30 |
| DeepSeek-R1-Distill-Qwen-1.5B | about 34 | about 12 | about 18 |

For Qwen and its distillation, removing early attention hurts **more** than removing the early MLP. For GPT-2 and LLaMA it is the other way round. That reversal is real in the plot and is the paper's best result.

Two details narrow it. First, the attention damage recovers fast: by the second or third window the blue line is near the baseline. Second, the MLP damage in Qwen is broad, staying well below baseline for many windows, while the attention damage is a spike at the very start. So the claim "attention contributes more than MLP in Qwen" holds in the first window and reverses after it. The paper's introduction says Qwen attention modules "consistently" contribute more than MLPs. I do not read the Figure 5 curves that way.

## What could early attention be doing?

Attention at the last subject token reads **earlier tokens**, including the earlier pieces of the subject. An MLP reads only its own position. That asymmetry gives a second explanation the paper does not consider.

![Comparison of attention at the last subject token reading earlier subject tokens with an MLP that reads only its own position](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-2.webp)

Suppose "Eiffel Tower" arrives as several tokens. In early layers, attention can gather the earlier pieces into the last one, so that position knows it is looking at the Eiffel Tower rather than any tower. Restoring the clean attention output there hands back the subject's identity, even if the fact "is in Paris" is produced later by MLPs. Knocking it out leaves the model with an unresolved "Tower", and everything downstream degrades.

On this reading, early attention is a **detokenization step** (assembling word pieces into one concept), and the Qwen-GPT difference is about where each model does that assembly. That is still a real architecture-level difference, and it would matter for editing. But it is different from "Qwen stores facts in attention".

The authors test a related worry in Appendix D: maybe the pattern is an artifact of multi-token subjects. They build 100 single-token-subject prompts, paraphrased so all models make the same predictions.

![Figure 20 from Choe et al. 2025: restoration effects under the single-token subject setting for four models](/imgs/blogs/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross-fig4.webp)

Qwen's early attention block survives, which the authors read as an intrinsic property. Two things complicate that. With one subject token there are no earlier subject pieces to gather, yet attention at that position still includes the token's attention to itself and to the preceding context, so restoring it still hands back clean subject information. And in the same figure, by my reading, GPT-2-XL shows its **strongest attention cells** at the first token after the subject, over roughly layers 0 to 10. The appendix text says effects in GPT-2-XL and LLaMA remain concentrated in early MLP layers. That is true at the subject token, but not of the whole figure.

The paper's own explanation for the shift toward the following relation token is that a single-token subject leaves too little room to accumulate knowledge. That is offered as a hypothesis, without a separate test.

## Is it the architecture?

Appendix D asks which design choice could explain the split, and compares seven models.

| Model | MLP hidden size | Total heads | Attention type | Recall concentration |
| --- | --- | --- | --- | --- |
| GPT-2-XL | 6,400 | 1,200 | MHA | early MLP |
| LLaMA-3.2-1B | 8,192 | 512 | GQA | early MLP |
| LLaMA-3.1-8B | 14,336 | 1,024 | GQA | early MLP |
| Qwen-2.5-1.5B | 8,960 | 336 | GQA | early attention |
| DeepSeek-R1-Distill-Qwen-1.5B | 8,960 | 336 | GQA | early attention |
| Qwen-2.5-14B | 13,824 | 1,920 | GQA | early attention |
| DeepSeek-R1-Distill-Qwen-14B | 13,824 | 1,920 | GQA | early attention |

MHA is multi-head attention, and GQA is grouped-query attention, where several query heads share one key and value head. None of these columns separates the two groups. Head counts range from 336 to 1,920 within the attention group, GQA appears on both sides, and LLaMA's vocabulary (128,256) is close to Qwen's (151,936) while its behaviour matches GPT-2.

The authors conclude that no single factor explains the pattern and point to training data and optimisation. The table supports that. What it does support positively is that the pattern follows the **base model family**: DeepSeek distillations inherit Qwen's profile, and the LLaMA-based distillation (Appendix A) behaves like LLaMA. Four Qwen-lineage entries are not four independent architectures, though. They are two base sizes and their distillations.

## The appendix models complicate the families

The main text shows four models. The appendix adds GPT-2 Small, Medium and Large, more LLaMA and Qwen sizes, and more distillations, and they are less tidy than the headline:

- GPT-2-Large shows noticeable early attention effects, unlike its siblings.
- LLaMA-3.2-3B, under knockout, shows its clear drop when early **attention** is blocked, not the MLP. LLaMA-3.1-8B drops under MLP knockout.
- DeepSeek-R1-Distill-Qwen-7B gives results the authors call inconsistent and leave to future work.

"GPT and LLaMA use MLPs, Qwen uses attention" is a useful tendency, not a rule by family. A reader editing a specific model should trace that model.

## What I would take away, and what would change my mind

**Strong points.**

- Running the same pipeline across GPT-2, LLaMA, Qwen and distilled models is useful, and it turns up a difference that a GPT-only study cannot see.
- Three interventions are used, and the paper reports that they disagree rather than hiding the severing result.
- The knockout reversal in the first window is large and visible without statistics.

**Weak points.**

- No error bars, confidence intervals or per-relation breakdown appear for any of the main effects.
- Each model is evaluated on 100 sentences it already answers correctly, and the text does not say the sets are shared. Differences in AIE could partly reflect different prompts.
- Restoration, severing and Gini are read together as evidence for storage, but none of the three separates "stores the fact" from "moves the subject identity".
- The practical advice to target attention rather than MLPs when editing Qwen is not tested. No edit is performed.

**Missing ablations.** Sever several early attention layers together and see whether the rescue then fails. Restore individual attention heads, or their source positions, to check whether the effect comes from reading earlier subject tokens. Most directly, run an actual ROME-style edit on attention versus MLP weights in Qwen and compare edit success and side effects.

**What would change my mind.** I would accept that Qwen stores facts in early attention if a weight edit in those attention layers changed the recalled object, generalised to paraphrases and left unrelated facts alone, and did so better than the same edit in the early MLPs. I would also reverse my doubt if attention paths restricted to self-attention (no reading of earlier subject tokens) still carried most of the effect.

## Where this sits

The method is causal mediation, the same family as activation patching. For a related use of causal interventions on attention heads, see [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in). For what a model knows about an entity before it recalls a fact, see [Do I Know This Entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models). For editing circuits built from sparse features rather than whole modules, see [Sparse Feature Circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models). And for why a causal score alone does not explain a computation, see [Observable Patterns Are Not Explanations](/blog/paper-reading/ai-interpretability/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r).

The practical lesson is modest and useful. Before you edit a model's knowledge, trace that specific model, and use more than one kind of intervention. When the interventions disagree, the disagreement is information about the mechanism, not noise to explain away.

## References

- Choe, M., Cho, H., Seo, C., and Kim, H. (2025). Do All Autoregressive Transformers Remember Facts the Same Way? A Cross-Architecture Analysis of Recall Mechanisms. EMNLP 2025. [aclanthology.org/2025.emnlp-main.1448](https://aclanthology.org/2025.emnlp-main.1448/)
- Code and data: [github.com/ICT-Convergence-Security-Lab-Chosun/CAARM](https://github.com/ICT-Convergence-Security-Lab-Chosun/CAARM)
- Meng, K., Bau, D., Andonian, A., and Belinkov, Y. (2022). Locating and Editing Factual Associations in GPT. [arxiv.org/abs/2202.05262](https://arxiv.org/abs/2202.05262)
- Geva, M., Bastings, J., Filippova, K., and Globerson, A. (2023). Dissecting Recall of Factual Associations in Auto-Regressive Language Models. [arxiv.org/abs/2304.14767](https://arxiv.org/abs/2304.14767)
