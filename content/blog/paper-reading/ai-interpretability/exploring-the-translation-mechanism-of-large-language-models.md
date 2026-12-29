---
title: "Exploring the Translation Mechanism of Large Language Models: Which Heads Actually Translate"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How subspace-intervened path patching locates the attention heads and MLPs behind word translation in LLaMA2-7B, what those parts appear to do, and how far the fine-tuning result can be trusted."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "path-patching", "machine-translation", "attention-heads", "multilingual-llm", "activation-patching", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Exploring the Translation Mechanism of Large Language Models"
  authors: "Hongbin Zhang, Kehai Chen, Xuefeng Bai, Xiucheng Li, Yang Xiang, Min Zhang"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2502.11806"
---

> [!tldr]
> - **Claim:** word translation in LLaMA2-7B runs through a small set of attention heads and a few late MLPs, with an English-looking representation in the middle layers.
> - **Method:** path patching restricted to one "translation-steering" direction inside each component, instead of swapping the whole activation.
> - **Most useful result:** fine-tuning only the heads found this way matches or nearly matches full fine-tuning on translation, without the drop on general benchmarks.
> - **Where it is shaky:** the parameter counts disagree between tables, the MLP knockout control is not flat, and several method details are missing.

This post is based on arXiv version 3 of the paper (dated 15 January 2026), which carries the NeurIPS 2025 footer.

Ask a base language model to complete `English: cloud - 中文:` and it will often produce the Chinese word for cloud. Nobody built a translation module into it. So somewhere among about a thousand attention heads and 32 MLP layers, something reads "cloud", notices that the target language is Chinese, and writes the answer.

The paper by Zhang and colleagues asks three plain questions about that "something". Which components matter? What does each one do? And if we only fine-tune those components, does translation get better?

The answer is a compact story, though a few of the paper's own numbers do not line up with it.

## 1. The setup: a translation task small enough to dissect

Sentence translation involves reordering, agreement, idiom and style, all at once. Too much to trace causally. The authors shrink the problem to **word-level translation**, where the whole answer is one next token.

A prompt names the source language, gives the word, names the target language, and stops. The paper calls this the positive example $X_+$. They keep only prompts that the model answers correctly, so that every example actually contains the behaviour under study.

The authors build sets of 139 Chinese, 120 German, 115 Russian and 118 French words, following the prompt design of Wendler and colleagues. Most experiments run on LLaMA2-7B, with LLaMA2-13B and Mistral-7B as checks in the appendix.

### The counterfactual prompt

Causal tracing needs a second input that looks almost the same but does not do the task. The authors call it $X_-$. Their recipe keeps the grammar and replaces the words that carry the translation instruction.

| Original prompt | Counterfactual prompt | What was broken |
|---|---|---|
| `English: cloud - 中文:` | `English: cloud - Nothing:` | the target language |
| `Translate "cloud" into Chinese:` | `Translate "cloud" into a silent rock:` | the request becomes nonsense |
| `How do you say "cloud" in Chinese?` | `How do you eat "cloud" in Chinese?` | the action verb |

The paper reports that these counterfactual prompts give 0% translation accuracy. That makes them a clean "off" switch: nearly the same structure, no translation.

There is a catch: "Nothing" is also just a strange word in that slot, and any method built on this contrast will pick that up too.

## 2. Subspace-intervened path patching

### The problem it solves

The standard tool here is **path patching**. You run the model on $X_+$, then copy one component's activation from the $X_-$ run into it, and watch how much the correct answer's logit drops. A big drop means the component mattered.

The trouble is that one activation vector carries many things at once. A head's output may encode the source word, the punctuation pattern, position, and whether this looks like a dictionary entry. Swapping the whole vector removes all of it, so the drop mixes up several causes. This mixing of roles is usually called polysemanticity.

### The intuition

Think of a mixing desk. Standard patching unplugs the whole output cable and plugs in another song. Subspace patching moves a single slider, the one that carries the instruction "translate", and leaves every other slider where it was.

![Geometric sketch in a 2D plane: the original activation, the counterfactual activation, and a patched vector that takes the counterfactual coordinate along the steering direction and keeps the original component elsewhere](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-1.webp)

The patched vector moves only parallel to the steering direction, so its offset from that line is unchanged.

### Finding the direction

For each component $c$, the authors collect its activation at the final token position on both prompts and subtract:

$$\Delta a_c^{(i)} = a_c\big(X_+^{(i)}\big) - a_c\big(X_-^{(i)}\big), \qquad M_c = \big[\Delta a_c^{(1)}, \dots, \Delta a_c^{(N)}\big] \in \mathbb{R}^{d \times N}.$$

Here $d$ is the width of the component's output, $N$ is the number of prompt pairs, and each column of $M_c$ is one "what changed when translation was switched on" vector.

They then split $M_c$ into a part shared by all pairs and a part that varies from dataset to dataset:

$$\min_{S_c,\,E_c,\,\Gamma} \big\lVert M_c - S_c \mathbb{1}^\top - E_c \Gamma^\top \big\rVert_F \quad \text{subject to} \quad \mathrm{Span}(S_c) \perp \mathrm{Span}(E_c).$$

$S_c \in \mathbb{R}^{d \times 1}$ is the shared direction, the one we want. $\mathbb{1}$ is a column of ones, so $S_c \mathbb{1}^\top$ repeats that same direction for every pair. $E_c \in \mathbb{R}^{d \times r}$ holds $r$ dataset-specific directions, $\Gamma \in \mathbb{R}^{N \times r}$ says how much of each one every pair uses, and $\lVert \cdot \rVert_F$ is the Frobenius norm, the square root of the sum of squared entries.

The solution comes from a singular value decomposition, borrowed from earlier work on common and specific components. Roughly: take the mean difference as a first guess, remove it, take the top $r$ singular directions of what is left, then recompute the shared direction so it is orthogonal to them.

Note that $S_c$ has a single column. The "translation-steering subspace" of this paper is one direction per component. The paper does not report the value of $r$ it used, and its Algorithm 1 scales the first-guess mean by $1/d$ where I would expect $1/N$. The later normalisation may absorb that, but it looks like a typo.

### Patching only that direction

Let $W_c \in \mathbb{R}^{d \times k}$ have orthonormal columns spanning $S_c$, with $k$ the subspace dimension. The patched activation is

$$\tilde a_c = W_c W_c^\top a_c(X_-) + \big(I - W_c W_c^\top\big)\, a_c(X_+).$$

The first term is the counterfactual seen only along the steering direction, the second is the original with that direction removed, and $I$ is the identity.

A worked example with made-up two-dimensional numbers, matching the figure above:

| Step | Value |
|---|---|
| steering direction $w$ (unit length) | (0.6, 0.8) |
| original activation | (4, 3), coordinate along $w$ is 4.8 |
| counterfactual activation | (1, 2), coordinate along $w$ is 2.2 |
| patched activation | original plus (2.2 minus 4.8) times $w$ |
| result | (2.44, 0.92), coordinate along $w$ is 2.2 |

The patched vector has inherited the counterfactual's "translation setting" and nothing else. The model then continues its forward pass, and the importance score of component $c$ is the average relative change in the correct token's logit:

$$\delta_c = \frac{1}{N} \sum_{i=1}^{N} \frac{y^{(i)}_{\text{new}} - y^{(i)}_{\text{orig}}}{y^{(i)}_{\text{orig}} + \epsilon}.$$

$y_{\text{orig}}$ is the logit on the unpatched run, $y_{\text{new}}$ the logit after patching, and $\epsilon$ a small constant against division by zero. A head counts as **crucial** when the magnitude of this change exceeds 1%.

### When it can fail

The direction is only as good as the contrast. If $X_-$ differs from $X_+$ in some unrelated way, that difference is shared across all pairs and lands in $S_c$. A single direction can also miss a translation signal that needs two or more dimensions.

A deeper worry: moving along one direction can produce states the model never visits, so the effect may come from a dormant pathway. The post on [whether causal abstraction needs a leash](/blog/paper-reading/ai-interpretability/the-non-linear-representation-dilemma-is-causal-abstraction-enough-for-mechanistic-interpretability) covers a related version of this problem. The paper cites work by Makelov and colleagues on subspace patching, but I found no check for this effect.

## 3. Which components matter

With a score for every head and MLP, the authors draw one heatmap per translation direction.

![Figure 1 from Zhang et al. (NeurIPS 2025): head and MLP patching effects in LLaMA2-7B for six translation directions](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-fig1.webp)

Each panel has heads along the horizontal axis and layers running downward, with the MLP column beside it. Most squares are blank. That blankness is the first finding.

The paper reports three patterns:

- **Sparse.** Only a small set of heads moves the logit, which the paper puts at under 5% of components.
- **Middle and late.** Crucial heads cluster between layers 12 and 20 and in the last two layers.
- **Shared.** Directions with a common source or target language share more than 70% of their crucial heads, and reversed pairs share more than 60%.

MLPs behave similarly. Layers 0 to 14 have almost no effect, the ones after layer 15 exceed 5% logit change, and the final MLP reaches 50%.

One head stands out. Head 8 of layer 31 shows up in all six directions, with a reported average logit decrease between 1.10 (English to Chinese) and 5.00 (Russian to Chinese). The paper's text writes heads as (head, layer) while several appendix tables write (layer, head), so check which order you are reading.

The appendix repeats the search for Swahili, Bengali and Arabic. Between 2.05% and 3.71% of heads come out as crucial, about 21 to 38 of the 1,024 (my computation), and head 8 of layer 31 is in all six lists. The logit changes run from -6.81% to -9.17%, which the authors read as lower-resource translation being more fragile.

## 4. Do the found parts really matter? Knockout

Patching finds candidates. To confirm them, the authors use **mean ablation**: replace a component's output with its average over the counterfactual prompts, which removes its task information without feeding the network zeros. They knock out the English to Chinese components one at a time and measure accuracy.

![Figure 2 from Zhang et al. (NeurIPS 2025): translation accuracy as key or random heads and MLPs are knocked out one by one](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-fig2.webp)

Reading the plot by eye, so treat the values as approximate:

| Knockouts | Key heads | Random heads | Key MLPs | Random MLPs |
|---|---|---|---|---|
| 0 | 100% | 100% | 100% | 100% |
| 4 | about 70% | about 99% | about 40% | about 80% |
| 10 | about 8% | about 99% | about 0% | about 80% |

The head result is strong. Removing ten key heads nearly destroys translation, and removing ten random heads does nothing visible.

The MLP result is weaker than the text suggests. The paper says random knockouts cause only minor fluctuations within 2% and that MLPs show a similar trend. In the plot, random MLP knockouts sit near 80%, a drop of about 20 points. Key MLPs are still far more important, but MLP layers are not disposable in general, which is no surprise with only 32 of them.

A repeat on 132 random samples, failures included, gives a consistent picture.

## 5. What the heads do

Knowing where is not knowing what. For the crucial heads, the authors look at the **value-weighted attention** from the final token, which scales each attention weight by the size of the value vector it carries:

$$O^{(i,j)} = \big\lVert A^{(i,j)} \big(x\, W_V^{(i,j)}\big) \big\rVert_F.$$

$A^{(i,j)}$ is the attention matrix of one head, indexed by the pair $(i,j)$. $x$ is the sequence of residual vectors and $W_V^{(i,j)}$ is the head's value projection. The paper reads this as a token-by-token table whose final-token row shows which earlier tokens actually contribute, discounting tokens that get attention but send almost nothing.

![Figure 4 from Zhang et al. (NeurIPS 2025): value-weighted attention maps of four crucial heads for Chinese to English](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-fig3.webp)

The four panels look different at a glance. One concentrates on a single content token, one draws a diagonal stripe, and the others light up on fixed cue tokens. From patterns like these, and following Voita and colleagues, the authors define three roles.

![Schematic grid of the three head roles attending from the final position over the prompt tokens: source head, indicator head and positional head](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-2.webp)

| Role | Attends to | Job the paper assigns | Example from Figure 4 |
|---|---|---|---|
| Source head | the source word | lexical transfer | head 18, layer 17 |
| Indicator head | language names, colons, dashes | recognising that this is a translation | head 27, layer 14 and head 4, layer 14 |
| Positional head | neighbouring tokens | keeping sequence coherence | head 4, layer 31 |

The grid is schematic; measured values are in the paper's Figure 5.

The appendix adds one number. In 81 of 100 Chinese-English samples the source-focus pattern appeared, with a 95% interval of 72.0% to 87.9%. The test compares this with a 50% chance level, which is an arbitrary baseline for where an attention head looks, so I would read it as a consistency rate and nothing more.

Across language pairs, some source and positional heads keep their role, but the two indicator heads stay important for French targets without behaving the same way. The categories travel better than the assignment of a given head to one.

## 6. What the MLPs do

### The probe

Attention heads move information between positions. MLPs transform it in place. To see what an MLP is working with, the authors compare its input and its update with the **unembedding vector** of a token, meaning the row of the output matrix $W_U$ that scores that token at the end of the network.

For the update they use

$$\mathrm{sim}(\mathrm{TOK}) = \frac{\mathrm{MLP}_{out} - \mathrm{MLP}_{in}}{\lVert \mathrm{MLP}_{out} - \mathrm{MLP}_{in} \rVert} \cdot \frac{W_U[\mathrm{TOK}]}{\lVert W_U[\mathrm{TOK}] \rVert}.$$

TOK is the token of interest: the source word, an instruction token, the correct target word, or a random English word as a control. This is a cosine similarity between "what this layer added" and "the direction that would raise this token's score". It is the same family of idea as the logit lens.

![Figures 6 and 7 from Zhang et al. (NeurIPS 2025): MLP similarity to source, indicator and target tokens by layer, and similarity to English versus other language tokens](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-fig4.webp)

The left two panels follow 100 English to Chinese prompts. The source-word signal in MLP inputs is near zero in early layers, rises between layers 15 and 25, and then falls. The instruction-token signal starts rising after layer 12 and peaks at the end. The target-word signal in MLP updates grows from about layer 15, though in the plot it turns down sharply in the very last layer.

Random English tokens stay near zero, so the curves are not a general drift toward the vocabulary.

### The English detour

The right two panels are the most striking. For German to Chinese and Russian to Chinese, where English appears nowhere in the pair, the middle-layer updates are far more similar to the **English** word than to the words in other languages. The gap holds from about layer 16 to 26 and closes after that.

![Timeline over the 32 layers of LLaMA2-7B showing where crucial heads, crucial MLPs, source signal, target signal and the English intermediate appear](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-3.webp)

On one axis the story reads like a relay: cues, then the source word, then an English-looking state, then the target.

This agrees with earlier work on LLaMA models. The appendix pushes further: the correlation between English similarity and translation quality across 12 non-English pairs averages 0.905 for BLEU-1, 0.873 for chrF and -0.919 for TER (lower TER is better). It also reports that Qwen2.5, trained on more Chinese text, pivots through Chinese, though no numbers accompany that claim.

One appendix experiment ties the pivot to a failure. French and Spanish mark gender on profession words and English mostly does not. Male forms reach 73% accuracy with 0.32 similarity to the English representation, female forms 48% with 0.11. The authors blame skewed training data, but give no sample sizes, and the co-movement does not show cause.

## 7. Where the heads come from

The authors also ask whether training changes which heads are crucial, comparing base LLaMA2-7B with continued pre-training (CPT) on 1 billion tokens of OSCAR text and with supervised fine-tuning (SFT) on translation data. A two-sample Kolmogorov-Smirnov test, which asks whether two sets of values could come from one distribution, finds a clear shift under CPT (p below 0.00001, 17 of the top 32 heads changed). Under SFT it finds none (p = 0.355, 8 heads changed).

A randomly initialised model shows no specialised heads, so the authors conclude that pre-training builds the circuit and SFT calibrates it. That is plausible, though p = 0.355 means "no detected difference", not "no difference".

## 8. Fine-tuning only the translation heads

If a few heads carry translation, training only those heads should capture most of the gain and disturb little else. The authors compare three settings on WMT data plus FLORES-200: full SFT, targeted SFT on the crucial heads, and random SFT on a random set with the same parameter count. To compensate for updating only $h$ of the $H$ heads in a layer, gradients are scaled by $H/h$.

| Model (LLaMA2-7B) | Chinese to English BLEU | English to Chinese BLEU | German to English BLEU | English to German BLEU | MMLU | Commonsense |
|---|---|---|---|---|---|---|
| Base | 15.6 | 17.0 | 24.8 | 13.0 | 45.9 | 55.3 |
| Full SFT | 20.4 | 30.3 | 35.4 | 27.9 | 42.6 | 50.2 |
| Targeted SFT | 21.3 | 30.7 | 37.1 | 27.6 | 46.0 | 55.7 |
| Random SFT | 16.9 | 26.4 | 32.5 | 22.7 | 45.9 | 54.9 |

COMET and BLEURT, two learned quality metrics, move broadly the same way in the paper's Table 2.

Targeted SFT beats random SFT by a wide margin in every direction. That is the best evidence in the paper that the found heads are special. It also keeps MMLU and commonsense at base level, while full SFT loses three to five points.

The text says targeted SFT surpasses full SFT in all directions. On English to German BLEU it is slightly behind (27.6 against 27.9), with COMET and BLEURT higher by 0.1. No seeds or significance tests are reported for these, so I would call that direction "tied".

### The parameter arithmetic

The paper says 64 heads are enough, and Table 2 lists the tuned parameters as 0.27B. Table 4, which varies the head count, lists 0.134B for 64 heads with the same translation scores.

![Bar chart of tuned parameters against number of heads, comparing the values reported in the paper with a per-head computation, including the mismatches at 64 and 96 heads](/imgs/blogs/exploring-the-translation-mechanism-of-large-language-models-4.webp)

We can settle this from the architecture. A LLaMA2-7B head owns a 4096 by 128 slice of each of the query, key, value and output matrices. That is about 2.1 million parameters per head, so 64 heads are about 0.134B (author-computed).

By the same count, the 0.27B figure corresponds to 128 heads, and Table 4's entry of 0.134B for 96 heads should be about 0.201B. Either the headline runs used more than 64 heads or the column in Tables 2 and 5 is wrong. The paper does not let us tell which.

There is also a smaller point. 64 of 1,024 heads is 6.25% of heads. The "under 5%" figure works for parameters (2% or 4% of 6.7B), not for that head count.

### MLPs, speed and special domains

Adding MLP layers on top of 64 heads raises Chinese to English BLEU from 21.3 to 22.5 but drops MMLU from 45.8 to 42.8. Each MLP layer is about 135 million parameters (author-computed), which matches the step sizes in the paper's Table 5. The speed claim varies: the main text says training time is halved, the appendix says it falls by 38%.

On specialised domains full SFT wins: 52.2 against 45.8 BLEU on English to Chinese legal text. Transfer to unseen pairs also needs the random baseline for context. With the English-Chinese heads, English to Czech BLEU goes from 4.4 to 20.8, but random SFT already reaches 15.8.

## 9. Beyond single words

On WMT23 English to Chinese sentences, 30 of the top 64 heads (46.9%) are shared with the word task. Knocking out five shared heads hurts both (39% in logits for words, 36% in perplexity for sentences), while five sentence-only heads cost words 2% and sentences 43%. The main text and appendix disagree on the sign of the perplexity changes; since higher is worse, a plus sign is presumably intended.

The same method on multilingual grade-school math finds 3.95% of heads, and ablating the top ten lowers accuracy by 60%. That shows the tooling transfers, not that translation and math share heads.

## What holds up, and what I would want checked

### Strengths

- The causal chain is tested three ways: patching, knockout, and targeted training with a matched random control.
- The random-head controls are the right ones, and the head knockout gap is very large.
- The scope is wide: many directions, three models and low-resource languages.
- The English-pivot reading is shown on language pairs that do not involve English at all.

### Weaknesses

- **The method comparison is thin.** Table 9 shows subspace patching giving larger logit changes and larger top-5 knockout drops than standard patching (39% against 25% for English to Chinese). It reports no variance, and its tuned-head scores do not match Table 4 for the same Chinese to English, 32-head setting (19.8 against 20.4 BLEU).
- **Larger effects from a smaller intervention need explaining.** Replacing one direction moves the logit more than replacing the whole vector. That can happen if the rest of the vector compensates, but it could also be the dormant-pathway effect mentioned earlier.
- **The direction is under-specified.** The value of $r$ is missing, and I found no test of how the crucial heads change with the choice of counterfactual template.
- **Roles rest on attention pictures.** No experiment removes a source head and shows that source-word information specifically disappears from the MLPs downstream.
- **The correct-answer filter narrows the claim.** The heads are those used when translation already works, on single-token words.

To assign head roles by intervention instead of inspection, compare [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in). For finding circuits automatically at the edge level, see [edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning).

### What would change my mind

Three results would move me.

1. If standard path patching, ranked and cut to the same 64 heads, gave the same targeted SFT scores within seed noise, I would stop crediting the subspace step and credit path patching in general.
2. If rebuilding the direction from a different counterfactual family (say, verb swaps instead of "Nothing") changed more than a third of the crucial heads, I would treat the list as a property of the contrast, not of translation.
3. If targeted SFT with exactly 0.134B tuned parameters fell clearly below the reported numbers, the "64 heads is enough" claim would need to become "about 128".

## What I would take from it

If compute is tight, the recipe is attractive: find heads by patching on a small word list, tune only them, and keep a random set of equal size as the control.

I would hold the account as a good first map. Sparse heads, late MLPs and an English-like middle are consistent with what other work has seen. The finer claims, namely that these are source, indicator and positional heads and that one direction per component captures translation, are hypotheses that still need their own interventions.

## References

- Hongbin Zhang, Kehai Chen, Xuefeng Bai, Xiucheng Li, Yang Xiang, Min Zhang. *Exploring the Translation Mechanism of Large Language Models.* NeurIPS 2025. [arXiv:2502.11806](https://arxiv.org/abs/2502.11806) (version 3 used here). Venue page: [neurips.cc](https://neurips.cc/virtual/2025/poster/120037).
- Wang et al. *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small.* ICLR 2023. [arXiv:2211.00593](https://arxiv.org/abs/2211.00593)
- Wendler et al. *Do Llamas Work in English? On the Latent Language of Multilingual Transformers.* ACL 2024. [arXiv:2402.10588](https://arxiv.org/abs/2402.10588)
