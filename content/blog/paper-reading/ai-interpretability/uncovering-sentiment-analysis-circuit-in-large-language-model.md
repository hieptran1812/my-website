---
title: "Uncovering the Sentiment Analysis Circuit in Large Language Models"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How an ACL 2026 paper finds a 39-feature sparse circuit for sentiment in Gemma-2-2B, turns it up at inference time to rescue bad prompts, and what the tables do and do not establish."
tags: ["paper-reading", "mechanistic-interpretability", "sparse-autoencoders", "sentiment-analysis", "feature-circuits", "activation-steering", "prompt-sensitivity", "large-language-models", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Uncovering Sentiment Analysis Circuit in Large Language Models"
  authors: "Shichen Li, Zhouyang Wang, Zhongqing Wang, Peifeng Li"
  venue: "ACL 2026 (Long Papers)"
  url: "https://aclanthology.org/2026.acl-long.928/"
---

> [!tldr]
> - **Claim.** A small set of sparse autoencoder (SAE) features (39 in Gemma-2-2B, 47 in Llama-3.1-8B) carries sentiment classification. The authors call it the SA-Circuit.
> - **Diagnosis.** Bad prompts fail because they engage this circuit weakly, not because the model cannot read the sentiment in the text.
> - **Fix.** Multiply the circuit features by $(1+\lambda)$ at inference time. On the worst Gemma prompt, average F1 across five English datasets rises from 45.11 to 85.87.
> - **Caveats.** Many circuit features are described as math or science features, several statements in the text disagree with the tables, and multiplying cannot switch on a feature that is silent.

If you have shipped a zero-shot classifier on a small model, you have seen this. You write "Classify sentiment as [negative, positive]" and the model does badly. You rephrase it as a question and the score jumps. The input text never changed.

The paper by Li, Wang, Wang and Li (Soochow University) asks why. Their answer is mechanistic: find the internal features that do the sentiment work, then watch how strongly each prompt wakes them up.

I read the full ACL Anthology PDF (21 pages with appendices). Where I compute a number or judge a claim myself, I say so.

![Figure 2 of Li et al. (2026): the top half shows how the causal effect of an SAE feature is computed from a clean and a patched sentence; the bottom half shows the path from causal effects to a feature circuit, interpretation and amplification.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-fig1.webp)

*Figure 2 from the paper (ACL 2026, CC BY 4.0 as part of the ACL Anthology). Top: one forward pass on a positive sentence, one on its negative twin, one backward pass for the gradient. Bottom: keep the important features, read their descriptions, amplify them.*

## The problem: the model knows, but does not act

The starting point is a prior result. Sentiment is encoded as a roughly linear direction in LLM activations (shown by Tigges et al. in earlier work that the paper cites). If the information is there, why does the answer depend so much on phrasing?

The authors argue that *encoding* sentiment and *using* it for a classification decision are two different processes. A linear probe can find the information while the model's own answer ignores it.

The paper tests four templates, which I will call T1 to T4 as it does.

| Template | Wording (shortened) | Style |
| --- | --- | --- |
| T1 | "Classify sentiment as [negative, positive] for the sentence: {text} Label:" | Direct instruction |
| T2 | "Evaluate if the text is negative or positive, Text: {text} Eval:" | Choice evaluation |
| T3 | "Is the sentiment ... positive or negative? Text: {text} Answer: it is" | Question and completion |
| T4 | "Please perform Sentiment Classification task... Return label only..." | Detailed specification |

On SST-2 (movie review sentences), Gemma-2-2B scores 45.29, 68.53, 80.33 and 86.43 F1 on these four. That is a 41 point swing from wording alone.

## Background: SAE features in one paragraph

A transformer layer writes a dense vector at every token. Single neurons in it are *polysemantic*: one neuron fires for several unrelated things, so it is a poor unit of explanation.

A **sparse autoencoder** (SAE) is a small network trained to rewrite that vector as a long, mostly-zero list of feature activations, then rebuild the vector from the list. Think of turning a smoothie back into a list of fruit, where only a few fruits out of thousands are present at once.

Formally, with activation vector $x$, encoder $h$ and decoder $\phi$:

$$x \approx \hat{x} = \phi(h(x)), \qquad h(x) \in \mathbb{R}^{k},\; h(x) \text{ mostly zero}$$

Here $k$ is the dictionary size. The leftover $x - \hat{x}$ is the reconstruction error. The paper uses public dictionaries: Gemma Scope (16,384 features, on the residual stream, MLP and attention layers) and Llama Scope (32,768 features).

A feature also comes with an auto-generated text description, such as "expressions of anger and frustration". Those descriptions are what let a human read a circuit. They are also noisy, which matters later.

## Technique 1: contrast pairs and a sentiment metric

**Problem.** Run a model on one sentence and thousands of features fire. Most have nothing to do with sentiment: they track grammar, names, punctuation.

**Analogy.** To find what a light switch controls, you flip it and watch what changes. Everything that stays the same is not connected to it.

**Mechanism.** Build pairs of sentences that differ only in the opinion word. The paper's example is "The acting in this movie was fantastic" (clean) against "The acting in this movie was terrible" (patch). Features that differ between the two runs are candidates for sentiment.

The score to watch is how much the model prefers one label over the other. The paper writes it as:

$$m(x_p, x_c, y_1, y_2) = \log P(y_1 \mid x_p) - \log P(y_2 \mid x_c)$$

Here $x_c$ is the clean sentence, $x_p$ the patched one, and $y_1$, $y_2$ the two sentiment labels. Note an oddity: this mixes two different inputs in one difference, while Figure 2 of the paper writes the simpler $m = \log p(y_1) - \log p(y_2)$. The figure version is the usual logit-difference metric, and I assume it is what was run.

**Tiny example.** Say the model puts probability 0.8 on "positive" and 0.2 on "negative". Then $m = \ln(0.8/0.2) \approx 1.39$ (my numbers, for illustration). A feature that pushes $m$ up is pro-positive.

**When it fails.** The discovery set is very small. It starts from a single SST-2 example and derives 15 variants, giving 16 sentences in 8 pairs. All of them share one frame: "the X is that the X about NAME gets increasingly ADJECTIVE". The main text says "15 samples forming 8 contrastive pairs", while the appendix says 15 additional samples for 16 total. The appendix version is the consistent one.

The appendix does run robustness checks. Three sentence forms give 89.47 to 92.11 percent Jaccard overlap in which contrastive samples are "covered". Dataset sizes from 8 to 128 give at least 84.62 percent. These measure coverage of *samples*, not whether the same 39 *features* come out, so they are weaker than they sound.

## Technique 2: causal effect by integrated gradients

**Problem.** The honest way to test a feature is to overwrite it with its value from the other sentence and rerun the model. With tens of thousands of features per layer, one rerun each is too slow.

**Analogy.** Instead of trying every dial, you look at how sensitive the gauge is to each dial and multiply by how far that dial would have to move.

**Mechanism.** This is the sparse feature circuit recipe of [Marks et al.](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models). A first-order estimate of the indirect effect (IE) of a node $a$ is gradient times activation change. To reduce error from curvature, the gradient is averaged along the path between the two activations:

$$\widehat{\mathrm{IE}}_{ig}(m; a) = \frac{1}{N} \sum_{k=1}^{N} \nabla_a m \big|_{a=a^{(k)}} \cdot (a_{patch} - a_{clean}), \qquad a^{(k)} = a_{clean} + \tfrac{k}{N}(a_{patch} - a_{clean})$$

- $a_{clean}$, $a_{patch}$: the node's activation on the two sentences.
- $\nabla_a m$: how fast the metric changes when the node changes.
- $N$: the number of interpolation steps.

Node scores are then averaged in absolute value over all pairs:

$$\widehat{\mathrm{IE}}(m; a) = \mathbb{E}_{(x_{clean}, x_{patch}) \sim D} \left[ \left| \widehat{\mathrm{IE}}(m; a; x_{clean}, x_{patch}) \right| \right]$$

Nodes above a node threshold are kept, and edges between kept nodes are scored the same way and kept above an edge threshold. The appendix gives the thresholds: 0.073 for nodes and 0.007 for edges, following the Marks et al. setting.

**Tiny example.** A feature has $a_{clean}=10$ and $a_{patch}=2$. Gradients at the interpolation points average 0.05. The IE is $0.05 \times (2-10) = -0.4$, so its absolute value 0.4 clears a node threshold of 0.073 (numbers are mine).

**When it fails.** Taking the absolute value keeps features that push either way. That is right for finding participants, but it says nothing about which direction each one pushes. The nodes also include SAE reconstruction errors, and the paper does not report how much of the causal effect lands in them.

## What the circuit contains

The result on Gemma-2-2B is 39 features spread from layer 14 to layer 25: residual stream, a few MLP outputs, and two attention features at layer 16. The Llama-3.1-8B circuit has 47 features from layers 14 to 31.

The paper reads this as a human-like pipeline. Early features detect polarized words, middle layers aggregate evidence, and late layers decide the polarity. The paper draws this as three boxes: "Opinion Term Detectors", "Evidence Aggregators" and "Sentiment Polarity Discriminators".

The feature descriptions in the appendix complicate that story. I grouped all 39 Gemma descriptions by hand into three bins. This grouping is mine, not the paper's.

![A grid of small squares, one per circuit feature, stacked by layer from 14 to 25 and coloured by whether the description reads as emotion or evaluation, numbers or science or code, or some other topic.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-3.webp)

*Author-computed grouping of the paper's Table 13: 22 features read as emotion or evaluation, 15 as numbers, science or code, and 2 as other topics.*

So roughly 17 of 39 descriptions have nothing obviously to do with sentiment. Examples include "iron levels and their impact on biological processes", "mathematical equations and expressions", "formatted data structures" and "community and shared experiences, particularly related to weddings".

There are at least three readings of this, and the paper does not separate them:

1. **Descriptions are wrong.** Auto-interpretation often mislabels features. A feature labelled "numerical values" may really fire on comparison words.
2. **Features are polysemantic.** An SAE latent can mix a math meaning with a comparison meaning.
3. **The circuit includes passengers.** The threshold may admit features that move the metric on this tiny frame but are not about sentiment in general.

If you care about [whether SAE features are reliable units](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), this table is the part to read twice. The appendix heatmap shows several of these "math" features firing hard on instruction tokens.

![Heatmap with the 39 features on the vertical axis and the tokens of a T2 prompt on the horizontal axis; most cells are blank, with red cells concentrated on instruction tokens such as the label words and on a few mid-sentence words.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-fig5.webp)

*Figure 8 from the paper: activations of the Gemma circuit features on template T2. Darker red is higher activation. Rows labelled as numeric features (such as resid_20#285 and mlp_23#6192) light up on the instruction words.*

## Diagnosis: task activation failure

Now the central claim. For each template, the authors measure how much of the 39-feature circuit is active. They call this coverage, and add a no-template condition T0.

![Two bar charts, SST-2 F1 and circuit feature coverage for templates T1 to T4, above a heatmap of activation strength per feature and template including a no-template row T0 that is nearly empty.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-fig2.webp)

*Figure 3 from the paper: F1 (left bars), circuit feature coverage (right bars), and per-feature activation for T0 to T4.*

With no instruction (T0), the circuit is nearly dark. Any sentiment instruction lights it up much more. That part is convincing: instructions do recruit these features.

The stronger claim is that coverage and activation values together track performance. Look at the two bar charts side by side.

![Scatter plot of circuit coverage against SST-2 F1 for four templates; T3 has the highest coverage but T4 has the highest F1.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-2.webp)

*Values read from the paper's Figure 3. Coverage is 53.85, 64.10, 87.18 and 66.67 percent for T1 to T4.*

T3 has by far the highest coverage, 87.18 percent, yet T4 gets the best F1 with only 66.67 percent. T1 to T3 rise together and then the pattern breaks. The paper's wording ("both the activation and activation values") leaves room for activation strength to explain T4, and the heatmap does show strong T4 cells. But no single number is reported that combines them and predicts F1. With four templates, this is a suggestive pattern, not a correlation.

### Instruction tokens versus input text

The second piece of evidence splits the tokens. For each template pair, the authors compute a weighted Jaccard similarity of the circuit feature activations, once over instruction tokens and once over the input text. The standard definition is:

$$J_w(u, v) = \frac{\sum_i \min(u_i, v_i)}{\sum_i \max(u_i, v_i)}$$

Here $u_i$ and $v_i$ are the activations of feature $i$ under two templates. Identical activation profiles give 1, disjoint ones give 0. The paper says "weighted-Jaccard" in the caption without printing a formula, so this is my assumption.

![Two 2 by 2 heatmaps of weighted Jaccard similarity; instruction tokens score between 33 and 51 percent, input text tokens between 61 and 68 percent.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-fig3.webp)

*Figure 4 from the paper: similarity on instruction tokens (left) and input text tokens (right). Only the pairs between T1 or T4 and T2 or T3 are shown.*

Instruction-token similarity is 33.03 to 51.46 percent. Text-token similarity is 61.65 to 67.78 percent. The authors conclude that the model reads the text the same way under every prompt, and that prompts differ in how they engage the circuit.

Two cautions. First, instruction tokens differ by construction (different words), so lower similarity there is expected even if nothing is wrong with the circuit. Second, about 65 percent similarity on identical input text is "higher", not "the same". Only four of the six template pairs appear.

## Technique 3: amplify the circuit

**Problem.** A weak prompt wakes the circuit only partway.

**Analogy.** Turn up the volume on the channels that carry the dialogue and leave the rest of the mix alone.

**Mechanism.** For each circuit feature $f_i$, scale its activation, then decode back to the model's hidden space:

$$\tilde{f}_i(x) = (1 + \lambda_i)\, f_i(x), \qquad \tilde{z} = \phi\big( (1+\lambda) \cdot h_{\mathcal{F}}(x) + h_{\overline{\mathcal{F}}}(x) \big)$$

- $f_i(x)$: activation of circuit feature $i$ on tokens $x$.
- $\lambda_i \ge 0$: how much to amplify that feature.
- $h_{\mathcal{F}}(x)$: the sparse vector with only circuit features kept; $h_{\overline{\mathcal{F}}}(x)$ is everything else, untouched.
- $\phi$: the SAE decoder.

**Choosing $\lambda$.** The appendix treats the effect on the label margin as linear, $\mathbb{E}[m_{steered} - m_{original}] \approx \alpha \lambda$. It estimates the sensitivity $\alpha$ with a small probe value $\lambda_0$ on the contrastive set, then sets:

$$\lambda = \min\!\left( \frac{M_{target}}{\alpha},\; 3 \right), \qquad M_{target} = 2.0$$

**Tiny example.** If a probe shows $\alpha = 0.8$ margin units per unit of $\lambda$, then $\lambda = 2.0/0.8 = 2.5$. A feature with activation 40 becomes $40 \times 3.5 = 140$. If instead $\alpha = 0.4$, the ratio is 5 and the cap holds it at 3. These values are mine.

**When it fails.** This is multiplicative. A feature at zero stays at zero, whatever $\lambda$ is.

![Before and after bar chart of four illustrative SAE features; the two features that were active grow by two and a half times, while the two silent features remain at zero.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-1.webp)

*Illustrative numbers, not from the paper. Scaling raises what is already on and cannot restore what is off.*

This matters for the story. The paper says amplification recovers "missing task activation signals". It can only boost signals that are weak but present. Features that are absent under a bad prompt, the gap that coverage measures, are not recovered by this rule on the tokens where they are zero. It may still work because downstream layers then activate more features, but the paper does not measure coverage after amplification.

Also note that $\lambda$ is calibrated on the 16 contrastive sentences, a form of light supervision. And as written, equation (5) replaces the hidden state with an SAE decoding, so the reconstruction error would be lost unless it is added back. The paper does not say which was done.

## Results

The evaluation uses seven binary test sets: SST-2 (1,821 samples), restaurant and laptop aspect sentiment (2,102 and 469), MAMS (398), IMDB (4,000), a Chinese hotel set (1,200) and a Malay set (1,005). The circuit comes only from SST-2. The score is F1; I did not find a statement of which averaging is used.

The table below is the paper's Table 2, averaged over the five English sets, for Gemma-2-2B. The gain column is my subtraction.

| Template | Vanilla | Best baseline | Ours | Gain over vanilla |
| --- | --- | --- | --- | --- |
| T1 | 45.11 | 69.82 (LoReFT) | **85.87** | +40.76 |
| T2 | 73.36 | 77.70 (CAA) | **87.34** | +13.98 |
| T3 | 79.37 | 82.60 (ReFT-r1) | **86.96** | +7.59 |
| T4 | 86.76 | 86.91 (ReFT-r1) | **89.24** | +2.48 |

The pattern is the interesting part. The gain is largest where the prompt is worst, and the spread across templates shrinks from 41.65 points (vanilla) to 3.37 points (amplified). That second computation is mine, and it is the most useful practical result: the method mostly makes prompt choice stop mattering.

Baselines deserve a close look. CAA is a steering-vector method. LoReFT and ReFT-r1 are supervised representation fine-tuning, trained on 1,000 balanced SST-2 examples and restricted to layer 20. The SAE baseline (SAE-A) picks features by AUROC, and it lands almost exactly on vanilla in every row.

On Llama-3.1-8B (appendix Table 10) the method also wins every template average, by 3.37 to 13.89 points. There, though, CAA, LoReFT and ReFT-r1 average between 45.91 and 58.59, far below vanilla, on every template. A supervised method that drops F1 by more than 20 points on an 8B model usually points to a configuration problem (layer 20 is a different relative depth in a 32-layer model). The paper does not discuss it, so treat the Llama baseline comparison with caution.

### Ablations on SST-2

The authors test necessity and sufficiency with four variants. "Vanilla-P" zeros every feature *outside* the circuit. "Zero" zeros the circuit itself.

| Template | Vanilla | Vanilla-P (keep only circuit) | Zero (remove circuit) | Ours-P | Ours |
| --- | --- | --- | --- | --- | --- |
| T1 | 45.29 | 40.76 | 35.73 | 70.03 | 82.48 |
| T2 | 68.53 | 35.30 | 47.64 | 72.20 | 83.52 |
| T3 | 80.33 | 79.11 | 39.73 | 82.28 | 86.61 |
| T4 | 86.43 | 72.47 | 43.36 | 87.97 | 89.39 |

Removing the circuit hurts on every template, sharply on T2, T3 and T4. That is good evidence the features are needed. It is the strongest causal result in the paper.

Sufficiency is weaker than the text says. The paper states that keeping only the circuit "largely preserves performance". T3 is nearly unchanged, but T4 loses 13.96 points and T2 loses 33.23 points (my subtraction). The circuit is necessary on these data, not sufficient on its own.

The text also says that for T2, "zeroing the circuit slightly improves performance, hinting at self-repair". Table 3 shows T2 falling from 68.53 to 47.64 under Zero. The statement only holds if the comparison is against the Vanilla-P value of 35.30, which is a different intervention. I could not reconcile it.

### How many features to amplify

![Four line charts, one per template, showing F1 as the number of amplified features grows from 10 to 70; the circuit curve sits above a top-K by causal effect curve and above the vanilla dashed line.](/imgs/blogs/uncovering-sentiment-analysis-circuit-in-large-language-model-fig4.webp)

*Figure 5 from the paper: circuit features (solid) against the top-K features by causal effect (dashed), with vanilla as a flat line.*

Amplifying more features does not help monotonically. The Top-K curve peaks and then flattens or falls, which the authors read as noise from extra features. The circuit curve, plotted up to 39 features, sits above Top-K at almost every point.

What is unclear is how these two sets differ. The circuit is itself defined by causal effect thresholds, so "the top 39 by causal effect" should be close to it. The difference might come from the edge filtering or from merging four templates, but the paper does not say.

### Against few-shot prompting

As a comparison, the 16 discovery sentences are used as few-shot examples. Figure 6 of the paper shows that few-shot sometimes beats vanilla and sometimes falls below it, while amplification is more stable. This is a fair fight on data budget. But 16 examples from one sentence frame are a weak few-shot set, so it does not show that well-chosen demonstrations would lose.

### Cross-lingual transfer

The English-derived circuit is also tried on Chinese and Malay with translated prompts. For Gemma (Table 4), the average gain is positive in all eight cells, from +1.16 to +31.06 points. For Llama (Table 7), it is positive too.

Two printed deltas are wrong. In Table 4, Malay T4 shows 58.91 to 68.98 with a delta of +8.07; the difference is +10.07. In Table 7, Chinese T3 shows 74.34 to 81.34 with +1.50; the difference is +7.00. Both errors understate the method. The absolute Malay scores, mostly in the 60s, stay far below English.

## Critique: what is shown, and what is not

**Shown with reasonable strength.**

- Zeroing these features damages sentiment classification across four templates.
- Amplifying them helps on every English dataset and template in Table 2, with the largest gains on the worst prompts.
- A circuit found on movie sentences transfers to aspect-level and document-level data.

**Not yet shown.**

- That task activation failure *causes* prompt sensitivity. The coverage pattern is not monotone, and no experiment changes activation while holding the prompt fixed and then checks coverage.
- That the features are sentiment features. Many descriptions say otherwise, and no feature-level test (such as top-activating examples on held-out text) is reported.
- That the circuit is a compact, ordered pipeline. The edges are computed but not analyzed in the text, and no edge-level ablation is reported.
- That amplification is specific. There is no control that amplifies 39 *random* active features with the same calibrated $\lambda$. Without it, part of the gain could be any change that pushes the label margin, especially on T1 where vanilla F1 sits near 45.

For a balanced binary task, always answering one class gives a macro F1 near 33 (my calculation). T1 vanilla at 45 and the zeroed rows at 36 to 48 are in that neighbourhood. A large jump from there can come from fixing a label bias. Reporting per-class precision and recall would settle it.

**What would change my mind.** I would accept the diagnosis if three things held. Amplifying random or math-only features with matched $\lambda$ does nothing. Coverage measured *after* amplification rises toward T4 levels on T1. And a sentiment circuit discovered from a different base sentence and frame recovers most of the same features.

## What to take away for practice

- If a small zero-shot model is sensitive to wording, inspect whether the task features are active before rewriting the prompt again.
- Contrast pairs plus gradient-based attribution give a short list of features for little compute: one forward pair and one backward pass per step.
- Treat an SAE description as a hint. Check top activations before you call a feature "sentiment".
- Scaling steering cannot turn on silent features. If coverage is the problem, adding the decoder direction (as in [activation steering with added vectors](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more)) is the more natural tool.
- Always run a random-feature control when you report a steering gain.

The authors name the need for public SAEs and the linearity assumption as limitations.

## References

- Shichen Li, Zhouyang Wang, Zhongqing Wang, Peifeng Li. *Uncovering Sentiment Analysis Circuit in Large Language Models.* ACL 2026 (Long Papers), pages 20269 to 20289. [https://aclanthology.org/2026.acl-long.928/](https://aclanthology.org/2026.acl-long.928/) (version read: the ACL Anthology PDF).
- Samuel Marks et al. *Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models.* ICLR 2025. [https://arxiv.org/abs/2403.19647](https://arxiv.org/abs/2403.19647)
- Related reading on this site: [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models), [sparse probing with SAEs](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), and [fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more).
