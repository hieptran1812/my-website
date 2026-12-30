---
title: "Uncertainty-Aware Attention Heads: Spotting Hallucinations From One Glance Backward"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How RAUQ turns the weight one attention head puts on the previous token into a single-pass hallucination score, what its tables support, and where the paper contradicts itself."
tags: ["paper-reading", "icml-2026", "hallucination-detection", "uncertainty-quantification", "attention-heads", "interpretability", "rauq", "large-language-models"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Efficient Hallucination Detection for LLMs Using Uncertainty-Aware Attention Heads"
  authors: "Artem Vazhentsev et al."
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/vazhentsev26a.html"
---

> [!tldr]
> - **Claim.** In some attention heads, the weight a new token puts on the token just before it drops when the model is producing something false.
> - **Method.** RAUQ picks one such head per layer with no labels, then mixes that weight with token probabilities in a running confidence score. One forward pass.
> - **Headline number.** Mean rejection score of 0.384 across four base models, against 0.357 for plain perplexity, the next best.
> - **Catch.** On Llama-3.1 8B, one dataset (SciQ) supplies about half of the average gain over perplexity (my arithmetic), and several appendix tables disagree with the main ones.

I read the camera-ready version in the ICML 2026 proceedings (PMLR volume 306, 32 pages). An arXiv version exists under a different title, but every number here comes from the proceedings PDF.

## The problem: a fluent answer carries no warning label

A language model writes a wrong answer in the same smooth prose as a right one. If a system could attach a number to each answer saying "trust this less", it could abstain, retrieve evidence, or route the question to a person.

That number is an **uncertainty score**. The field calls producing it uncertainty quantification, or UQ. The families on offer each have a cost.

| Family | How it scores | What it costs |
|---|---|---|
| Probability based | Multiply or average the token probabilities | Almost free, weak on long text |
| Sampling based | Generate many answers and check whether they agree | Several times the inference cost |
| Supervised probes | Train a small classifier on hidden states or attention | Labelled data, poor transfer |
| Attention based, unsupervised | Read the attention maps the model already computed | Almost free, previously weak |

The paper wants the last row to be strong. Its method is called **RAUQ**, short for Recurrent Attention-based Uncertainty Quantification.

## The observation: one head stops looking back

First, a refresher. In a transformer layer, each **attention head** produces, for every new token, a set of weights over all earlier tokens. The weights are non-negative and sum to one. A large weight on a position means the head is pulling information from there.

The authors look at exactly one of those weights: from token $i$ to token $i-1$, its immediate predecessor. They write it $a^{l,h}_{i,i-1}$ for head $h$ in layer $l$.

Their motivating picture is below. The question is what King Henry is holding in a portrait of Henry VIII. Llama-3.1 8B answers "a falcon", and the correct answer is gloves and a dagger.

![Heatmap of attention to the previous token in layer 29 of Llama-3.1 8B, one row per generated token and one column per head, with the hallucinated token outlined](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-fig1.webp)

*Figure 1 of the paper (credit: Vazhentsev et al.). Rows are generated tokens, columns are the 32 heads of layer 29. Head 25 attends strongly to the previous token almost everywhere, and much less on the two pieces of "falcon".*

The intuition is a person reciting a phone number. While they are sure, each digit flows out of the one before. When they start guessing, they stop leaning on the last digit and reach for what numbers "usually look like".

The paper's version of this is mechanistic in wording: attention to the previous token supports local continuity, and a hallucinating model leans on global priors instead. Treat that as a hypothesis. The paper shows the correlation and does not intervene on the head to test the cause.

### How large is the effect?

The authors compare TruthfulQA answers that scored very badly (AlignScore below 0.1) with answers that scored very well (above 0.9). AlignScore is a learned 0 to 1 measure of how well a generated text matches a reference.

![Three panels comparing correct and incorrect answers: selected head versus head average, answer quality against an attention threshold, and the gap at each look-back distance](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-fig2.webp)

*Figure 3 of the paper (credit: Vazhentsev et al.). (a) The correct-versus-incorrect gap is 11.7% on the selected head and 3.0% averaged over heads. (b) Higher attention on that head goes with higher mean quality. (c) The gap is concentrated at the previous one or two tokens.*

Panel (a) is the argument for choosing a head. Averaging over all heads dilutes the signal by roughly a factor of four. Note that the horizontal axes do not start at zero, so the bars exaggerate the gap visually: the absolute difference on the selected head is only a few hundredths.

Panel (c) is the argument for looking only one step back. The gap is about 10% at distance one and 8% at distance two. At distances three to six it is small and changes sign, so the method uses distance one only.

## Technique 1: choosing the head without labels

**The problem.** A model like Llama-3.1 8B has 32 heads in each of 32 layers. Which column is the warm one? Without labelled right and wrong answers, you cannot ask which head best separates them.

**The analogy.** In a room of microphones, you want the one pointed at the speaker. A cheap test is to pick the loudest one. Only a microphone that picks something up can register when the voice fades.

**The mechanism.** For each layer, average the previous-token weight over the whole generated answer, separately for each head. Keep the head with the largest average.

$$
h_l(\mathbf{y}) = \arg\max_{h = 1 \dots H} \; \frac{1}{N-1} \sum_{i=2}^{N} a^{l,h}_{i,i-1}
$$

Here $\mathbf{y} = y_1 \dots y_N$ is the generated answer, $N$ is its length in tokens, $H$ is the number of heads per layer, and $h_l(\mathbf{y})$ is the index of the winning head in layer $l$. The sum starts at $i = 2$ because the first answer token has no earlier answer token to point at.

**A worked example.** The numbers below are illustrative, not from the paper. Three heads, three tokens: head B averages well above the other two, so it wins. Its weight on the third token is the dip the score will react to.

![Grid of illustrative attention weights for three heads over three tokens, with column averages and the winning head highlighted](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-1.webp)

*Head selection on made-up numbers. The head with the highest average is chosen, then its low cell is what carries the warning.*

Notice that the choice depends on the answer itself. It is remade for every generation, after the answer is complete.

**Is the choice stable?** Fairly. Appendix Tables 12 and 13 report which head wins in layers 10 to 22 of Llama-3.1 8B. On the German to English set, the top head takes more than 90% of inputs in several layers, and as low as 46.2% in layer 18. Layers 10, 12, 13, 15, 16 and 20 pick the same leading head on a translation set and a conversational QA set.

A fixed head per layer, chosen on 100 validation examples per task, performs about the same (mean 0.394 against 0.395 in Table 14). So the per-input choice costs nothing and removes the need for that validation set.

**When it can fail.** "Highest average attention to the previous token" is not the same as "most sensitive to truth". Many transformers have previous-token heads whose whole job is positional: they look one step back whatever the content. If a layer's argmax lands on such a head, its weight stays near one and the dip never happens.

The paper does not discuss this case. For background on why positional and content-driven heads differ, see [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l). There is also an edge case: a one-token answer makes $N - 1 = 0$, so there is no head to choose.

## Technique 2: a confidence score that remembers

**The problem.** A token's probability is conditional on everything before it. Suppose the model invents a wrong name at step three. At step four it may continue that name with probability 0.99, because given the wrong start, the continuation is obvious. Per-token probability forgets the mistake immediately.

**The analogy.** A chain of citations. A claim that is carefully quoted from a shaky source stays shaky. How much it inherits depends on how heavily it leans on that source.

**The mechanism.** RAUQ keeps a running confidence $c_l(y_i)$ for each token. It blends the token's own probability with the previous token's confidence, and the attention weight sets how much of the past flows forward.

$$
c_l(y_i) =
\begin{cases}
s_1, & i = 1 \\
\alpha \, s_i + (1 - \alpha) \, a^{l,h_l}_{i,i-1} \, c_l(y_{i-1}), & i \gt 1
\end{cases}
$$

The symbols are these:

- $s_i = P(y_i \mid y_{\lt i}, \mathbf{x})$ is the model's probability for the token it produced, given the prompt $\mathbf{x}$ and the earlier answer tokens.
- $a^{l,h_l}_{i,i-1}$ is the previous-token weight from the selected head.
- $\alpha$ is the single hyperparameter, between 0 and 1.

The first term is fresh evidence. The second is inherited, and it passes through a valve that the attention weight opens or closes.

Since $s_i$ and $a$ are both at most one, $c_l$ stays between 0 and 1. A closed valve ($a$ near 0) caps the token's confidence at about $\alpha s_i$. With $\alpha = 0.2$, a token the model was certain about can still score only 0.2.

**A worked example, computed by me.** Take $\alpha = 0.2$, four tokens with probabilities 0.9, 0.8, 0.9, 0.9, and previous-token weights of 0.6, 0.1 and 0.6 for tokens two to four.

| Token | $s_i$ | $a$ | $c_i$ calculation | $c_i$ |
|---|---|---|---|---|
| 1 | 0.9 | none | $s_1$ | 0.900 |
| 2 | 0.8 | 0.6 | ${0.2} \times 0.8 + {0.8} \times 0.6 \times 0.900$ | 0.592 |
| 3 | 0.9 | 0.1 | ${0.2} \times 0.9 + {0.8} \times 0.1 \times 0.592$ | 0.227 |
| 4 | 0.9 | 0.6 | ${0.2} \times 0.9 + {0.8} \times 0.6 \times 0.227$ | 0.289 |

Token three is the interesting one. Its probability is 0.9, which looks safe, yet its confidence falls to 0.227 because the head stopped looking back. Token four recovers its attention but inherits the damage.

![Grouped bars for four illustrative tokens showing token probability staying high while recurrent confidence collapses at the low-attention token](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-2.webp)

*The same four tokens. Probability alone sees nothing unusual; the recurrent score does.*

**When it can fail.** The recurrence cannot tell a factual dip from any other dip. A new sentence, a list item or a topic change can all loosen the link to the previous token for harmless reasons. The paper tests variants that measure the drop relative to a running average (Table 8), and they do worse on average (0.366 at best against 0.413).

## Technique 3: from tokens and layers to one number

Errors come in two shapes. In a summary, small problems may be spread over many tokens. In a short factual answer, one token carries the whole mistake. The authors average the negative log confidence over the answer, which is perplexity applied to $c_l$ instead of $s$.

$$
u_l(\mathbf{y}) = -\frac{1}{N} \sum_{i=1}^{N} \log c_l(y_i)
$$

Higher $u_l$ means more uncertain. Then they take the worst layer:

$$
u(\mathbf{y}) = \max_{l \in \mathcal{L}} \; u_l(\mathbf{y})
$$

$\mathcal{L}$ is the set of layers used: from one third to two thirds of the depth, which is layers 10 to 22 for Llama-3.1 8B. Only answer tokens are scored; prompt tokens are excluded.

For my four tokens, $u_l$ is 0.838. Ordinary log perplexity on the same probabilities is 0.135. The recurrence turns a flat-looking answer into a suspicious one.

**The choices are mild.** Taking the maximum, the median or the mean over layers gives 0.413, 0.412 and 0.404 (Table 6). Using all layers in place of the middle third changes the average by 0.003 on the subset in Table 11. A single hand-picked layer (the 22nd) does slightly better, but finding it needs labels.

The token aggregation matters more. Summing log confidences without dividing by length gives 0.198, against 0.413 for the mean (Table 5). Longer answers would look more uncertain just for being long.

### The instruction-tuned variant

For chat models the authors swap the probability for an entropy-based signal, $s_i = \log |\mathcal{V}| + \sum_{v} P(v) \log P(v)$, where $\mathcal{V}$ is the vocabulary. In words, it is the maximum possible entropy minus the actual entropy. They also raise $\alpha$ to 0.9.

On Llama-3.1 8B Instruct the entropy signal lifts the mean from 0.367 to 0.400 (Table 10). One thing I could not resolve: as written, this $s_i$ is not scaled to the 0 to 1 range. For a vocabulary near 128,000 it can reach about 11.8 (my calculation), so "confidence" can exceed one and its negative log can go below zero. The text does not mention a normalisation.

No second model, no extra samples, no training. The code is published at github.com/mbzuai-nlp/rauq-hallucination-detection.

## Evaluation setup

The main score is **Prediction Rejection Ratio**, or PRR. Sort answers by uncertainty, throw away the most uncertain ones step by step, and track the average quality of what is left. PRR is normalised so that 0 is random ordering and 1 is the best possible ordering. The authors compute it only up to rejecting half the answers.

Quality means accuracy for MMLU and GSM8k, COMET (a learned translation quality score) for translation, and AlignScore elsewhere. For summaries, AlignScore compares the summary with the source document, so it measures factual consistency rather than usefulness.

There are twelve datasets: seven for question answering, three for summarisation and two for translation. There are nine models in total: four base 7B to 10B models in the main table, three other sizes and two instruction-tuned models in the appendix.

## Results

![Table of mean rejection scores for sixteen uncertainty methods across four base models and three task types](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-fig3.webp)

*Table 1 of the paper (credit: Vazhentsev et al.). RAUQ is the bottom row; higher is better.*

The mean column reads as follows.

| Method | Mean PRR | Extra generations? |
|---|---|---|
| RAUQ | 0.384 | No |
| Perplexity | 0.357 | No |
| Simple Focus | 0.326 | No |
| Max sequence probability | 0.318 | No |
| SAR (best sampling method on the mean) | 0.294 | Yes |
| Semantic Entropy | 0.240 | Yes |
| Attention Score | 0.106 | No |

RAUQ is first on QA and translation for all four models. It is first on summarisation for Llama and Gemma, and second for Qwen (0.213 against perplexity's 0.254) and Falcon (0.181 against Attention Score's 0.192).

The text says the QA and translation wins are by a sizable margin on every model. On Qwen QA the margin is 0.358 against 0.356 for a sampling method, which is not sizable.

The more striking result is that the cheap baseline, perplexity, beats every sampling method on the mean. That says something about this evaluation: with greedy answers and these quality metrics, spending five times the compute to sample did not pay.

### Where the gain over perplexity comes from

RAUQ with $\alpha = 1$ is exactly perplexity, so the difference between them isolates what attention and recurrence add. I subtracted the two rows of Table 21 (Llama-3.1 8B), dataset by dataset.

| Dataset | RAUQ minus Perplexity |
|---|---|
| SciQ | +0.262 |
| WMT19 | +0.093 |
| MMLU | +0.057 |
| WMT14 | +0.050 |
| CNN | +0.021 |
| GSM8k | +0.020 |
| TriviaQA | +0.016 |
| SamSum | +0.008 |
| CoQA | +0.006 |
| XSum | 0.000 |
| MedQUAD | -0.008 |
| TruthfulQA | -0.013 |
| **Mean** | **+0.043** |

SciQ alone accounts for about half of the mean gap. Without it, the mean gain on the other eleven datasets is about 0.023. The gain is real but uneven: clear on translation, MMLU and SciQ, and near zero on several others.

Still, this changes how I would pitch the method: a cheap upgrade over perplexity that sometimes helps a lot, rather than a uniform one.

### Against supervised probes

The paper also compares with probes trained on hidden states or attention, in two settings. **In-domain** trains on the target dataset. **Out-of-domain** trains on all the others and tests on the held-out one.

![Paired in-domain and out-of-domain mean scores for five supervised probes and RAUQ, showing the probes falling and RAUQ unchanged](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-4.webp)

*Redrawn from Tables 18 and 19, Llama-3.1 8B. Probes win at home and lose away; RAUQ has no home.*

In-domain, TAD reaches 0.538 and RAUQ 0.432. (RAUQ's mean differs from 0.413 because these tables cover a different set of datasets, without WMT14 and MedQUAD.) Out-of-domain, the best probe in the table, SATRMD+MSP, drops to 0.279.

The appendix text says RAUQ only trails the attention-based probes in-domain. Table 18 shows two hidden-state probes, Sheeps (0.511) and MIND (0.441), above it as well. If you have labels for your exact task, train a probe.

## What the ablations say

![Twelve small line charts of rejection score against the mixing weight for Llama-3.1 8B, with a vertical line at the chosen value](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-fig4.webp)

*Figure 4 of the paper (credit: Vazhentsev et al.). The mixing weight $\alpha$ on the horizontal axis, PRR on the vertical, one panel per dataset.*

Read the shapes, not only the peaks. At $\alpha = 0$, where token probabilities drop out after the first token, most curves sit near their floor. A little probability ($\alpha$ around 0.1 to 0.2) recovers nearly everything.

After that, many curves are flat all the way to $\alpha = 1$, which is perplexity. SciQ, WMT14, WMT19 and MMLU are the ones that bend, and they are the ones with the largest gains above. MMLU is the odd one out: it prefers $\alpha$ near 0, meaning almost pure attention.

The base value $\alpha = 0.2$ was chosen on a small out-of-domain subset for Llama-3.1 8B and then reused everywhere. 

Table 7 removes one ingredient at a time.

![Horizontal bars of mean score for the full update rule and four ablated variants](/imgs/blogs/efficient-hallucination-detection-for-llms-using-uncertainty-aware-attention-hea-3.webp)

*Redrawn from Table 7, Llama-3.1 8B, mean over twelve datasets.*

| Variant | Mean PRR |
|---|---|
| Full rule | 0.413 |
| Previous token's probability in place of its confidence | 0.399 |
| No recurrence (attention and fresh probability only) | 0.388 |
| No attention weight | 0.330 |
| Probability times attention, nothing else | 0.322 |

Removing attention costs 0.083; removing recurrence costs 0.025. So the head's weight is the larger ingredient, and memory is a smaller refinement. Note that 0.330 without attention is below plain perplexity (0.370): carrying confidence forward with no valve is worse than not carrying it at all.

### The head selection helps other methods too

Table 2 grafts the paper's ideas onto Attention Score, an earlier method that sums log attention weights. Its mean rises from 0.069 to 0.101 when prompt tokens are excluded, and to 0.144 with head selection, with much of that last step coming from MMLU (up 0.182). The full RAUQ reaches 0.413, so attention on its own is a weak score.

## Cost

| Method | Seconds per instance | Overhead reported |
|---|---|---|
| Max sequence probability | 1.16 | baseline |
| RAUQ | 1.17 | 0.3% |
| Semantic Entropy | 6.40 | 450% |
| SAR | 10.71 | 820% |

These are on one H100 with batch size one (Table 3). The rounded times imply 0.9% overhead rather than 0.3%, probably a rounding effect; either way it is under 1%.

One practical caveat of my own: fast attention kernels such as FlashAttention do not return attention weights. You would need an eager attention path for the middle layers, or a small extra step that recomputes just the previous-token entry. That entry is cheap, but the paper does not describe how it was extracted, so measure it on your own serving stack. Appendix Table 20 also swaps attention for an attribution score (Layer Integrated Gradients) and loses only 0.4%, though that route is far from free.

## Places where the paper disagrees with itself

These do not overturn the main trend, but they matter if you try to reproduce it.

| RAUQ, Llama-3.1 8B base | XSum | SamSum | CNN | Mean |
|---|---|---|---|---|
| Table 21 (main results) | 0.370 | 0.464 | 0.452 | 0.413 |
| Table 14 (head selection study) | 0.384 | 0.423 | 0.189 | 0.395 |
| Table 9 (probability signal, $\alpha = 0.2$) | 0.433 | 0.380 | 0.157 | 0.388 |

All three rows appear to describe the same default configuration, yet CNN ranges from 0.157 to 0.452. The paper does not explain the difference. Possibly Tables 9 and 14 come from a different run or data split.

MedQUAD is also reported as 0.241 in Tables 2 and 21 and as 0.249 in Tables 5 to 8. And the text says mean-of-logs aggregation is strongest on all datasets, while Table 5 shows other choices ahead on MMLU (0.658 against 0.549) and on a few others.

## A critical read

**What is convincing.** The signal is cheap, the method has almost no knobs, and it was tested on many models and datasets without per-dataset tuning. The ablation shows attention contributes something probabilities do not. The out-of-domain comparison is a fair argument for preferring an unsupervised score in deployment.

**What is missing.**

- No causal test. Ablating or boosting the selected head would show whether it takes part in producing errors or only reflects them.
- No error bars. Several headline gaps are a few hundredths, and MMLU and TruthfulQA have at most a couple of thousand examples.
- No check on which heads get selected. A comparison with known previous-token heads would answer the obvious objection.
- Short answers. MMLU is generated with at most three tokens, where "attention to the previous answer token" is a very thin signal.

**The error analysis is small but useful.** On TruthfulQA with Llama, the 20 highest-scoring answers were 95% wrong. The 20 lowest-scoring answers were still 50% wrong, mostly common misconceptions. A model that has learned a false belief recites it fluently, and no internal fluency signal will catch that.

Related work looks for the gap elsewhere, for example in [whether the model recognises the entity at all](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), or in [the shape of a token's path through the layers](/blog/paper-reading/ai-interpretability/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden). On whether a chosen head means the same thing in another training run, see [attention-head stability across seeds](/blog/paper-reading/ai-interpretability/quantifying-llm-attention-head-stability-implications-for-circuit-universality).

**What would change my mind.** I currently believe the previous-token weight carries real information about factual errors beyond token probability. I would drop that belief if a head chosen at random among those with high previous-token attention did as well, or if the gain over perplexity vanished once answers were matched for length and token probability. I would strengthen it if intervening on the head changed the error rate.

## When to use it

**Use RAUQ when** you host an open-weight model, already score with perplexity, and want a stronger ranking without sampling. It fits best for translation and multi-token factual answers, judging by the per-dataset gains.

**Skip it when** you only have an API, when you have labelled data for one fixed task, or when your errors are confident misconceptions. Also skip it if exposing attention weights would force you off your fast inference kernel.

**Before shipping,** run perplexity and RAUQ side by side on a few hundred labelled answers from your own traffic. If the two curves overlap, keep the simpler one.

## References

- Artem Vazhentsev, Lyudmila Rvanova, Gleb Kuzmin, Ekaterina Fadeeva, Ivan Lazichny, Alexander Panchenko, Maxim Panov, Mrinmaya Sachan, Preslav Nakov, Timothy Baldwin, Artem Shelmanov. *Efficient Hallucination Detection for LLMs Using Uncertainty-Aware Attention Heads*. ICML 2026, PMLR 306. [proceedings.mlr.press/v306/vazhentsev26a.html](https://proceedings.mlr.press/v306/vazhentsev26a.html)
