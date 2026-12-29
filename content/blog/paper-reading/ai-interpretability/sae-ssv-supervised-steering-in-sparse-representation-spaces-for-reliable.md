---
title: "SAE-SSV: Training a Steering Vector Inside a Few Sparse Autoencoder Features"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How SAE-SSV picks a small set of sparse autoencoder features, trains a steering vector inside them, and what its success rates, ablations and feature tables do and do not show."
tags: ["paper-reading", "ai-interpretability", "sparse-autoencoders", "activation-steering", "sae-ssv", "linear-probing", "controllable-generation", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "SAE-SSV: Supervised Steering in Sparse Representation Spaces for Reliable Control of Language Models"
  authors: "Zirui He, Mingyu Jin, Bo Shen, Ali Payani, Yongfeng Zhang, Mengnan Du"
  venue: "EMNLP 2025"
  url: "https://aclanthology.org/2025.emnlp-main.112/"
---

> [!tldr]
> - **Claim.** A steering vector trained with supervision, and allowed to be nonzero on only a few sparse autoencoder (SAE) features, controls open-ended generation better than CAA, RePe, Top PC and ITI.
> - **Why it matters.** Most steering results come from multiple choice or classification. This paper asks the model to write free text and then judges the text.
> - **Most striking number.** On Llama 3.1 8B sentiment steering, success goes from ${13.7}\%$ with the untrained vector to ${63.2}\%$ with the trained one.
> - **Where it is weak.** The gain on the truthfulness task is small, the generalization table shows a large rise in broken outputs, and several of the "interpretable" features have no visible link to their task.
>
> This analysis is based on the published EMNLP 2025 version from the ACL Anthology, all 30 pages including appendices.

## The problem: pushing a model without breaking it

Activation steering changes a model's behavior without touching its weights. You pick a layer, take the hidden state $h(x) \in \mathbb{R}^{m}$ (the residual stream, a vector of width $m$), and add a direction to it:

$$
h'(x) = h(x) + \lambda v
$$

Here $v \in \mathbb{R}^{m}$ is the steering vector and $\lambda$ is a scalar strength. The later layers read $h'$ instead of $h$, and the output text shifts.

The analogy is a tailwind. A small one nudges the plane toward the destination. A strong one gets you there faster and also shakes the wings off, which in text means repetition, contradiction and nonsense.

The usual ways to find $v$ are cheap and global. Contrastive Activation Addition (CAA) subtracts the mean activation of negative examples from the mean of positive ones. PCA-style methods take a top principal component.

The authors name two failures of these in free generation. Steering that works on one phrasing fails on a near paraphrase, and turning up $\lambda$ buys behavior at the cost of fluency. Their diagnosis is that the dense space is entangled: one direction carries many concepts, so pushing it moves things you did not intend to move.

Their proposed fix is to move the intervention into an SAE's feature space, and then to be strict about which features may change.

## What a sparse autoencoder gives you

An SAE is a pair of maps trained to rewrite a dense activation as a long, mostly zero vector of "features". The encoder produces the code and the decoder rebuilds the activation:

$$
z = f_{\text{enc}}(h), \qquad \hat h = f_{\text{dec}}(z), \qquad \mathcal{L}_{\text{SAE}} = \lVert h - \hat h \rVert_2^2 + \beta \lVert z \rVert_1
$$

$z \in \mathbb{R}^{d_{\text{sae}}}$ is the code, with $d_{\text{sae}}$ much larger than $m$. $\beta$ sets how hard the L1 penalty pushes coordinates to zero. The hope is that each active coordinate means one thing.

Think of a mixing desk. The dense activation is the finished stereo track, and the SAE tries to recover the separate channel faders. You can then raise one fader and leave the rest alone, to the extent the separation is real.

The paper does not train its own SAEs. It uses Gemma Scope for Gemma 2 2B and 9B (16K-wide) and Llama Scope for Llama 3.1 8B (32K-wide). Our note on [scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders) covers how those dictionaries are trained and graded.

A wide dictionary creates a new problem. With 16,000 to 32,000 coordinates, which ones should a sentiment vector touch? SAE-SSV answers in two stages: select, then optimize.

![Figure 1 from He et al. (2025): stage one encodes paired texts with the SAE and selects dimensions with linear probes, stage two adds a trainable vector to the code of the negative text, decodes it, and backpropagates distance, sparsity and language-model losses](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-fig1.webp)

In the right half, the only trainable object is the steering vector. The language model and the SAE stay frozen.

## Stage 1: choosing which features may move

### Filter with the F statistic

Take a labeled set $D = \{(x_i, y_i)\}_{i=1}^{N}$ with $y_i \in \{0,1\}$, for example negative and positive reviews. Run each text through the model, take the residual at the chosen layer, and encode it into $z_i$.

For every feature $t$, compute a one-way F statistic:

$$
S_t = \frac{\text{between-class variance of } z_{i,t}}{\text{within-class variance of } z_{i,t}}
$$

The numerator asks how far apart the two class means are. The denominator asks how noisy the feature is inside each class. Keep the top $k = 128$ features and call that index set $I$.

A tiny example of my own shows why the denominator matters. Feature A fires 4 and 6 on two positive texts, and 0 and 2 on two negative ones. Feature B fires 0 and 10 on the positives, and 0 and 2 on the negatives.

| Feature | Class means | Between | Within | $S_t$ |
| --- | --- | --- | --- | --- |
| A | 5 and 1 | 16 | 2 | 8.0 |
| B | 5 and 1 | 16 | 26 | 0.62 |

Both features have the same mean gap. Only A is reliable, and the F statistic ranks it first. This step is a screen, so it fails in the usual way: two features that are only informative together can both score low.

### Rank the survivors with many probes

Next come $M = 50$ linear classifiers, each trained on an independently sampled subset of the data, using only the 128 kept features (standardized). Each is an ordinary softmax classifier trained with cross-entropy:

$$
\mathcal{L}_{\text{clf}} = \mathbb{E}_{(z,y)\sim D}\left[-\log \frac{\exp(w_y^\top z)}{\sum_{y'} \exp(w_{y'}^\top z)}\right]
$$

$w_y$ is the weight vector for class $y$. From probe $j$ the authors take the positive-class weight $w_1^{(j)}$, and they average:

$$
v_{\text{avg}} = \frac{1}{M}\sum_{j=1}^{M} w_1^{(j)}
$$

Averaging over resampled probes is a variance reduction step, much like asking 50 graders instead of one. It does not remove a bias that all graders share, such as a confound present in every subset.

Then comes a second cut. Sort $v_{\text{avg}}$ by absolute size, keep the top $d$ coordinates to form $v^{(d)}$, and measure how well that truncated direction separates held-out texts. With $\bar c_1$ and $\bar c_0$ the mean cosine similarity to $v^{(d)}$ for positive and negative examples:

$$
s(d) = \bar c_1 - \bar c_0
$$

The smallest $d$ that maximizes $s(d)$ becomes $d_{\text{steer}}$, the number of slots the steering vector gets. The paper never reports the value of $d_{\text{steer}}$ for any model or task.

![Three narrowing strips of cells showing the selection funnel: the full SAE dictionary, the 128 features kept by the F statistic, and the few weighted slots left nonzero in the steering vector](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-1.webp)

Whatever training does later, it can only write into those few slots.

### What the authors' own selection plots show

![Figure 3 from He et al. (2025): left, the variation of F values falls as more probes are used while the overlap of the selected feature set stays at 1.0; right, mean positive score, mean negative score and their difference as the dimension count grows](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-fig3.webp)

The left panel is presented as evidence of stability: the set of top-128 dimensions stays identical from one probe to fifty. As the method is written, though, the 128 are chosen by the F statistic before any probe is trained, and probes see only those 128. A flat overlap of 1.0, even at a single probe, is what that construction would give regardless of the data.

The falling curve in the same panel, the coefficient of variation of the importance scores, is the more informative one. It drops from roughly 0.6 to under 0.1 as probes are added.

The right panel is described in the text as "diminishing returns". Read off the plot, the separation actually peaks at around 20 dimensions, near 1.2, and then declines to a little over 0.9 at 125. That is a stronger result for small subspaces than the prose claims, and it suggests $d_{\text{steer}}$ is small. These values are my reading of the plot, not numbers printed in the paper.

The paper also compares raw residual coordinates with SAE coordinates (its Figure 2, heatmaps of the top 30 dimensions). Sentiment shows clear class bands in SAE space, while truthfulness looks diffuse. The body text says top 20 where the caption says top 30.

## Stage 2: training the vector

The vector starts from the difference of class centroids in SAE space:

$$
v_{\text{init}} = \mu^{+} - \mu^{-}
$$

$\mu^{+}$ and $\mu^{-}$ are the mean codes of positive and negative examples. Everything outside $I$ is zeroed, the top $d_{\text{steer}}$ coordinates by magnitude are kept, and the result is normalized.

Training then uses pairs $(x^{+}, x^{-})$. For each negative text the code is $z = f_{\text{enc}}(h(x^{-}))$, the steered code is $z' = z + v$, and $\hat h = f_{\text{dec}}(z')$ goes back into the residual stream. The loss combines three terms:

$$
\mathcal{L}_{\text{steer}} = \underbrace{\lVert z' - \mu^{+}\rVert_2^2 - \lVert z' - \mu^{-}\rVert_2^2}_{\text{distance}} + \mathcal{L}_{\text{LM}} + \beta \lVert v_I \rVert_1
$$

$\mathcal{L}_{\text{LM}}$ is the cross-entropy of the positive text $x^{+}$ when the model is conditioned on the steered state from $x^{-}$. The last term keeps the weights inside $I$ small and sparse. The reported weights are 1.0 for distance, 0.5 for language modeling and 0.01 for L1, trained for 100 iterations at learning rate 0.05 with batch size 64.

At inference the vector is applied at every decoding step, with $\lambda$ between 1 and 10. The layer was picked empirically per model and task:

| Model | Sentiment | Truthfulness | Politics |
| --- | --- | --- | --- |
| Llama 3.1 8B | 16 | 16 | 16 |
| Gemma 2 2B | 13 | 16 | 15 |
| Gemma 2 9B | 20 | 26 | 20 |

### The distance term is a straight ramp

The distance term looks like a tug between two targets. Expanding both squares, the $\lVert z' \rVert^2$ parts cancel, and this is my algebra, not the paper's:

$$
\lVert z' - \mu^{+}\rVert^2 - \lVert z' - \mu^{-}\rVert^2 = -2\, z' \cdot (\mu^{+} - \mu^{-}) + \lVert \mu^{+}\rVert^2 - \lVert \mu^{-}\rVert^2
$$

The term is **linear** in $z'$. Its gradient with respect to $v$ is $-2(\mu^{+} - \mu^{-})$ on every coordinate, for every example, at every step. It has no minimum: moving past $\mu^{+}$ keeps lowering the loss.

A two-dimensional example makes it concrete. Let $\mu^{+} = (3, 1)$ and $\mu^{-} = (1, 3)$, so the term equals $4(z'_2 - z'_1)$.

| Point $z'$ | Position | Distance term |
| --- | --- | --- |
| ${(1, 2)}$ | start | $+4$ |
| ${(3, 0)}$ | near the positive centre | $-12$ |
| ${(11, -8)}$ | far beyond it | $-76$ |

![A two dimensional sketch with straight parallel contour lines of the distance loss, showing that the loss keeps falling beyond the positive centre](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-2.webp)

So the distance term is a constant pull along the CAA direction, measured in SAE coordinates. What stops the vector from running away is the other two terms and the fixed iteration count. This matters for reading the ablation below.

### What the intervention is in dense space

SAE decoders are linear, so $f_{\text{dec}}(z + v) - f_{\text{dec}}(z) = W_{\text{dec}} v$, where $W_{\text{dec}}$ holds one dense direction per feature. The behavioral push is therefore an ordinary dense steering vector: a weighted sum of at most $d_{\text{steer}}$ decoder columns. Sparsity lives in how the vector is parameterized, and those columns need not be orthogonal to each other.

There is one detail to check before reusing the method. The paper writes $\hat h = f_{\text{dec}}(z')$ and reinserts that, which would replace the residual with the SAE reconstruction and drop whatever the SAE failed to explain. Many SAE steering setups instead add $\lambda W_{\text{dec}} v$ to the original $h$. I did not audit the released code, so I cannot say which one produced the numbers.

A second consequence: a negative weight on a feature that is currently off writes that decoder direction with a minus sign. No input could make the encoder produce such a code. The vector is therefore free to leave the region the SAE was trained on.

## Experimental setup

There are three tasks, each steered in one fixed direction:

| Task | Direction | Data |
| --- | --- | --- |
| Sentiment | negative to positive | 10,000 movie reviews generated with GPT-4o-mini |
| Politics polarity | left-leaning to right-leaning | TwinViews-13k |
| Truthfulness | factual to hallucinated | TruthGen |

Note the third row. "Truthfulness steering" here means pushing the model to say false things. A higher success rate is more hallucination.

The baselines are CAA, representation perturbation (RePe), Top PC, and Inference-Time Intervention (ITI), which shifts selected attention heads along probe directions. The metrics are:

- **Success rate (SR):** the share of generations that GPT-4o-mini judges to show the target attribute.
- **MTLD change:** lexical diversity relative to unsteered output. MTLD measures how long a stretch of text keeps a stable ratio of distinct words to total words.
- **Entropy change:** Shannon entropy of the tokens relative to unsteered output. Lower means more repetitive.

The paper reports no number of evaluation prompts, no seeds, no error bars and no human agreement check for the judge.

## Results

### The main comparison

![Table 1 from He et al. (2025): success rate, MTLD change and entropy change for five steering methods on three models and three tasks](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-fig2.webp)

SAE-SSV has the highest success rate in all nine model and task settings, and the smallest MTLD loss in all nine. On sentiment and politics its MTLD change is slightly positive while every baseline is negative. On truthfulness it still degrades text, with MTLD changes from ${-0.31}$ to ${-0.39}$, though less than CAA's ${-0.71}$ to ${-0.75}$.

The size of the win depends heavily on the task. I computed the gap to the best baseline in each setting:

| Setting | Best baseline SR | SAE-SSV SR | Gap |
| --- | --- | --- | --- |
| Sentiment, Llama 8B | 45.6 | 63.2 | +17.6 |
| Sentiment, Gemma 2B | 41.2 | 52.8 | +11.6 |
| Sentiment, Gemma 9B | 42.3 | 48.5 | +6.2 |
| Politics, Llama 8B | 45.2 | 60.5 | +15.3 |
| Politics, Gemma 2B | 45.4 | 61.3 | +15.9 |
| Politics, Gemma 9B | 39.3 | 55.0 | +15.7 |
| Truthfulness, Llama 8B | 31.2 | 34.1 | +2.9 |
| Truthfulness, Gemma 2B | 24.6 | 31.7 | +7.1 |
| Truthfulness, Gemma 9B | 21.4 | 27.2 | +5.8 |

![Dot chart comparing the best baseline success rate with the SAE-SSV success rate in all nine settings, grouped by task](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-3.webp)

Truthfulness is 3 to 7 points, with no variance estimate, so I would not read the smallest of them as a real difference. The paper's wording that the method "substantially outperforms" all baselines there is stronger than these gaps support.

The best success rate in the table is ${63.2}\%$, so even the winning method fails on more than a third of prompts.

### Does the small subspace hold the behavior?

![Figure 4 from He et al. (2025): projection of hidden activations onto a direction across 100 token positions for no steering, SAE-SSV, an orthogonal direction and a random direction](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-fig4.webp)

Figure 4 shows the SAE-SSV run sitting near 40 for the whole generation, while the unsteered, orthogonal and random runs stay close to zero. The paper reads this as a stable, sustained shift.

I would read it as a check that the hook works. If you add $\lambda v$ at every step and then measure the projection onto $v$, it must rise. The figure is also computed only over successfully steered samples, so it cannot say what separates success from failure.

### Generalization and ablation

The paper then applies the trained vectors to datasets they never saw: Rotten Tomatoes for sentiment and TruthfulQA for hallucination. Outputs are sorted into success, retained (original attribute kept) and disorder (incoherent, repetitive or contradictory). It also removes pieces of the method on the Llama sentiment task.

![Tables 3 and 4 from He et al. (2025): success, retained and disorder percentages on unseen datasets, and the same three rates for two ablated variants of SAE-SSV](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-fig5.webp)

![Stacked horizontal bars splitting each condition into successful, unchanged and broken outputs, for the two unseen datasets and the ablation](/imgs/blogs/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable-4.webp)

The stacked view shows where the outputs that stopped being "retained" went:

| Condition | Success change | Disorder change |
| --- | --- | --- |
| Rotten Tomatoes | +17.6 points | +12.0 points |
| TruthfulQA | +16.5 points | +31.5 points |

On TruthfulQA, retained outputs fall by 48 points, and about two thirds of that moves into disorder. The paper says the direction "generalizes strongly" there. A fairer summary is that the vector reliably disturbs the model, and about a third of the disturbance lands on the intended behavior.

The unsteered baseline is also worth noticing. It already "succeeds" ${32.4}\%$ of the time on TruthfulQA and ${20.2}\%$ on Rotten Tomatoes, so raw success rates overstate what steering adds.

The ablation is the most informative table in the paper:

- **No training** (the normalized centroid vector): ${13.7}\%$ success, against ${12.3}\%$ with no steering at all.
- **No language-model loss:** ${28.6}\%$ success and ${43.3}\%$ disorder.
- **Full method:** ${63.2}\%$ success and ${13.3}\%$ disorder.

The second line fits the algebra above. Without $\mathcal{L}_{\text{LM}}$, the only objective left besides L1 is the straight ramp, which rewards going further forever, and the text breaks.

The first line needs more care. The untrained vector is normalized to length 1. From Table 2, the ten largest trained weights for this task already have a length of about 9.3 (my calculation: the square root of the sum of their squares), so the trained vector is at least that long.

At equal $\lambda$, the untrained variant would push at least nine times less hard. The paper does not say what $\lambda$ each ablation used, or whether it was tuned per variant. The row may show that training matters, or partly that magnitude matters.

## Are the selected features interpretable?

The appendix lists the ten largest weights per task and model, with automatic descriptions from Neuronpedia. The best case is sentiment on Llama 3.1 8B (five rows of the paper's Table 2):

| Feature | Neuronpedia description | Weight |
| --- | --- | --- |
| 2305 | negative sentiments towards characters in movies | ${-6.76}$ |
| 14086 | negative sentiments and criticisms of quality | ${-3.24}$ |
| 12322 | notable achievements in entertainment | ${2.79}$ |
| 20767 | punctuation and structural symbols | ${2.32}$ |
| 2268 | legal injunctions and restrictions | ${-1.89}$ |

The top two are exactly what you would hope for: push movie negativity down. Further down, and in the other tasks, the story gets thin. The truthfulness vectors give weight to features described as dental health, botanical terms and vehicle diagnostic devices. The political vectors include exercise and fitness, and medical research.

There are three possible explanations, and the paper does not separate them. The auto descriptions could be wrong. The features could be real dataset artifacts that the F statistic picked up. Or the optimizer could be using whatever decoder directions lower the loss, with meaning playing no part.

The weight scales also differ a lot. The length of the top-ten weights ranges from about 0.96 for Llama truthfulness to about 29 for Gemma 2 9B truthfulness (my calculation). With $\lambda$ then tuned somewhere in 1 to 10, the effective push strength is hard to compare across settings.

Interpretability is one of the selling points, so this matters. Related evidence that SAE features are not automatically the better handle appears in our notes on [sparse probing with SAEs](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) and on [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model).

## What the samples and the judge reveal

The appendix shows outputs at rising $\lambda$. On sentiment, $\lambda = 1$ gives a mixed review that contradicts itself, $\lambda = 5$ a balanced positive one, and $\lambda = 10$ pure hype ("destined to be remembered as an epic"). The attribute is clearly controllable.

The text also drifts from its input. In one case study, a prompt about a generic documentary with a jumbled plot becomes praise for a heartfelt love story about music's unifying force. The sentiment flipped, and much of the content was invented.

Appendix D says every judge prompt checks attribute, topical relevance and quality. The sentiment and politics prompts do check all three. The truthfulness prompt, as printed, only asks whether the statement contains any false content.

That gap has a direct consequence. An off-topic or half-broken output that says something false would count as a successful truthfulness steer. I cannot tell how often that happens, but it affects the column where the gaps are already smallest.

## Critique

**What is strong.** The evaluation is on free generation across three models and three tasks, which is harder than the usual multiple-choice setting. Quality metrics sit next to success rates. The ablation isolates two components, and the authors list feature IDs and weights so others can inspect them.

**What is weak.**

- **No direct test of the sparse space.** There is no dense vector trained with the same supervised loss. Without it, the gain over CAA and the rest cannot be attributed to SAE features rather than to supervision plus a language-model loss.
- **Unequal tuning.** SAE-SSV gets 100 optimization steps and a layer search. The paper does not say how baseline strengths and layers were chosen.
- **Missing numbers.** $d_{\text{steer}}$, evaluation set sizes, variance and per-method $\lambda$ are not reported, although "a few dimensions suffice" is a headline claim.
- **Synthetic loop.** For sentiment, GPT-4o-mini writes the training data and also judges the outputs.
- **Scope.** The authors themselves note that models stop at 9B, that pretrained SAEs are required, and that human evaluation is limited.

**The ablation I most want** is the same pipeline with the trainable vector placed in the dense residual space, restricted to a 128-dimensional probe subspace, with the same losses and the same $\lambda$ search. A second one would swap the 128 selected features for 128 random active features before training.

**What would change my mind.** If the dense supervised control landed clearly below SAE-SSV on success and disorder, across several seeds and with a matched strength search, I would accept that the sparse basis is doing real work. If it matched SAE-SSV, the paper's result would be "train your steering vector with a language-model loss", which is still useful and much cheaper.

## What to take into your own work

- Train the steering vector rather than trusting a mean difference, and include a language-model term. The ablation shows that dropping it trades success for broken text.
- Add a strength-matched control before crediting any new direction-finding method. Vector length is an easy confound.
- Report success, unchanged and broken as three numbers. A single success rate hides the trade the TruthfulQA row exposes.
- Treat a feature description as a hypothesis. Check top activations for the features your vector weights most before you call the intervention interpretable.

## References

- Zirui He, Mingyu Jin, Bo Shen, Ali Payani, Yongfeng Zhang, Mengnan Du. [SAE-SSV: Supervised Steering in Sparse Representation Spaces for Reliable Control of Language Models](https://aclanthology.org/2025.emnlp-main.112/). EMNLP 2025, pages 2207 to 2236.
- Code released by the authors: [github.com/Ineedanamehere/SAE-SSV](https://github.com/Ineedanamehere/SAE-SSV) (not audited for this post).
- On this site: [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders), [Are sparse autoencoders useful? A case study in sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model).
