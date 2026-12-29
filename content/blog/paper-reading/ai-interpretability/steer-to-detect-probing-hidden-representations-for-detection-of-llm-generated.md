---
title: "Steer-to-Detect: Bend an LLM's Hidden States Until Machine Text Stands Out"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a single learned vector injected into a frozen observer model turns its hidden states into an LLM-text detector, what the guarantees cover, and where the evidence is thinner than the headline."
tags: ["paper-reading", "activation-steering", "llm-detection", "representation-engineering", "hypothesis-testing", "von-mises-fisher", "interpretability", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Steer-to-Detect: Probing Hidden Representations for Detection of LLM-Generated Texts"
  authors: "Luxu Liang and Xiang Li"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.12890"
---

> [!tldr]
> - **Problem.** Hidden states of a language model carry a signal that separates human from machine writing, but the two classes overlap a lot.
> - **Idea.** Add one learned vector to a frozen "observer" model at an intermediate layer, then score each text by how far its pooled representation leans toward the machine class.
> - **Guarantees.** A finite-sample bound on false positives from threshold calibration, and a bound on lost detection power under an idealized distribution model.
> - **Surprising result.** In the main benchmark the method is often near 99.9 percent true positives at 0.01 percent false positives, including in many cells on generators it never trained on.
> - **Caveats.** Performance depends heavily on the observer model, paraphrasing still hurts badly, and a plain logistic regression on unsteered states comes close in the one comparison that tests it.

A note on sources. I read the arXiv version, [2605.12890v2](https://arxiv.org/abs/2605.12890) dated 30 September 2026, which carries the NeurIPS 2026 footer. The venue page is the [NeurIPS poster](https://neurips.cc/virtual/2026/poster/153916). Any number I computed myself is labelled author-computed.

## The problem: a faint signal in a crowded space

Detecting machine-written text without any help from the generator is called **passive detection**. You get a string and must decide between two hypotheses: a human wrote it, or a model did. A watermark, which the generator plants on purpose, is not available here.

Many older passive detectors look at the output of a scoring model. They ask how likely each token was, how the likelihoods rank, or how the probability changes when the text is perturbed. These signals get weaker as generators get better, because better generators write more like people.

A newer line of work looks inside the model instead. The hidden state at each layer is a long list of numbers, and it holds information that never reaches the output probabilities. A detector called RepreGuard already uses these internal states. The paper's complaint is that the raw states for the two classes still overlap heavily.

So the question becomes: can you change how the representation forms, so that the two classes separate? All weights stay frozen. The tool is activation steering, usually used to change what a model says (see [Kernelized Activation Steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) and [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models)). Here it changes what a model notices.

## What the paper contributes

1. A two-stage detector, **Steer-to-Detect (S2D)**: learn a steering vector, then run a likelihood-ratio test on the steered representation.
2. A finite-sample, high-probability bound on the false positive rate after calibrating the threshold on human text.
3. A bound on excess false negatives relative to an oracle, under a directional Gaussian model, plus an analysis of distribution shift.
4. Experiments across four domains, four source generators, paraphrase and perturbation attacks, and a newer benchmark of AI revisions.

## Method

![Figure 1 from Liang and Li: Phase I steers the observer model and learns the vector, Phase II scores unseen text against a calibrated threshold](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-fig1.webp)

### Technique 1: pooling one text into one point on a sphere

**The problem.** A transformer produces one vector per token per layer. A detector needs one vector per document.

**Analogy.** Think of summarising a long meeting by averaging only the closing remarks of the last few speakers. The end of a discussion tends to hold what the group concluded.

**Mechanism.** The authors keep the final fraction $K$ of non-padding tokens. Later tokens in a causal model have seen more context. They then average those tokens over the last $N$ layers, and finally scale the result to length one.

$$
\bar m(x)=\frac{1}{N\,|I_K(x)|}\sum_{\ell=L-N+1}^{L}\ \sum_{t\in I_K(x)} h_{\ell,t}(x),\qquad
f_\theta(x)=\frac{\bar m(x)}{\lVert \bar m(x)\rVert}
$$

Here $x$ is the text, $L$ is the number of layers, $h_{\ell,t}(x)\in\mathbb{R}^d$ is the hidden state at layer $\ell$ and token $t$, $I_K(x)$ is the index set of kept tokens, and $d$ is the hidden size. The output $f_\theta(x)$ lives on the unit sphere $\mathbb{S}^{d-1}$. The default uses $N=8$ layers and $K$ equal to 25 percent.

**Why normalise?** The authors measure that representation lengths are tightly concentrated. For Llama-3.1-8B the mean norm is about 18.8 across four datasets, with a spread of roughly one unit. If length barely varies, the direction is where the information is.

**When it fails.** Averaging throws away position. A document that is mostly human with one machine paragraph near the start would be invisible to a pool that reads only the end. The authors list a related limitation: S2D is a document-level detector and does not localise mixed authorship.

The sketch below runs this on made-up numbers.

![Redrawn illustration: the last quarter of the tokens from the last eight layers are averaged, scaled to length one, and scored against the two class means](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-1.webp)

### Technique 2: the steering vector

**The problem.** The pooled points of human and machine text sit on top of each other.

**Analogy.** A polarising filter does not add light to a scene. It changes how light passes through, so that two surfaces that looked alike now look different. The steering vector plays that role inside the observer.

**Mechanism.** At one chosen layer $\ell$, the same vector $v$ is added to the hidden state of every valid token:

$$
h_{\ell,t}(x)\leftarrow h_{\ell,t}(x)+v
$$

The rest of the network is untouched and frozen. The perturbed states pass through all later blocks, so the final pooled vector $f_{\theta,v}(x)$ is a nonlinear function of $v$. The default injects at layer 11 of Llama-3.1-8B (32 layers) into the residual stream. That sits below the pooled layers 25 to 32, so the injection has many blocks to act before anything is read.

This is the part that matters. Adding the same vector to every input would be useless if it only translated all the points by the same amount. It is useful because the later attention and feed-forward blocks respond differently to different inputs.

The appendix checks this. With Meta-Llama-3-8B, the authors measure how the score changes when steering is switched on. The average change is negative 1.671 for human text and positive 0.388 for machine text, a contrast of 2.059. One vector, two very different effects.

**What does the vector mean?** Not much that you can read off. The authors project it onto the vocabulary and find the best-aligned tokens are a mix of multilingual fragments and subwords, with a maximum absolute cosine similarity of only 0.074. Tokens whose logits move most between classes include "incumbent", "subsequently" and "plethora", which hint at formal register. Yet the vocabulary alignment predicts the logit changes poorly: rank correlations of 0.061 and negative 0.035, and no overlap between the top 50 lists. The honest reading is that $v$ is a context-dependent nudge, not a named feature.

### Technique 3: learning the vector with a two-speed loop

**The problem.** You need an objective that says "pull the classes apart", and you need class centres to pull them apart from, while the centres move as $v$ changes.

**Analogy.** Picture a slow sculptor and a fast assistant. The sculptor reshapes the clay a little. The assistant immediately re-marks where the two piles are centred. Then the sculptor works again.

**Mechanism.** Each class gets a mean direction $\mu_c$ on the sphere, with $c=0$ for human and $c=1$ for machine. The probability of a label is a softmax over cosine similarities:

$$
q_\beta(y\mid f_{\theta,v}(x),\mu_0,\mu_1)=\frac{\exp\!\big(\beta\,\mu_y^{\top} f_{\theta,v}(x)\big)}{\sum_{c\in\{0,1\}}\exp\!\big(\beta\,\mu_c^{\top} f_{\theta,v}(x)\big)}
$$

The symbol $\beta$ is an inverse temperature that sharpens or softens the softmax. Its default is 2.5. This form comes from the **von Mises-Fisher (vMF)** distribution, which you can think of as a Gaussian bump drawn on a sphere. Its density is proportional to $\exp(\kappa\,\mu^{\top}f)$, where $\kappa$ measures how tightly points cluster around $\mu$. With two classes sharing $\kappa$ and equal priors, Bayes' rule gives this softmax with $\kappa$ in place of $\beta$. The authors swap in a tunable $\beta$ for training.

Training maximises the average log probability of the true labels:

$$
(\hat v,\hat\mu_0,\hat\mu_1)=\arg\max_{v,\;\mu_0,\mu_1}\ \frac{1}{n_1}\sum_{i=1}^{n_1}\log q_\beta\big(y_i\mid f_{\theta,v}(x_i),\mu_0,\mu_1\big)
$$

Here $n_1$ is the number of training texts. The two sets of unknowns update at different speeds. The vector takes small gradient steps with learning rate $\eta$. The mean directions use an exponential moving average (EMA) with coefficient $\rho$ and are projected back onto the sphere:

$$
\mu_c\leftarrow\frac{(1-\rho)\,\mu_c+\rho\,\bar z_c}{\lVert(1-\rho)\,\mu_c+\rho\,\bar z_c\rVert}
$$

The symbol $\bar z_c$ is the average steered representation of class $c$ in the current mini-batch.

**Worked step.** Take $\mu_c=(1,0)$, a batch mean $\bar z_c=(0.6,0.8)$, and $\rho=0.9$. The blend is $(0.64,0.72)$ with length 0.963, so the new mean is about $(0.664,0.747)$. A large $\rho$ means the centre mostly follows the latest batch.

**Worked classification.** Suppose a text has $\mu_1^{\top}f=0.60$ and $\mu_0^{\top}f=0.20$. The two logits are 1.5 and 0.5, so the machine probability is $1/(1+e^{-1})\approx 0.731$.

In code the loop is short. This is my sketch from the algorithm in the appendix, not the authors' code:

```python
v = zeros(d, requires_grad=True)          # steering vector, starts at zero
mu = random_unit(2, d)                    # human, machine mean directions
opt = AdamW([v], lr=1e-3)

for epoch in range(10):
    for batch, y in loader(train, size=8):
        f = pool_and_normalise(observer(batch, add_at_layer=(11, v)))
        logits = 2.5 * f @ mu.T
        loss = cross_entropy(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        for c in (0, 1):                  # fast process, no gradient
            z = f[y == c].mean(0).detach()
            mu[c] = normalise((1 - 0.9) * mu[c] + 0.9 * z)
```

The optimiser is AdamW with learning rate 0.001, batch size 8, and 10 epochs. The paper states the EMA decay for centroid updates is 0.9. Its formula multiplies the new batch mean by $\rho$, and I used $\rho=0.9$ in the sketch. If "decay 0.9" instead means the old mean is kept with weight 0.9, then $\rho=0.1$. The text does not settle it, and it matters, because the theory below wants $\rho$ small.

![Redrawn illustration of the geometry: without the vector the two classes crowd one arc, with it the class means swing apart](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-2.webp)

The picture above is schematic.

### Technique 4: scoring and calibrating the threshold

**The problem.** A detector used for academic integrity must not accuse humans often. You want to fix the false positive rate, not maximise average accuracy.

**Mechanism.** Under the vMF model the Neyman-Pearson lemma says the most powerful test uses the log-likelihood ratio. With shared $\kappa$, it reduces to a projection:

$$
S(x)=\kappa\,(\mu_1-\mu_0)^{\top} f_{\theta,v}(x)
$$

Since $\kappa$ is positive it only rescales the score, so the detector drops it. A text is called machine-written when $S(x)$ exceeds a threshold $\tau$. The threshold comes from a separate calibration set of $n_2$ human texts:

$$
\hat\tau_\alpha=\inf\Big\{\tau:\ \frac{1}{n_2}\sum_{i=1}^{n_2}\mathbb{1}\big(S(x_i^-)>\tau\big)\le\alpha\Big\}
$$

The symbol $\alpha$ is the target false positive rate and $x_i^-$ is a human calibration text.

**Worked example.** Ten human scores, sorted: 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.21, 0.25, 0.31, 0.44. With $\alpha=0.2$, at most two scores may exceed the threshold, so $\tau=0.25$. The text from the earlier example has score $0.60-0.20=0.40$ and is flagged.

The appendix also offers a threshold from the Youden index, which maximises true positive rate minus false positive rate. In their Table 6, at a 1 percent target, the calibrated threshold realises false positive rates between 0.80 and 1.30 percent. The Youden threshold is more conservative at 0.00 to 0.20 percent, and it gives up power on Google-PaLM (85.70 against 92.10 percent).

## Theory: what the guarantees actually say

### False positives

Theorem 3.1 states that, with probability at least $1-\delta$ over the calibration draw, the true false positive rate exceeds the target by no more than:

$$
P_0\big(\hat\phi(X^-)=1\big)-\alpha\ \le\ \sqrt{\frac{\log(2/\delta)}{2n_2}}+\frac{1}{n_2}
$$

Here $\hat\phi$ is the detector and $\delta$ is the allowed failure probability. The bound needs the human scores to be continuous and the calibration texts to come from the same distribution as test-time human texts. It does not depend on the model, only on $n_2$ and $\delta$.

That makes it easy to evaluate. These are my own computations at $\delta=0.05$:

| Calibration texts $n_2$ | Bound on extra false positive rate |
| --- | --- |
| 100 | 14.6 points |
| 1,000 | 4.4 points |
| 10,000 | 1.4 points |
| 100,000 | 0.43 points |

So with 1,000 human calibration texts and a 1 percent target, the theorem only promises at most about 5.4 percent. It cannot certify a 0.01 percent operating point at any realistic size. I did not find a calibration set size stated in the paper. The bound is loose, since it controls the whole score distribution uniformly, while the realised rates in Table 6 sit close to target.

![Redrawn chart, author-computed from Theorem 3.1: the guaranteed slack on false positives shrinks only with the square root of the calibration set](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-4.webp)

A related point: Tables 2 and 3 report true positive rates read from the test ROC curve at fixed false positive rates. That evaluates ranking quality. It does not exercise the calibration procedure that the theorem is about. Table 6 is where calibration is tested.

### Missed detections

Theorem 3.3 compares the learned detector with an oracle that knows the true class means, both reading the same steered representation at the same training step. The gap in true positive rate splits into two pieces. The first is an estimation error, with a part that decays geometrically in training steps plus noise terms that shrink when $\rho$ is small and $\eta$ is much smaller than $\rho$. The second is a calibration error that shrinks with $n_2$.

The paper is explicit that this is not a claim about finding the best possible vector. It only says the class means and threshold are estimated well for whatever vector you have.

The model assumption is strong. It takes the steered features to be exactly vMF in each class with a shared concentration. The authors show the unsteered features look unimodal, which is supportive but not a proof. Their appendix also bounds how both error types grow when the distribution shifts by a Wasserstein distance, and the answer is what you would expect: both can get worse.

## Experiments and results

**Data.** The main benchmark is DetectRL: academic abstracts, news summaries, creative writing and user reviews, with 2,800 human and machine pairs per domain from GPT-3.5-Turbo, Claude-Instant, Google-PaLM and Llama-2-70B. Each run trains on 512 pairs and tests on 1,000 pairs, repeated five times. Test texts average about 267 tokens.

**Baselines.** Eight train-free and five trained detectors, including RepreGuard (which reads hidden states) and Learn-to-Distance (L2D, which uses rewriting).

### Across generators

A detector trained on one generator and tested on others is the realistic setting. Here is a slice of Table 2, training on ChatGPT, with AUROC and true positive rate at 1 percent false positives in percent.

| Method | Test on ChatGPT | Test on Google-PaLM | Test on Claude-Instant |
| --- | --- | --- | --- |
| RoBERTa-Large | 98.99 / 98.90 | 98.08 / 45.60 | 98.95 / 76.90 |
| ImBD | 99.94 / 99.90 | 99.65 / 95.30 | 86.18 / 25.20 |
| L2D | 99.99 / 100.0 | 86.55 / 57.80 | 83.80 / 40.10 |
| RepreGuard | 99.84 / 99.80 | 97.19 / 81.40 | 98.25 / 78.53 |
| S2D | 99.99 / 100.0 | 98.93 / 91.93 | 98.31 / 83.02 |

S2D is best or close to best in most cells, but not all. On Google-PaLM, ImBD beats it at this setting (95.30 against 91.93 at 1 percent). When trained on Claude-Instant, ImBD again beats it on PaLM (97.40 against 92.58). The paper says S2D "remains competitive against most baselines" out of distribution, and that is the right level of claim.

The clearest failure of a standard approach is RoBERTa trained on Claude-Instant and tested on ChatGPT: 14 percent true positives at 1 percent false positives, against 99.98 for S2D.

A caveat on the strictest column. There are only 1,000 human test texts, so a 0.01 percent false positive rate falls between zero false positives and one. The value is a linear interpolation. The appendix checks this on 21,686 human and 20,000 machine texts and finds gaps of at most 0.09 points across three methods.

### Under attack

![Redrawn chart of Table 3: true positive rate at 1 percent false positives under paraphrase and perturbation attacks](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-3.webp)

The attacks are the ones that matter in practice. Perturbations such as character or word swaps do limited damage to S2D: it keeps above 90 percent true positives. Paraphrasing is different. Under a polishing rewrite, S2D falls from 96.68 to 23.60 percent at 1 percent false positives.

That is the best of the four compared detectors, and it is still a failure for any use that needs to catch rewritten text. On that same row S2D's AUROC (82.06) is below RepreGuard's (83.88), so "best" depends on which metric you pick.

Back translation costs about 29 points, and the DIPPER paraphraser about 12. The authors credit robustness to representation reshaping. I would call that a hypothesis, since the attack experiments do not include an unsteered S2D.

### What steering adds

![Figure 2 from Liang and Li: robustness to text length, effect of the injection layer, and a heatmap over token fraction and number of layers](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-fig2.webp)

Panel (b) shows that injecting at intermediate layers works far better than very early ones, and the exact hook point inside a block (residual, attention output, or MLP output) matters much less. A sweep over three model sizes finds usable ranges of normalised depth 0.25 to 0.375 for a 1B model, 0.25 to 0.50 for an 8B model, and 0.25 to 0.625 for a 70B model. The best layers are 4 of 16, 12 of 32 and 40 of 80. There is no clean scaling rule.

Panel (c) is stranger. Performance is strong at both extremes (few tokens and few layers, or many tokens and many layers) and worse in between. The authors offer a story about signal concentration versus aggregation. No experiment tests it.

![Figure 4 from Liang and Li: left, score distributions without and with steering; right, performance against training set size](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-fig3.webp)

On the left, the overlap between human and machine score distributions drops from 0.1443 without the vector to 0.0433 with it. On the right, S2D stays strong down to very small training sets, while L2D degrades sharply. The text says 16 pairs already work, with a small dip early on as sample size grows.

The cleaner test is Table 12, on the newer OpAI-Bench, where the same pooled representations without steering feed a logistic regression, a linear SVM or a small MLP. The observer here is Llama-3-8B. Revision levels v4, v6 and v8 mean roughly 50, 75 and 100 percent of sentences edited by AI.

| Revision, setting | Logistic regression | S2D |
| --- | --- | --- |
| v4 out of distribution | 0.87 / 0.34 | 0.90 / 0.38 |
| v6 out of distribution | 0.96 / 0.71 | 0.96 / 0.71 |
| v8 out of distribution | 0.96 / 0.79 | 0.97 / 0.81 |

Cells are AUROC and true positive rate at 1 percent. The gain over a linear probe is zero to a few points. In distribution at v4, the MLP even reaches 0.50 at 1 percent against 0.44 for S2D. The authors also say this comparison cannot separate steering from the different readout.

My reading is that, on this benchmark, most of the accuracy comes from the pooled hidden states themselves, and steering adds a smaller margin. That is still useful. It is a more modest claim than the histograms suggest.

### Observers, length and cost

![Table 5 from Liang and Li: detection performance for nine observer models](/imgs/blogs/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated-fig4.webp)

The observer choice dominates. Llama-3.1-8B, Qwen2.5-7B and Falcon-7B reach about 99.6 percent AUROC or better. Mistral-7B-v0.3 reaches 68.52 and Gemma-2-9B 76.54, with large variance. OPT-2.7B, a small and old model, does very well. The authors say scale, recency and instruction tuning do not explain this, and recommend picking the observer on a validation set, using pre-steering overlap as a diagnostic.

So "frozen observer plus one vector" is cheap, but it needs a model search first. Nothing in the paper predicts which model will work.

On longer inputs, a separate diagnostic set with Meta-Llama-3-8B shows AUROC rising from 0.9107 at 256 tokens to 0.9999 at 4,096, with overlap falling from 0.105 to 0.036. Injecting at every token does not collapse the representation in this range. Note that 0.91 at 256 tokens on that set is far below the main benchmark numbers, which tells you how much the data mix matters.

On cost, inference takes 0.30 seconds per sample on an A100, against 0.32 for RepreGuard, 0.50 for Binoculars and 2.03 for L2D with rewrite generation excluded. Training takes 759 seconds, the lowest of the trainable methods compared. On this mixed set L2D's AUROC is 98.96 against 98.90 for S2D, but S2D has the slightly higher true positive rate at 1 percent (97.75 against 97.60).

### Against watermarking

The authors also compare with detectors that know the watermark (Gumbel-max, green-red and SynthID), an unfair fight they acknowledge. The text says S2D performs better at low temperature, where watermark signals are weak. That is only partly true. At temperature 0.3 and 64 tokens, S2D wins for green-red (96.7 against 82.0 AUROC) and for SynthID (85.1 against 81.8), but loses heavily on Gumbel-max (77.6 against 99.9). The statement needs a "for some schemes". Background: [Safety, Watermarking, and Provenance](/blog/machine-learning/image-generation/safety-watermarking-and-provenance).

## Critique

**What is strong.**

- The design is small: one vector, one forward pass, no weight updates.
- The appendix checks its own weak spots: interpolation at tiny false positive rates, long inputs, and what the vector projects to.
- The observer comparison openly shows failures.

**What is weak.**

- The causal claim that steering drives the gains rests on score histograms and a probe comparison where the gap is small. A direct "S2D without steering" row in Tables 2 and 3 would settle it.
- The vMF theory assumes exact directional Gaussians with a shared concentration, after an intervention designed to move them.
- The theorem about false positives is loose at practical calibration sizes and does not apply to the thresholds behind the main tables.
- Attacks are a fixed standard set. No attacker optimises against the observer and vector. An open-weight observer plus a known method invites adaptive rewriting.
- The source generators in the main benchmark are old. The newer revision benchmark helps, though it uses 302 test documents.
- Human writing by non-native speakers, a known source of false accusations, is not studied.

**What would change my mind.** If, on DetectRL with the same observer, a logistic regression on the unsteered pooled states matched S2D within a point across the off-diagonal cells and attack rows, I would treat steering as a minor refinement. If instead the unsteered probe lagged by ten points on Polish and Back Translation, the representation reshaping story would be well supported.

## What I would build with this

These are my own extensions, not claims from the paper.

- **Observer screening.** Compute the pre-steering overlap on 100 texts per class for a dozen open models and see whether it predicts post-steering AUROC.
- **Segment-level scoring.** Pool over sliding windows instead of the document tail, and calibrate each window, to flag mixed authorship.
- **Calibration by population.** Keep separate human calibration sets for essays, abstracts and non-native writing, and report the threshold for each.
- **Adaptive red team.** Let a paraphraser optimise against the public observer and vector, to see how much of the robustness is obscurity.

## References

- Luxu Liang and Xiang Li. *Steer-to-Detect: Probing Hidden Representations for Detection of LLM-Generated Texts*. NeurIPS 2026. [arXiv:2605.12890](https://arxiv.org/abs/2605.12890)
- Code: [github.com/LuxLiang/steer-to-detect-release](https://github.com/LuxLiang/steer-to-detect-release/tree/main)
- [Kernelized Activation Steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering)
- [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models)
- [The Geometry of Ignorance](/blog/paper-reading/ai-interpretability/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat)
