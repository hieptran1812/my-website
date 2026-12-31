---
title: "Multilingual Steering by Design: Where to Push a Model into Another Language"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How multilingual sparse autoencoders and a one-number layer rule are used to steer a model's output language, and what the paper's own raw tables do and do not support."
tags: ["paper-reading", "interpretability", "sparse-autoencoders", "activation-steering", "multilingual", "difference-in-means", "layer-selection", "acl-2026", "trustnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Multilingual Steering by Design: Multilingual Sparse Autoencoders and Principled Layer Selection"
  authors: "Yusser Al Ghussin, Daniil Gurgurov, Tanja Bäumel, Josef van Genabith, Patrick Schramowski, Simon Ostermann"
  venue: "TrustNLP 2026 (6th Workshop on Trustworthy NLP, at ACL 2026)"
  url: "https://aclanthology.org/2026.trustnlp-main.24/"
---

> [!tldr]
> - **Problem.** Steering a model into a target language with sparse autoencoder (SAE) vectors is fragile, because most SAEs are trained on English and the steering layer is picked by trial and error.
> - **Method.** Train JumpReLU SAEs on 21 languages, and pick the layer where the top principal component of the language-vector correlation matrix explains half the variance.
> - **What holds.** At the predicted layers of Gemma-2-9B, the multilingual SAE beats its English-only twin in 11 of 12 cells (my count from the raw tables).
> - **What is weaker.** On LLaMA-3.1-8B it wins only 7 of 12, and averaged over layers the released Gemma Scope SAEs beat both of the paper's suites on most metrics.
>
> This post uses the ACL Anthology version (pages 364 to 401), including the appendices.

Ask a multilingual model in German to translate a sentence, then try to make it answer in Russian without saying so in the prompt. One way is to reach inside the network and add a direction to its hidden state that means "Russian". This is called activation steering.

The difficulty is that a transformer has dozens of places where you can add that direction. Push too early and the output turns to noise. Push too late and the model has no room to recover a fluent sentence. Practitioners usually sweep every layer or guess "somewhere in the middle".

Al Ghussin and co-authors ask two questions. Does it help to train the SAE on many languages rather than on English alone? And can the right layer be predicted before running a single steering experiment?

## The pipeline in one picture

![Overview of the pipeline: per-language mean representations are subtracted to form a language vector, a correlation matrix of those vectors gives a multilinguality curve and a separability curve across layers, and the chosen layer receives the sparse vector during generation](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-fig1.webp)

*Figure 1 of the paper (Al Ghussin et al., TrustNLP 2026). Top: build a language vector. Middle: find the depth where the two curves cross. Bottom: add the vector at that layer while generating.*

Three pieces do the work. The first builds a vector per language. The second turns the whole set of vectors at one layer into a single score. The third adds the vector to the model while it writes.

The models are LLaMA-3.1-8B and Gemma-2-9B. The languages are 21 entries from FLORES-200, including English, Tibetan, Maltese, Arabic, Hindi, Korean and Turkish. The SAEs are [JumpReLU SAEs](https://arxiv.org/abs/2407.14435) trained on the residual stream, the running vector that each transformer layer reads from and writes to.

### A short primer on SAEs

An SAE takes a hidden vector $h$ of width $D$ and encodes it into a much wider vector $z$ with $K$ entries, of which only a few are non-zero. A decoder then rebuilds $h$ from $z$. The hope is that each of the $K$ entries tracks one readable thing, such as "this token is German".

"JumpReLU" means each entry stays at exactly zero until its input clears a learned threshold, then passes the value through. That gives sparse codes without shrinking the large values.

The paper trains two suites per model, with identical settings. One sees only English Wikipedia. The other, called MULTI21, sees a balanced mix of the 21 languages.

The appendix says each corpus holds 2.1 billion tokens. It also says each SAE is trained for 30,000 steps of 4,096 tokens, which is about 123 million tokens (author-computed). So each SAE saw a small slice of its corpus, roughly 6 million tokens per language in the multilingual case.

## Technique 1: a language vector by difference of means

**Problem.** You want one direction that points toward a language and not toward whatever the sentences happen to be about.

**Analogy.** To describe what makes one city's weather special, you do not list its temperatures. You subtract the national average and keep what is left.

**Mechanism.** Run text in all languages through the model. At layer $\ell$, average the codes of every non-special token in the target language. Average the codes of every token in all other languages. Subtract.

$$
w_{\text{DiffMean}}(\ell) = \bar z^{+}_{\ell} - \bar z^{-}_{\ell}, \qquad \bar z^{\pm}_{\ell} = \frac{1}{|Z^{\pm}|}\sum_{z \in Z^{\pm}} z
$$

Here $Z^{+}$ is the set of sparse codes from the target language, $Z^{-}$ is the set from all the other languages, and $w$ is the steering vector of width $K$. The method is usually called DiffMean. It involves no gradient and no optimisation.

**Worked example.** Take three languages in two dimensions, with equal token counts. Their means are A at (4, 1), B at (1, 4) and C at (1, 1). Language A against the other two gives (4, 1) minus (1, 2.5), which is (3, -1.5). B gives (-1.5, 3) and C gives (-1.5, -1.5).

![Toy geometry showing three language means as points with their overall average, and the three one-versus-rest language vectors drawn from the origin that sum to zero](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-1.webp)

*My toy example, not data from the paper. Each one-versus-rest vector points from the overall average toward its language, and the three cancel.*

Notice that the three vectors add to zero. That is not a coincidence of the numbers, and it matters later.

**When it fails.** DiffMean keeps everything that differs between the two groups. If the target-language sentences differ in topic or in script punctuation, that rides along too. The paper uses FLORES, where the sentences are translations of each other, which limits the topic problem.

### What the vectors look like

To compare languages, the authors correlate every pair of language vectors at a layer. The result for Gemma-2-9B at layer 23 is below.

![Heatmap of pairwise Pearson correlations between 21 per-language vectors, showing a red block of Romance and Germanic languages, a tight Scandinavian block, and strong blue cells between European languages and Tibetan or Maltese](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-fig2.webp)

*Figure 2 of the paper: correlations of dense DiffMean vectors, Gemma-2-9B, layer 23.*

The families are easy to see. Italian, Spanish, French and Portuguese correlate at about 0.75 to 0.88. Swedish, Danish and Norwegian reach about 0.9. Many other cells are strongly negative, for example English against Tibetan at about -0.9.

## Technique 2: choosing the layer from one number

**Problem.** A steering sweep costs generation runs at every layer, for every language pair, and needs an SAE per layer.

**Analogy.** Think of mixing paint. Early on the colours are still streaks tied to each tube (surface features of each language). Later they are fully separated into final shades. You want the moment when they share a base but can still be told apart.

**Mechanism.** At each layer, build the matrix $C_\ell$ with $C_{ij} = \text{corr}(v_i, v_j)$, where $v_i$ is the dense DiffMean vector of language $i$. Take its eigenvalues $\lambda_j$. The share held by the largest one is what the authors call multilinguality, and one minus it is separability.

$$
f_\ell = \frac{\max_j \lambda_j}{\sum_{k=1}^{N} \lambda_k}, \qquad s_\ell = 1 - f_\ell
$$

$N$ is the number of languages, 21 here. A correlation matrix has ones on its diagonal, so its eigenvalues sum to $N$, and $f_\ell$ lies between $1/N$ and 1.

The rule is to pick layers where the two curves cross. Since $s_\ell = 1 - f_\ell$, a crossing is simply $f_\ell = 0.5$. In words, one axis explains exactly half the variance, which for 21 languages means a top eigenvalue of 10.5.

**Worked example.** Take four languages in two groups, {A, B} and {C, D}. Let correlation be $r$ within a group and $-r$ across groups. The top eigenvalue of that matrix is $1 + 3r$. With $r = 0.6$ it is 2.8, so $f = 0.70$. With $r = 0.2$ it is 1.6, so $f = 0.40$. The crossing sits at $r = 1/3$.

![Two toy four-by-four correlation matrices with strong and weak two-group structure, each with a bar showing the variance share of the top principal component against a dashed line at one half](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-2.webp)

*My toy example. Stronger group structure pushes more variance into one axis, whatever the sign pattern.*

### What "shared" really measures here

The paper describes $f_\ell$ as the degree to which language vectors share a dominant common direction. I would read it more narrowly, and the toy above hints why.

The appendix defines each $v_i$ as language $i$ minus the pool of all others. With $n_i$ tokens in language $i$ out of $n$ total, and $m$ the overall mean, this gives the identity below (my derivation).

$$
\sum_{i=1}^{N} n_i \left(1 - \frac{n_i}{n}\right) v_i = \sum_{i=1}^{N} n_i \left(m_i - m\right) = 0
$$

Here $m_i$ is the mean representation of language $i$. A positive-weighted sum of the vectors is zero, so they cannot all point the same way. Whatever the languages have in common has been subtracted out before the correlation is taken.

So a high $f_\ell$ does not mean "all languages share a direction". It means one contrast axis dominates, with some languages on the positive side and others on the negative side. Figure 2 shows that pattern, with European languages against Tibetan, Maltese, Hindi and Korean. The curve may still be a useful depth marker, but the label "shared cross-lingual structure" is an interpretation, not something the statistic guarantees.

### The curves

![Four line plots of multilinguality in blue and separability in orange across layers, for LLaMA-3.1-8B on top and Gemma-2-9B below, open-source SAE space on the left and dense residual stream on the right](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-fig3.webp)

*Figure 4 of the paper. Top row is LLaMA, bottom row is Gemma. Left is computed in the open-source SAE space, right in the dense residual stream.*

For Gemma the two curves cross twice, giving layers 14 and 23. For LLaMA the dense curves cross once, and the paper names a region from layer 13 to 15. In LLaMA Scope space, the curves never meet.

The rule needs only forward passes over parallel text, which is cheap. That is its real appeal. The open question is whether the layers it names are the best ones, and by how much.

## Technique 3: steering through the SAE

**Problem.** You want to edit the sparse code without also damaging everything the SAE fails to reconstruct.

**Mechanism.** At the chosen layer, encode $h$ into $z$, add $\alpha w$, decode, and then add back the reconstruction error of the original state.

$$
\tilde h = \text{Dec}\big(z + \alpha w\big) + \big(h - \text{Dec}(z)\big)
$$

The strength $\alpha$ is fixed per model at 5.0 for LLaMA and 100.0 for Gemma. It was chosen in preliminary experiments and not tuned per layer or language.

**A simplification the paper does not mention.** A standard SAE decoder is affine, $\text{Dec}(z) = Wz + b$. Substituting it in makes the $z$ terms cancel.

$$
\tilde h = h + \alpha\, W w
$$

This is my derivation, and it assumes nothing clips $z + \alpha w$, since the appendix describes no such step. The encoder then plays no role at generation time. The SAE intervention is just a fixed vector added to the residual stream.

Because $W$ is linear, $Ww$ is also the difference between the mean reconstruction of the target language and that of the others. So SAE steering here is DiffMean computed on reconstructed activations. A better SAE matters only so far as it changes that one direction.

This makes an obvious baseline: plain DiffMean on the raw residual stream. The result tables do not include it. Without it, we cannot tell whether going through any SAE helps at all, a question [a study of SAE probes](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) has raised in a neighbouring setting.

## How the evaluation is set up

The translation task uses FLORES-200. The prompt is written in a non-English language $i$ and asks for a translation of an English sentence. The steering vector then pushes toward a different language $j$. Decoding is greedy.

Cross-lingual summarisation uses 108 English documents from CrossSum, with reference summaries in Spanish, Russian, Arabic, Hindi or Turkish. The same steering vectors are reused.

| Metric | Task | What it asks |
| --- | --- | --- |
| LangID | both | Is the output in the steered language (fastText classifier) |
| SpBLEU | translation | Surface overlap with the reference in that language |
| COMET | translation | Neural estimate of meaning quality |
| ROUGE-L | summarisation | Content overlap with the reference summary |
| LaSE | summarisation | Cross-lingual semantic similarity |

All numbers below are for the cross-lingual case, scored against the steered language and averaged over mismatched pairs. LLaMA was swept at layers 6, 13, 15, 19 and 25. Gemma was swept at layers 6, 14, 23, 32 and 40.

## Results: does the rule find the best layer?

### Gemma-2-9B

| Translation, layer | 6 | 14 | 23 | 32 | 40 |
| --- | --- | --- | --- | --- | --- |
| COMET, multilingual SAE | 4.07 | **73.55** | 58.23 | 47.36 | 9.28 |
| COMET, English-only SAE | 4.07 | 73.17 | 55.26 | 46.67 | 8.25 |
| COMET, Gemma Scope | 49.61 | 61.79 | 44.24 | 52.00 | 13.34 |

![Line chart of translation COMET by layer for Gemma-2-9B comparing the multilingual SAE, the English-only SAE and Gemma Scope, with predicted layers 14 and 23 marked](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-3.webp)

*Redrawn from Table 3 of the paper. Layer 14, one of the two predicted layers, gives the best COMET of any configuration. In the legend, "ours" means the paper's authors.*

Layer 14 is a real success. The multilingual SAE reaches COMET 73.55 and LangID 54.38 there, far above its other layers. For scale, the unsteered model scores 85.12 COMET against the prompt language. That is a different target, so the two are not directly comparable.

Layer 23 is less impressive. It loses to layer 14 on everything, and Gemma Scope at layer 32 beats it on translation LangID (30.43 against 24.33). The rule names two layers but only one of them is clearly good.

The margin over the English-only twin is also thin at layer 14: 54.38 against 52.19 LangID, 73.55 against 73.17 COMET, and SpBLEU slightly lower. The layer matters far more than the training data.

### Averaged over layers, the released SAEs win

![Six panels of mean delta against Gemma Scope averaged over layers, where the Gemma Scope point sits above both of the paper's SAE suites on every metric except SpBLEU](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-fig4.webp)

*Figure 13 of the paper (appendix): deltas against Gemma Scope, averaged across layers. The reference sits at zero on the right of each panel.*

The paper's headline plots show the best layer per method. Its appendix also shows the average, and the picture flips. I averaged the translation table myself to check.

| Gemma translation, mean of 5 layers (author-computed) | LangID | SpBLEU | COMET |
| --- | --- | --- | --- |
| Multilingual SAE | 19.18 | 12.85 | 38.50 |
| English-only SAE | 17.43 | 12.65 | 37.48 |
| Gemma Scope | 35.03 | 11.41 | 44.20 |

Most of this comes from layer 6, where Gemma Scope still produces usable output and both new suites collapse. There its LangID is 74.39 on translation and 98.94 on summarisation. Those are the highest LangID values in either Gemma table, at a layer the rule does not select.

The two new suites also report identical numbers at layer 6 (0.02, 1.13, 4.07). My guess is that both produce the same kind of degenerate text there, possibly because a fixed $\alpha = 100$ is too strong early on. The paper does not show samples to confirm it.

### LLaMA-3.1-8B

![Grouped bar chart of translation LangID by layer for LLaMA-3.1-8B, multilingual against English-only SAE, with the predicted layers 13 and 15 marked](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-4.webp)

*Redrawn from Table 5 of the paper. On language identification the English-only SAE is ahead at layers 6, 13 and 15.*

On LLaMA the multilingual advantage depends on which metric you read. At layers 13 and 15 it wins translation COMET (66.27 against 60.44, and 73.25 against 71.57) and SpBLEU. It loses LangID at both (58.24 against 62.14, and 56.97 against 60.92).

| Best value anywhere in the sweep | Which SAE and layer | In a predicted layer |
| --- | --- | --- |
| LLaMA translation COMET 73.25 | multilingual, 15 | yes |
| LLaMA translation SpBLEU 23.35 | multilingual, 19 | no |
| LLaMA translation LangID 68.77 | English-only, 6 | no |
| Gemma translation COMET 73.55 | multilingual, 14 | yes |
| Gemma translation LangID 74.39 | Gemma Scope, 6 | no |

The rule is good at finding **quality**. It is not a reliable way to find the most accurate **language switch**, which tends to peak earlier. A fair reading is that it picks a good trade-off point, since layer 6 buys its LangID with poor COMET (36.55 for that LLaMA cell).

Averaged over the five layers, the English-only suite is slightly ahead on LLaMA translation: LangID 42.76 against 38.73, and COMET 52.64 against 51.84 (author-computed). Layer 25, where the English-only SAE degrades less, drives much of the COMET gap.

### Summarisation

At the predicted layers the pattern repeats. On Gemma, the multilingual SAE beats the English-only one on all three metrics at both layers 14 and 23. On LLaMA it is mixed: at layer 15 the English-only SAE has higher LangID (44.49 against 30.46) and higher ROUGE-L (4.64 against 2.12), while the multilingual one has higher LaSE.

Absolute ROUGE-L values are all below 5. The differences between suites are small in that range, and the paper reports no confidence intervals in the raw tables.

## The LLaMA Scope result

The open-source LLaMA Scope SAEs barely steer at all. Translation LangID stays at or below 2.36 at every layer, and summarisation LangID and LaSE are zero everywhere.

![Grid of small correlation heatmaps at layers 1, 11 and 23 for the residual stream, LLaMA Scope, the English-only SAEs and the multilingual SAEs, each with its separability score](/imgs/blogs/multilingual-steering-by-design-multilingual-sparse-autoencoders-and-principled-fig5.webp)

*Figure 20 of the paper: separability in LLaMA-3.1-8B under four representations.*

The authors point to separability. LLaMA Scope scores 0.00, 0.01 and 0.13 at layers 1, 11 and 23, against 0.01, 0.16 and 0.67 for the raw residual stream. Language differences appear to be compressed away in that code space, and they suggest English-skewed training data and architecture as causes.

The same grid complicates the multilingual story. At layer 11 the English-only SAE is more separable than the multilingual one (0.50 against 0.37). At layer 23 the order reverses (0.28 against 0.62).

I would hold one other explanation open. Outputs with SpBLEU near zero look like broken generation, not merely wrong-language generation. A fixed $\alpha$ applied to SAEs with different code scales or activation normalisation could cause that. The derivation above shows the push is $\alpha W w$, whose length depends directly on those scales.

## How this compares with other routes

A different approach to the same problem is to drop the SAE and steer with a probe. [A study of LiSeCo against difference-in-means](/blog/paper-reading/ai-interpretability/target-language-generation-in-multilingual-models-activation-steering-and-optima) moves each activation only as far as needed to cross a language probability threshold. That avoids a fixed $\alpha$, which looks like a weak point here.

Another route keeps SAEs but chooses individual features by their correlation with good outputs, as in [CorrSteer](/blog/paper-reading/ai-interpretability/corrsteer-generation-time-llm-steering-via-correlated-sparse-autoencoder-feature). For features shared across languages that change register and not language, see [the informal-register study](/blog/paper-reading/ai-interpretability/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit).

## Critique

**What I find solid.**

- The controlled pair of SAE suites, identical except for training data, is the right design for the first question.
- The layer statistic is computed without looking at any steering output, so it is a falsifiable prediction.
- The raw cross-lingual tables are printed in full, which is what made the checks above possible.

**What is weaker.**

- **"Consistently" overstates the multilingual gain.** At predicted layers it is 11 of 12 cells on Gemma and 7 of 12 on LLaMA.
- **Coarse sweep.** Five layers per model cannot show that a predicted layer is a peak. Layers 12, 16 or 18 were never tested.
- **Best-layer plots are selected on test metrics.** Figures 3 and 16 take the maximum over layers for each method and metric, which is not the a priori rule.
- **No dense DiffMean baseline,** despite the SAE edit reducing to a single added vector.
- **One fixed $\alpha$ per model.** Depth and perturbation size are confounded, because residual norms change across layers.
- **No uncertainty estimates** in the raw tables.

**Inconsistencies worth knowing.**

- The main text says the multilingual gains are smaller on LLaMA than on Gemma. The caption of appendix Figure 12 says Gemma's gains are smaller than LLaMA's.
- One panel of Figure 6 in the published PDF is an unrendered file path, so that part of the same-language analysis cannot be checked.
- The data section says 2.1 billion training tokens, while the hyperparameters imply about 123 million.

**What would change my mind.** A sweep over every layer, with $\alpha$ scaled to each layer's residual norm, in which the crossing layer still lands within one or two layers of the best COMET and LangID trade-off. A dense DiffMean baseline that the multilingual SAE clearly beats would also move me on the value of the SAE itself. The result on a third model family would settle whether the 0.5 threshold is a regularity or a fit to these two. The authors themselves describe 0.5 as an operational definition and not a uniquely optimal cutoff.

## When to use this

**Reach for the layer statistic when** you have parallel text in the languages you care about and need a short list of candidate layers before spending compute on a sweep. It costs forward passes and one eigendecomposition per layer. Treat its output as a starting window, then check a few layers on either side.

**Train a multilingual SAE when** you need sparse features for non-English analysis anyway. As a steering upgrade alone, the gain over an English-only SAE is small on these numbers.

**Skip the SAE when** your only goal is to switch the output language. Try dense DiffMean first, because the edit you would apply through the SAE has the same form.

The durable lesson is that depth dominates. On Gemma, moving from layer 6 to layer 14 changes translation COMET from 4 to 74 with the same SAE, while swapping the training data at layer 14 changes it by less than half a point.

## Further reading

- Paper: [Multilingual Steering by Design, ACL Anthology](https://aclanthology.org/2026.trustnlp-main.24/)
- Code released by the authors: [Multilingual-Steering-by-Design on GitHub](https://github.com/Yusser96/Multilingual-Steering-by-Design/)
- [JumpReLU sparse autoencoders](https://arxiv.org/abs/2407.14435), the SAE architecture used here
- [Gemma Scope](https://arxiv.org/abs/2408.05147) and [Llama Scope](https://arxiv.org/abs/2410.20526), the open-source baselines

## References

1. Yusser Al Ghussin, Daniil Gurgurov, Tanja Bäumel, Josef van Genabith, Patrick Schramowski, Simon Ostermann. *Multilingual Steering by Design: Multilingual Sparse Autoencoders and Principled Layer Selection.* Proceedings of the 6th Workshop on Trustworthy NLP (TrustNLP 2026), pages 364 to 401. https://aclanthology.org/2026.trustnlp-main.24/
