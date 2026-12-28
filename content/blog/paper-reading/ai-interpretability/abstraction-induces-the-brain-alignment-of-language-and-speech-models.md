---
title: "Abstraction Induces the Brain Alignment of Language and Speech Models: Why the Middle Layer Reads Your Mind Best"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Why the intermediate layers of LLMs and speech models, not their output layers, best predict fMRI and ECoG responses to language: the layers with the highest intrinsic dimension are where meaning gets built, and next-token prediction has little to do with it."
tags: ["paper-reading", "intrinsic-dimension", "brain-alignment", "encoding-models", "neuroai", "representation-geometry", "gride", "fmri", "ecog", "interpretability", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Abstraction Induces the Brain Alignment of Language and Speech Models"
  authors: "Emily Cheng, Aditya R. Vaidya, Richard J. Antonello"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/cheng26l.html"
---

> [!tldr]
> - **Claim.** When you fit a linear map from a language or speech model's hidden states to human brain recordings, the best layer is the one where the model's representations have the highest **intrinsic dimension** ($I_d$), not the layer that best predicts the next word.
> - **Mechanism in one line.** $I_d$ peaks in the middle of the network, where models build abstract, semantic features of the input; the later layers compress those features toward a next-token guess, and that compression costs brain predictivity.
> - **Why it matters.** It moves the "why do LLMs look like brains" debate away from "both are prediction machines" and toward "both are abstraction machines." It also gives practitioners a label-free way to pick the encoding layer: measure $I_d$ on generic text.
> - **The surprise.** Random Fourier features with $I_d$ above 300 predict the brain worse than an LLM layer with a fraction of that dimension. High $I_d$ is a symptom of learned abstraction, not a cause of brain alignment.
> - **Where it is thin.** The causal experiment fine-tunes one small speech model on one layer, several numbers disagree between the main text and the appendix, and $I_d$ tells you how many degrees of freedom exist but not what they are.

I read the ICML 2026 camera-ready from PMLR (the arXiv version is 2602.04081). Every number below comes from that PDF unless I label it author-computed.

## The puzzle nobody explained

Encoding models are the workhorse of language neuroscience. You play a person a podcast, record their brain, feed the same audio or transcript into a model, and fit a linear regression from the model's hidden state to each voxel or electrode. Since around 2018 this has worked startlingly well, and it works better with bigger, better language models.

One regularity kept showing up and nobody explained it. **The best layer is almost never the last layer.** It sits somewhere between 40% and 70% of the way through the network. If language models resemble brains because both learn by predicting the next word, the layer that predicts the next word best (the last one) should also look most brain-like. It does not.

The paper names two candidate stories. The **predictive-coding** story says models and brains align because they share an objective: both update predictions from error signals. The **shared-abstraction** story says alignment is a side effect of any capable system learning rich structure from the same naturalistic input. The authors test which one explains the layerwise profile, using a geometric lens.

That lens comes from earlier work by the first author. In [Emergence of a High-Dimensional Abstraction Phase in Language Transformers](/blog/paper-reading/ai-interpretability/emergence-of-a-high-dimensional-abstraction-phase-in-language-transformers), Cheng et al. (2025) showed that the intrinsic dimension of an LLM's representations rises to a peak mid-network and that this peak marks where abstract linguistic features are assembled. This paper asks whether that same peak is where the brain alignment lives.

![Figure 1 from Cheng, Vaidya and Antonello (2026): (A) next-token surprisal decoded from each layer falls monotonically, while the most brain-predictive layer (open circle) sits mid-network; (B) layerwise encoding performance plotted against surprisal for each LLM](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-fig1.webp)

## What the paper contributes

1. **Surprisal does not explain the layer profile.** The layer with the lowest next-token surprisal is always the last one, but the best brain layer is in the middle. Its correlation with encoding performance is inconsistent, sometimes even the wrong sign.
2. **Intrinsic dimension does.** Layerwise $I_d$, measured on generic text or audio, tracks encoding performance for six LLMs and three speech models, on fMRI and ECoG. The $I_d$ peak and the best encoding layer are usually 0 to 2 layers apart.
3. **The relationship is learned.** Over Pythia-6.9b's pre-training, the $I_d$ peak and the encoding peak emerge together and settle on the same layers.
4. **Brain fine-tuning raises $I_d$.** Fine-tuning a speech model to predict fMRI increases its semantic content and its $I_d$.
5. **$I_d$ alone is not enough.** Random features with high $I_d$ predict the brain poorly, so $I_d$ is a marker of abstraction rather than a cause of alignment.

## Method

The setup has four measured quantities, all computed per layer: encoding performance, intrinsic dimension, probing accuracy, and surprisal. The argument is a horse race between surprisal and $I_d$ as explanations of encoding performance, with probing as the bridge that tells us what high $I_d$ means.

![The shape of the argument: intrinsic dimension and brain encoding rise and fall together across depth, while next-token surprisal keeps falling to the last layer](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-1.webp)

The rest of this section climbs each quantity from intuition to math.

### Technique 1: the encoding model, a linear bridge from layer to voxel

**The problem.** We want a number that says "layer $\ell$ looks like the brain." Representations live in a model's hidden space and brain data live in voxel space, so we need a mapping between them that is weak enough that a good score reflects the representation, not the mapping.

**The analogy.** Think of it as a translator who may only reweight words, never rephrase. If a linear reweighting of layer 12 reproduces a voxel's time course, layer 12 already "speaks" that voxel's language.

**The mechanism.** For fMRI, each word of the story is fed into the LLM with at least 256 tokens of preceding context, and the last-token hidden state is taken. Those per-word features are resampled to the scanner's clock with a Lanczos filter and stacked with copies delayed by 1, 2, 3 and 4 TRs (repetition times), because blood-oxygen signals lag neural activity by several seconds. A ridge regression then maps the delayed features to each voxel. Speech models get 16-second audio chunks with a 100 ms stride and the same treatment.

**The math.** Let $X_\ell \in \mathbb{R}^{T \times 4D}$ be layer $\ell$'s features over $T$ time points, with $D$ the hidden size and four delayed copies concatenated. Let $y_v \in \mathbb{R}^{T}$ be voxel $v$'s response. Ridge regression solves

$$
\hat{w}_v = \arg\min_{w} \; \lVert y_v - X_\ell w \rVert_2^2 + \lambda \lVert w \rVert_2^2 ,
$$

where $\lambda > 0$ is the regularization strength. Encoding performance is the Pearson correlation on held-out stories,

$$
\mathrm{EP}_\ell = \frac{1}{V} \sum_{v=1}^{V} \operatorname{corr}\!\left(y_v^{\text{test}},\, X_\ell^{\text{test}} \hat{w}_v\right),
$$

averaged over the $V$ voxels. For ECoG, a separate linear model is fit at each of 128 lags from $-2$ to $+2$ seconds around word onset, and the best lag is reported.

**Worked micro-example.** Suppose voxel $v$ fires whenever the story mentions a place. A layer that only encodes the current word can light up on "Paris" but not on "the town where she grew up." A layer that maps both phrasings onto one "location" direction gets the same weight for both, and its correlation climbs.

**When it fails.** A linear map rewards whatever is linearly decodable, including low-level acoustics. The authors found one model, WavLM-base-plus, whose encoding performance was driven by similarity to auditory cortex rather than by abstraction. Any linear-readout score inherits this ambiguity.

The data are two public datasets. The fMRI comes from three subjects (UTS01 to UTS03) in LeBel et al. (2023), with about 20 hours of podcast stories each and roughly 90,000 cortical voxels. The ECoG comes from the "Podcast" dataset of Zada et al. (2025): nine subjects listening to one 30-minute podcast, with the high-gamma band (70 to 200 Hz) extracted.

### Technique 2: intrinsic dimension with GRIDE

**The problem.** We want a measure of how rich a layer's feature space is. Every layer has the same width, so hidden size is useless. What differs is how many directions the data actually spread along on the curved, low-dimensional manifolds LLM representations occupy.

**The analogy.** A garden hose coiled in a room occupies three-dimensional space, but an ant on the hose has one degree of freedom. Intrinsic dimension is the ant's count, not the room's.

**The mechanism.** Manifolds look flat if you zoom in far enough. On a flat $d$-dimensional patch with roughly uniform density, the number of points inside a ball grows like radius to the power $d$. So if you double the number of neighbors you want to enclose, the radius has to grow by a factor of ${2}^{1/d}$. Measure that growth factor at every point and you can read off $d$.

![Neighbor-distance ratios read dimension: on a curve, enclosing twice as many neighbors doubles the radius; on a sheet, the radius grows only by about 1.41](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-2.webp)

**The math.** For point $i$, let $r_{i,j}$ be its Euclidean distance to its $j$-th nearest neighbor, and define the ratio $\mu_{i,2k,k} = r_{i,2k} / r_{i,k}$, where $k$ is the scale (how many neighbors count as "local"). GRIDE (Denti et al., 2022) assumes uniform density up to the ${2k}$-th neighbor. Under that assumption the ratios follow a generalized Pareto distribution:

$$
f(\mu) = \frac{I_d \,\left(\mu^{I_d} - 1\right)^{k-1}}{B(k,k)\; \mu^{I_d(2k-1)+1}} , \qquad \mu > 1 ,
$$

where $B(\cdot,\cdot)$ is the beta function and $I_d$ is the unknown dimension. The estimate is the maximum-likelihood $I_d$ over all $N$ points:

$$
\hat{I}_d = \arg\max_{I_d} \sum_{i=1}^{N} \log f\!\left(\mu_{i,2k,k}\right).
$$

With $k = 1$ this reduces to the older TwoNN estimator, which only looks at the first and second neighbors.

**Worked micro-example (author-computed).** With ideal uniform data, the typical ratio is ${2}^{1/d}$. For $d = 1$ it is 2.00; for $d = 2$ it is 1.41; for $d = 5$ it is 1.15; for $d = 20$ it is 1.035. The ratio flattens fast as $d$ grows, which is why the estimator needs many points (here $N = 10{,}000$).

**The scale knob.** If $k$ is too small, the estimate describes local noise. If $k$ is too large, the manifold's curvature inflates it. The authors sweep $k$ from ${2}^{0}$ to ${2}^{12}$ and pick a plateau by eye, one $k$ per model. Halving or doubling $k$ moves the peak by at most 4 layers.

**Which data.** $I_d$ is computed on 10,000 random 20-word Pile contexts for LLMs and 10,000 LibriSpeech chunks for speech models, averaged over 5 bootstraps, and never on the brain stimuli. So it describes the layer's general role, not its response to these podcasts.

**When it fails.** $I_d$ is a dataset-level count of degrees of freedom. It says nothing about what those degrees of freedom are. A layer full of uninformative noise directions could in principle have high $I_d$, which is exactly what the random-feature control tests later.

### Technique 3: probing, so we know what high $I_d$ means

High $I_d$ only supports an "abstraction" story if the high-$I_d$ layers really carry abstract features. The authors check this with linear probes. For LLMs they use SentEval tasks split into surface tasks (for example, does a given word appear in the sentence) and higher-order tasks they label semantic (for example, were two coordinate clauses swapped). Each probe trains on 100k examples.

For speech models they probe acoustic features and semantic features from Vattikonda et al. (2025). The prediction is that semantic decodability should peak near the $I_d$ peak while surface decodability should not care about it.

![Figure 3 from Cheng, Vaidya and Antonello (2026): semantic decodability (purple) peaks near the intrinsic-dimension peak (dashed line), while surface or acoustic decodability (pink) falls across layers](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-fig3.webp)

That is what Figure 3 shows. In LLMs, surface features are easy to decode early and fade; semantic features rise to a maximum around the dashed $I_d$-peak line. In speech models, acoustics are most linearly available in early layers, and semantics are most decodable in late layers that coincide with high $I_d$.

### Technique 4: surprisal from intermediate layers, the rival hypothesis

**The problem.** To give predictive coding a fair hearing, we need to know how well each intermediate layer predicts the next token, not just the final one.

**The mechanism.** The authors use a tuned lens (Belrose et al., 2023): for each layer, learn an affine map from that layer's last-token state to the final layer's state, then read the next-token distribution through the model's own unembedding. The maps are fit by least squares on 8,000 Pile sequences and evaluated on 2,000. For speech models they train affine maps from LibriSpeech audio to the next word's first Whisper token.

**The math.** Surprisal at layer $\ell$ is the average negative log-probability of the true next token $x_{t+1}$ under that layer's lens:

$$
S_\ell = -\frac{1}{T}\sum_{t=1}^{T} \log p_\ell\!\left(x_{t+1} \mid h_{\ell,t}\right), \qquad p_\ell = \operatorname{softmax}\!\left(W_U (A_\ell h_{\ell,t} + b_\ell)\right),
$$

where $h_{\ell,t}$ is the hidden state, $A_\ell, b_\ell$ are the learned affine map, and $W_U$ is the unembedding. For cross-model plots, surprisal is divided by the log of the vocabulary size.

**The test.** If predictive coding drives alignment, the Spearman correlation between $S_\ell$ and $\mathrm{EP}_\ell$ across layers should be close to $-1$: lower surprisal, better brain prediction. If abstraction drives it, the correlation between $I_d$ and $\mathrm{EP}_\ell$ should be close to $+1$.

## Results

### Surprisal loses the horse race

Figure 1A already shows the core problem: surprisal is lowest at the last layer in every model, and the brain-best layer is mid-network. Table 1 makes it quantitative. On fMRI, the per-model correlation between surprisal and encoding performance ranges from $-0.98$ (Whisper) to $+0.85$ (WavLM-base-plus, wrong sign). The $I_d$ correlation is strongly positive almost everywhere.

![Spearman correlation of layerwise encoding performance with surprisal versus intrinsic dimension for each of the nine models, fMRI averaged over three subjects (values from Table 1)](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-3.webp)

| fMRI, Spearman $\rho$ with EP | OPT-125m | OPT-1.3b | OPT-13b | Pythia-160m | Pythia-410m | Pythia-6.9b | WavLM-base+ | WavLM-large | Whisper-large |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Surprisal (want $-1$) | -0.62* | -0.82* | -0.83* | 0.33 | -0.39 | -0.27 | 0.85* | 0.83* | -0.98* |
| $I_d$ (want $+1$) | 0.90* | 0.82* | 0.85* | 0.33 | 0.91* | 0.94* | -0.14 | 0.90* | 0.97* |

Starred values are significant at 0.05 under a permutation test. Counting from the table (author-computed), $I_d$ reaches at least 0.8 in 7 of 9 models, while surprisal gets to $-0.8$ or below in only 3 of 9. Pooled across all models, surprisal gets $\rho = -0.53$ on fMRI and $+0.21$ on ECoG, while $I_d$ (normalized by log hidden size) gets $\rho = 0.72$ and 0.43.

The cleaner test is a mixed-effects regression on z-scored layer quantities, with the model as a group effect:

$$
\mathrm{EP}_{\ell} \sim \beta_{I_d}\, I_{d,\ell} + \beta_{S}\, S_{\ell} + (1 \mid \text{model}).
$$

On fMRI, $I_d$ explains away surprisal completely: $\beta_{I_d} = 0.63$ with $p \approx 0$, and $\beta_S \approx 0$ with $p = 0.99$. On ECoG both are significant, but $\beta_{I_d} = 0.97$ is about four times $\beta_S = 0.26$.

### The $I_d$ peak and the brain peak line up

![Figure 2 from Cheng, Vaidya and Antonello (2026): (A) layerwise intrinsic dimension and fMRI/ECoG encoding performance for LLMs and speech models; (B) the global relationship across all layers; (C to E) Pythia-6.9b over training checkpoints, where the Id peak and the encoding peak emerge together](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-fig2.webp)

In Figure 2A the $I_d$ curve and the encoding curve share the same hump for every model and modality. Table G.1 gives the peak layers.

| Model | $I_d$ peak | fMRI best | ECoG best | Layers |
| --- | --- | --- | --- | --- |
| OPT-125m | 9 | 8 | 9 | 12 |
| OPT-1.3b | 15 | 17 | 15 | 24 |
| OPT-13b | 25 | 29 | 24 | 40 |
| Pythia-160m | 4 | 4 | 6 | 12 |
| Pythia-410m | 12 | 12 | 11 | 24 |
| Pythia-6.9b | 13 | 14 | 11 | 32 |
| WavLM-base-plus | 9 | 10 | 7 | 12 |
| WavLM-large | 20 | 19 | 22 | 24 |
| Whisper-large (encoder) | 30 | 32 | 31 | 32 |

By my count from this table (author-computed), the mean absolute gap between the $I_d$ peak and the best encoding layer is 1.3 layers for fMRI and 1.2 for ECoG, and the worst case is 4 layers out of 40 in OPT-13b. That is tight for a quantity computed with no brain data.

### It is learned, not architectural

A skeptic could say the hump is just the Transformer's shape: maybe middle layers are always special. Figures 2C to 2E answer this with eight Pythia-6.9b checkpoints from 1K to 143K steps. As training proceeds, $I_d$ grows at every layer, a peak forms and settles at layer 13, and the fMRI and ECoG encoding curves rise in step and peak at layers 13 and 12. Across checkpoints and layers, $I_d$ correlates with fMRI encoding at $\rho = 0.96$ and with ECoG at $\rho = 0.64$.

### Better-predicted brain regions care more about $I_d$

![Figure 4 from Cheng, Vaidya and Antonello (2026): for OPT-1.3b, voxels and electrodes that are better predicted also show a stronger correlation between layerwise Id and encoding performance, concentrated in fronto-temporal language areas](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-fig4.webp)

Zooming into single voxels for OPT-1.3b, the better a voxel is predicted, the more its layer profile follows $I_d$: $\rho = 0.58$ across 95,556 voxels for subject UTS03 and $\rho = 0.56$ across 1,268 electrodes. Among well-predicted voxels ($R \geq 0.2$), the correlation is $\rho = 0.73$; among well-predicted electrodes ($r \geq 0.1$), $\rho = 0.63$. These sit in the fronto-temporal language network. The honest exception is primary auditory cortex: speech-model layers predict it well, but its best layers are early and low-$I_d$, because it processes sound, not meaning.

### Brain fine-tuning raises $I_d$ and semantics

The correlational evidence so far cannot say which way causation runs. Section 4.3 intervenes: following Vattikonda et al. (2025), the authors fine-tune WavLM-base-plus through its 9th layer to predict each subject's fMRI, with 4-second audio windows. This model was deliberately chosen because its alignment was the most driven by low-level acoustics. After brain-tuning, layer 9's encoding performance goes up, its semantic probe $R^2$ goes up, and its $I_d$ goes up. Pushing a representation toward the brain made it more abstract and higher-dimensional.

### High $I_d$ alone does not buy brain alignment

![Figure 6 from Cheng, Vaidya and Antonello (2026): random Fourier features (gray) gain intrinsic dimension as their extrinsic dimension grows but plateau near R = 0.04, while the best LLM and speech layers reach R above 0.1 at lower intrinsic dimension](/imgs/blogs/abstraction-induces-the-brain-alignment-of-language-and-speech-models-fig5.webp)

The last experiment is the one I found most convincing. If $I_d$ itself caused brain predictivity, any representation with high $I_d$ should work. The authors build random Fourier features: each word gets a random vector, which is pushed through a Gaussian random projection and sinusoids at extrinsic widths of 128 to 2,048. Their $I_d$ rises with width, and encoding performance rises perfectly monotonically with it ($\rho = 1$), but it plateaus at $R \approx 0.04$ once $I_d$ passes about 150. Real model layers with lower $I_d$ hit $R > 0.1$.

So the correct reading is: within a trained network, the layer with the most degrees of freedom is the one that has built the most meaning, and that meaning is what the brain shares. $I_d$ is the thermometer, not the fire.

## What is load-bearing and may not transfer

- **Generic-data $I_d$.** The whole method depends on $I_d$ measured on in-distribution text (The Pile) or audio (LibriSpeech). For OPT, whose training data are not public, The Pile is only a proxy.
- **The scale choice.** One GRIDE $k$ per model, picked by visual inspection of a plateau. Table C.3 shows this barely matters for well-behaved models but swings WavLM-base-plus from $-0.38$ to 0.03.
- **Mid-sized models, last token only.** The largest model is OPT-13b, and every measurement uses the last-token residual stream. Larger models and other pooling choices are untested.

## Critique

**What is strong.** The paper turns a folk observation ("middle layers are best") into a falsifiable relationship and tests it on two imaging modalities, two LLM families, two speech architectures, and pre-training checkpoints. The random-feature control cuts against the simplest version of the authors' own hypothesis, and they report it plainly. The mixed-effects analysis lets $I_d$ and surprisal compete for the same variance.

**Weaker spots.**

- **The causal arm is narrow.** One model (WavLM-base-plus), one fine-tuned layer, three subjects. It is also the one model where $I_d$ did not track encoding performance in the first place, so the experiment shows that fixing an outlier moves it toward the pattern, not that the pattern is causal in general.
- **Internal number disagreements.** The global fMRI correlation between $I_d$ and encoding is $\rho = 0.72$ in the text and Table 1 but $\rho = 0.76$ in the Figure 2 caption. The text says the worst peak gap is 5 layers in OPT-13b, but Table G.1 shows 4 (25 versus 29). The Figure 2 caption puts Pythia-6.9b's fMRI and ECoG peaks at layers 13 and 12, while Table G.1 lists 14 and 11. Table C.3's default-$k$ row disagrees with Table 1 for four models (for example Whisper-large fMRI: 0.84 versus 0.97; WavLM-base-plus: 0.02 versus $-0.14$), even though both claim the default scale. Table C.2 labels its first row "k" though it lists peak layers. None of these flips a conclusion, but reproducers will stumble.
- **"Middle" is doing a lot of work for Whisper.** Whisper's encoder peaks at layer 30 of 32, and its best brain layer is the last encoder layer. That fits the $I_d$ story but not the "middle layers" framing; the encoder has no next-token head to compress toward, so its "prediction phase" happens in the decoder the authors discarded.
- **Linear dimension is almost as good.** Table C.4 shows PCA dimension correlates with encoding at 0.86 to 0.96 for the four tested models. The case for nonlinear $I_d$ over linear measures rests on one model (Pythia-6.9b, where the participation ratio fails at $-0.05$) and on weaker links to probing.

**Missing ablation.** A random-feature control fixes $I_d$ and removes learning. The mirror control is missing: hold learning fixed and lower $I_d$, for instance by projecting a peak layer onto a few principal components, and see whether encoding drops. That would separate "rich content" from "many directions" inside one trained representation.

**What would change my mind.** If a large model (say 70B) showed its best brain layer drifting well away from its $I_d$ peak while semantic probes still peaked at the $I_d$ peak, I would stop treating $I_d$ as a reliable layer selector. Equally, if brain-tuning a well-behaved LLM layer raised encoding performance while lowering its $I_d$ and semantic probe scores, the meaning-building account would be in trouble.

## What I would build with this

These are my extrapolations, not the paper's claims.

1. **A label-free encoding-layer picker.** Compute GRIDE on generic samples per layer and fit brain models only on the top three $I_d$ layers. On Table G.1 that lands within about two layers of the optimum.
2. **A meaning meter for interpretability.** If the $I_d$ peak marks where semantic features coalesce, it is the natural layer for sparse autoencoders or steering vectors that target meaning rather than surface form.
3. **The mirror ablation and a scale test.** Truncate the peak layer to its top-$m$ principal components and re-measure everything; then repeat Table G.1 on 30B to 70B open models.

```python
# Sketch of the paper's per-layer pipeline (illustrative, not the authors' code)
for layer in range(n_layers):
    H_generic = hidden_states(model, pile_contexts_10k, layer)   # last token
    Id[layer] = gride(H_generic, k=k_model)                      # 5 bootstraps in the paper
    X = lanczos_downsample(hidden_states(model, story_words, layer))
    X = concat_delays(X, delays=[1, 2, 3, 4])                    # hemodynamic lag
    EP[layer] = ridge_cv(X, bold).score(X_test, bold_test)       # mean Pearson r
    S[layer] = tuned_lens_surprisal(model, layer, pile_heldout)
rho_Id = spearman(Id, EP); rho_S = spearman(S, EP)
```

## References

- Cheng, E., Vaidya, A. R., and Antonello, R. J. "Abstraction Induces the Brain Alignment of Language and Speech Models." ICML 2026, PMLR 306. [proceedings.mlr.press/v306/cheng26l.html](https://proceedings.mlr.press/v306/cheng26l.html); arXiv [2602.04081](https://arxiv.org/abs/2602.04081).
- Code: [github.com/chengemily1/brain-id-abstract](https://github.com/chengemily1/brain-id-abstract).
- Denti, F. et al. (2022). The generalized ratios intrinsic dimension estimator (GRIDE). Scientific Reports.
- Belrose, N. et al. (2023). Eliciting latent predictions from transformers with the tuned lens.
- Sibling posts (the direct precursor, Cheng et al. 2025, is linked in the opening section): [Global Divergence, Local Convergence](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor), [Diagnosing Generalization Failures from Representational Geometry Markers](/blog/paper-reading/ai-interpretability/diagnosing-generalization-failures-from-representational-geometry-markers).
