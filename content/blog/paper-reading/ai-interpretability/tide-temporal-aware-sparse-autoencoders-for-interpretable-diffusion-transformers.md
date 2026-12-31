---
title: "TIDE: sparse autoencoders that know the timestep, inside a diffusion transformer"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How TIDE adds a timestep-dependent rescaling to a TopK sparse autoencoder to read and edit a diffusion transformer, and which of the paper's claims its own tables actually support."
tags: ["paper-reading", "ai-interpretability", "sparse-autoencoders", "diffusion-transformers", "tide", "pixart", "image-generation", "model-editing", "aaai-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "TIDE: Temporal-Aware Sparse Autoencoders for Interpretable Diffusion Transformers in Image Generation"
  authors: "Victor Shea-Jay Huang, Le Zhuo, Yi Xin, Zhaokai Wang, Fu-Yun Wang, Yuchi Wang, Renrui Zhang, Peng Gao, Hongsheng Li"
  venue: "AAAI (arXiv 2503.07050v2)"
  url: "https://arxiv.org/abs/2503.07050"
---

> **TL;DR**
> - A diffusion transformer runs the same layers many times while an image goes from noise to picture, so the statistics of its activations change with the step. A sparse autoencoder (SAE) trained on those activations has to cope with that drift.
> - **TIDE** (Temporal-Aware SAE) rescales and shifts each activation using a small function of the timestep, initialised from the model's own normalisation layers, then applies a standard TopK SAE.
> - With token sampling, validation reconstruction error drops from 1.26e-2 to 1.02e-2 compared with a plain SAE (about 19%, author-computed). Training error is identical.
> - Splicing TIDE back into PixArt raises image-quality distance (FID) by 0.15 in the default setup, against 0.63 for a plain SAE.
> - The interpretability evidence is visual examples only, and several statements in the text disagree with the paper's own tables. Read the tables.

## The question: what is a diffusion transformer thinking at step 30?

Sparse autoencoders have become a standard way to look inside language models. You take the vector of numbers flowing through one layer and rewrite it as a short list of active "features" drawn from a very large dictionary. If training goes well, each feature fires for one recognisable thing.

Image generators built on transformers, called diffusion transformers or DiTs, have had much less of this treatment. A DiT cuts an image (in compressed form) into patches, treats each patch as a token, and repeatedly removes noise. The architecture is covered in [Diffusion Transformers (DiT)](/blog/machine-learning/image-generation/diffusion-transformers-dit) if you want the background.

Three things make the SAE job harder here than in a language model. A high-resolution image means a very long token sequence. The vectors are large. And the same layer is visited once per denoising step, with very different inputs early (mostly noise) and late (mostly picture).

The paper studies **PixArt-XL-2-1024-MS**, a text-to-image DiT with 28 transformer layers. It trains one SAE per layer and argues that the SAE should be told which timestep it is looking at.

![Figure 1 of the paper: two generated images, per-token feature maps grouped into 3D-level and semantic-level latents, and top retrieved images for features such as near, far, shadow, house, door, window, bird, fly and beak](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-fig1.webp)

*Figure 1 from the paper (Huang et al., arXiv 2503.07050). Left: feature maps over two images. Right: top retrieved images from a CC3M subset for nine named latents.*

## Background in three minutes

### Diffusion and the timestep

A latent diffusion model first compresses an image into a small grid of numbers with a variational autoencoder (VAE). Training then adds Gaussian noise to that latent $x_0$:

$$
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, I)
$$

Here $x_0$ is the clean latent, $t$ is the timestep, $\bar\alpha_t$ is a schedule number that falls from near one to near zero as $t$ grows, and $\epsilon_t$ is fresh random noise. The transformer's job is to predict that noise from $x_t$ and the text prompt. Generating an image means starting at pure noise and applying the prediction many times.

So at large $t$ a token carries mostly static. At small $t$ it carries a nearly finished patch. A single layer sees both.

### The TopK sparse autoencoder

The paper uses a k-sparse autoencoder with an activation vector $a$ as input:

$$
l = \mathrm{ReLU}(W_{enc}\, a + b_{enc}), \qquad z = \mathrm{TopK}(l), \qquad \hat a = W_{dec}\, z
$$

$W_{enc}$ and $b_{enc}$ turn the input into a long vector $l$ of latent scores, one per dictionary entry. $\mathrm{TopK}$ keeps the $k$ largest and zeroes the rest. $W_{dec}$ adds up the dictionary directions for the survivors to give the reconstruction $\hat a$.

One small inconsistency: the paper's equation (1) writes $\hat a = W_{dec}\, l$, feeding the decoder the scores before TopK. Equation (2) then defines $z = \mathrm{TopK}(l)$ and says the decoder "remains unchanged". I have written the version that a TopK SAE normally uses, with $z$.

**Worked micro-example.** Take eight latents with scores 0.2, 1.9, 0.0, 0.7, 2.6, 0.1, 1.1, 0.0 and $k = {3}$. TopK keeps 2.6, 1.9 and 1.1 and sets the other five to zero. The reconstruction is three dictionary directions, each scaled by its score. These numbers are illustrative, not from the paper.

![Two bar panels showing eight latent scores before TopK and only the three largest kept after TopK](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-1.webp)

*TopK on a toy dictionary of eight: the sparsity level is set directly by k, not by a penalty weight.*

The reason to prefer TopK over an L1 penalty is practical. You choose the number of active features directly, so two SAEs can be compared at the same sparsity. The trade-offs are discussed in [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).

## Where the activations come from

The extraction recipe is simple. Take a real image and its caption from CC3M, encode the image with the VAE, add noise for a chosen timestep $t$, run one forward pass of the DiT with the text embedding, and record the chosen layer's activations with a hook. No sampling loop is needed, because the forward noising formula jumps straight to any $t$.

The training run uses 80K prompt-image pairs. The paper reports each SAE or TIDE model taking 40 hours on eight A100 80G GPUs, and a validation set of 500 pairs that training never sees.

Three training variants are compared:

| Variant | What changes |
|---|---|
| Direct SAE | All tokens from the 80K pairs |
| SAE with sampling | A random one in sixteen tokens per activation layer, same 80K pairs |
| TIDE | Adds the timestep modulation described next |

Token sampling matters because neighbouring patches of one image look alike. Keeping every token fills the training stream with near-duplicates.

![Figure 2 of the paper: the noising chain on top, and below it a masked activation map passing through a temporal-aware block, encoder, sparse latent vector, decoder and a second temporal-aware block](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-fig2.webp)

*Figure 2 from the paper: activations are taken at different timesteps, optionally token-masked, and passed through the SAE wrapped in temporal-aware (TA) blocks.*

## The one new idea: timestep-dependent modulation

### The problem

A plain SAE has one encoder and one set of thresholds, implicitly, for all timesteps. If activations at high noise are centred somewhere else, or spread more widely, than activations at low noise, the dictionary has to spend capacity describing that shift. Features meant for content get mixed with features meant for "how noisy is this".

### The analogy

Think of a sound engineer receiving recordings of the same instruments made at very different volumes. Before trying to identify instruments, the engineer normalises each recording using a note of which session it came from. The identification skill does not change. Only the input is brought into a common range.

### The mechanism and the math

TIDE applies an affine change to each activation before the SAE:

$$
x_{mod} = x \cdot \big(1 + \mathrm{scale}(t)\big) + \mathrm{shift}(t)
$$

$x$ is the raw activation vector at one token. $\mathrm{scale}(t)$ and $\mathrm{shift}(t)$ are vectors produced by a lightweight multilayer perceptron from the timestep $t$, and the product is taken element by element. The MLP is **initialised from the DiT's adaptive layer normalisation** (adaLN), the block the model already uses to inject the timestep into its own computation.

That initialisation is the neat part. The SAE does not have to learn from nothing how the model's statistics move with $t$. It starts with the model's own answer and fine-tunes it.

**Worked micro-example.** Let $x = (2, -1)$, and suppose for this timestep the MLP outputs a scale of 0.5 for both entries and a shift of $(-1, 1)$. Then $x_{mod} = (2 \times 1.5 - 1,\; -1 \times 1.5 + 1) = (2, -0.5)$. A different $t$ would give different numbers for the same $x$. Again, illustrative values.

![Schematic scatter plots: three separated clouds of token activations for high, middle and low noise timesteps, then the same clouds overlapping after a timestep-specific scale and shift](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-2.webp)

*The intent of the modulation, drawn schematically. The paper does not publish a measurement of activation clouds like this.*

### What the paper leaves open

The arXiv version does not say whether the modulation is undone after decoding. Figure 2 draws a TA block on both sides, which suggests that it is, but equation (5) only gives the forward direction. The full loss, including the sparsity term, is deferred to supplementary material that the nine-page arXiv file does not include.

What it does say about dead latents (dictionary entries that stop firing): the encoder starts as the transpose of the decoder, and inactive latents are periodically revived. It also mentions a progressive sparsity schedule without giving one.

### When it fails

This is conditioning, not disentanglement. A per-timestep affine map can move and stretch a cloud of activations. It cannot help if the *meaning* of a direction changes across timesteps, say a direction that encodes layout early and texture late. For a different approach to that issue, grouping SAE features by how they behave over denoising time, see [diffusion-time concept manifolds](/blog/paper-reading/ai-interpretability/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno).

## Reconstruction: what Table 1 shows

The headline table averages over all 28 layers, with a dictionary of 16d latents at 5% sparsity.

| Train | MSE | Cosine similarity | Validation MSE | Validation cosine |
|---|---|---|---|---|
| SAE | 3.3e-3 | 0.968 | 1.23e-2 | 0.935 |
| SAE (sample) | 2.5e-3 | 0.970 | 1.26e-2 | 0.962 |
| TIDE | 3.1e-3 | 0.970 | 1.02e-2 | 0.944 |
| TIDE (sample) | 2.5e-3 | 0.972 | 1.02e-2 | 0.964 |

MSE is mean squared reconstruction error (lower is better). Cosine similarity measures whether the reconstruction points the same way as the original (higher is better).

Three readings follow from these four rows, and the arithmetic in them is mine.

1. **Sampling drives validation cosine.** It moves the plain SAE from 0.935 to 0.962, a far bigger step than anything modulation does.
2. **Modulation drives validation MSE.** With sampling in both, TIDE cuts it from 1.26e-2 to 1.02e-2, about 19% lower.
3. **On training data the two tie.** Both sampled variants sit at 2.5e-3, and cosine differs by 0.002.

So the honest summary is "modulation helps held-out error by about a fifth and leaves direction about the same". The paper calls the improvement slight, which fits. No seeds or error bars are given.

The gap between training MSE (about 3e-3) and validation MSE (about 1e-2) is also worth noticing. Validation error is three to five times the training error in every variant, so none of them closes it.

![Figure 3 of the paper: training loss curves for SAE and TIDE over 5000 steps, with per-timestep loss on a secondary axis](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-fig3.webp)

*Figure 3 from the paper: over 5,000 training steps the TIDE curve (legend minimum 0.0299) sits below the SAE curve (0.0796), and its per-timestep loss is lower across timesteps.*

Figure 3 is the best evidence for the "faster convergence" claim. TIDE's loss drops sooner and ends lower. The per-timestep curves also show the two methods separated across the whole range shown, not only at one end. The paper does not say which layer or configuration this run used, and its loss scale is not the MSE of Table 1.

## Scaling the dictionary

The paper sweeps dictionary size from d = 4608 to 16d = 73,728 and TopK from 128 to 4096. Reconstruction improves smoothly in both directions, which is what SAE scaling work on language models also finds. The authors settle on k between 1024 and 4096 with 73,728 latents.

For scale, author-computed: k = {1024} is about 1.4% of 73,728 latents, and k = {4096} is about 5.6%. The "5% sparsity" default would be roughly 3,700 active latents per token. That is far denser than the few dozen to few hundred common in language-model SAEs, and it matters when you ask how readable any single token's code is.

One naming wrinkle. The text calls 4608 "d", so "16d" is 73,728. PixArt-XL's hidden width, as I know it from the DiT-XL design and not from this paper, is 1152, which would make "d" four times the model width. If so, the default is a 64-fold expansion.

![Figure 4 of the paper: log-log plots of MSE and cosine loss against number of latents for six TopK values, and diffusion loss against cosine loss and MSE for several SAE activation functions](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-fig4.webp)

*Figure 4 from the paper: (a, b) scaling with dictionary size for k from 128 to 4096; (c, d) diffusion loss trade-off for TIDE against ReLU, TopK, ProLU, ProLU STE and Gated SAEs.*

Panels (c) and (d) use **downstream diffusion loss**: replace a layer's activations with the SAE reconstruction, then measure how much worse the model predicts noise. This is a better test than raw MSE, since it asks whether the lost part mattered.

The curves show TIDE at or near the bottom over most of the range. The margin over plain TopK is small on a log axis. The text says TIDE's diffusion loss is "comparable to that of the original model", but neither panel draws an original-model reference line, so that comparison cannot be checked from the figure.

Two axis details also puzzle me. Panel (a) bottoms out around 1e-2 MSE, while Table 1 reports 2.5e-3 to 3.3e-3 and the text speaks of MSE "reaching the order of" 1e-3. They may use different averaging or data, but the paper does not say. Panel (c) labels its x axis as cosine loss, defined as one minus cosine similarity, yet the values run from about 0.7 to above 0.9, which does not fit a cosine loss near 0.03.

## Putting TIDE back into the model

A dictionary that reconstructs well can still damage generation. Table 2 splices the SAE into the DiT and measures images on MS-COCO using **FID** (distance between generated and real image statistics, lower is better) and **AlignScore** from T2I-CompBench (how well images follow compositional prompts, higher is better).

| Configuration (PixArt) | FID | Change in FID | Color | Texture | Complex |
|---|---|---|---|---|---|
| No SAE | 7.30 | 0 | 0.688 | 0.708 | 0.412 |
| Plain SAE, 5% | 7.93 | +0.63 | 0.602 | 0.652 | 0.352 |
| TIDE, 5%, 16d (default) | 7.45 | +0.15 | 0.647 | 0.679 | 0.392 |
| TIDE, 3% | 7.60 | +0.30 | 0.589 | 0.636 | 0.348 |
| TIDE, 4d | 7.97 | +0.67 | 0.562 | 0.621 | 0.335 |
| TIDE, 8d | 7.88 | +0.58 | 0.585 | 0.649 | 0.342 |
| TIDE, 32d | 7.41 | +0.11 | 0.672 | 0.696 | 0.407 |

The default TIDE does far better than the plain SAE: about a quarter of the FID damage, and higher alignment on every column shown. That is the paper's strongest practical result.

It still costs something. Every alignment score in the default row is below the no-SAE baseline, by 0.02 to 0.05 across the six T2I-CompBench columns (author-computed). Splicing in an interpretability tool makes the generator follow prompts a little worse.

The text says the default has the smallest FID increase. The 32d row in the same table is smaller (+0.11 against +0.15) and beats the default on Color, Texture and Complex.

### Which layer

| Spliced at | FID | Change in FID |
|---|---|---|
| Plain SAE, block 27 | 7.34 | +0.04 |
| TIDE, block 4 | 10.49 | +3.19 |
| TIDE, block 10 | 8.92 | +1.62 |
| TIDE, block 27 | 7.64 | +0.34 |
| TIDE, block 28 | 7.34 | +0.04 |

![Bar chart of FID increase when splicing at blocks 4, 10, 27 and 28, plus a plain SAE at block 27](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-3.webp)

*Errors injected early have many layers to grow; errors injected near the output barely matter. Data from the paper's Table 2.*

The trend is clear and unsurprising: an error introduced at block 4 passes through 24 more blocks. Two details cut against the paper's wording, though.

First, the text says block 27 gives "the lowest FID increase (+0.34)". Block 28 has +0.04. Second, the plain SAE at block 27 also has +0.04, well below TIDE's +0.34 at the same block. On this row, the temporal-aware version is *worse* for FID.

TIDE is slightly ahead on five alignment columns there and behind on Complex (0.352 against 0.382). The paper does not discuss this, and it is hard to square with the default row, which reports +0.15.

The same paragraph cites 0.537 as block 27's Texture score. In the table 0.537 is the Shape column, and Texture is 0.667.

### Other backbones

The authors repeat the splice on SDXL (a U-Net, not a transformer) and FLUX-dev. FID moves from 8.24 to 8.38 with TIDE (8.44 with a plain SAE) on SDXL, and from 10.09 to 10.13 (10.18 with a plain SAE) on FLUX-dev. TIDE beats the plain SAE on every alignment column in both.

The text adds that alignment "remains close to the baseline or shows modest improvement". The table shows drops in every column. FLUX-dev's Color score goes from 0.612 to 0.549.

## Do the features mean anything?

This is the question an interpretability paper has to answer, and the evidence here is the thinnest.

The procedure: for each target concept, pick 1,000 images containing it, take activations from the penultimate layer, average-pool the latent features, and then highlight the image tokens most similar to that pooled vector. Features are grouped into three levels:

- **3D level:** "near", "far", "shadow".
- **Class level:** "Rococo" activating "house", "window" and "door"; "eagle" activating "bird", "fly" and "beak".
- **Semantic level:** localised parts, such as the beak of an eagle.

The maps in Figure 1 look sensible. The authors read this as showing that large-scale generative pretraining already teaches a DiT depth, classes and parts, which would explain why diffusion features transfer to depth estimation and segmentation.

That may well be true, but this experiment cannot establish it. There is no quantitative interpretability score, no human or automated rating, no count of how many of 73,728 latents are interpretable, and no control. A comparison with raw activations or with the plain SAE on the same images would tell us whether TIDE's features are what make the maps readable.

Concepts are also chosen first and then searched for, which makes finding something very likely. [One-Step is Enough](/blog/paper-reading/ai-interpretability/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models) is a useful comparison for how SAEs on text-to-image models can be tested by intervention.

The introduction also promises a temporal analysis isolating the role of individual timesteps and extending the coarse-to-fine account of generation. I could not find that analysis in the nine pages of arXiv v2.

## Editing: turning features into knobs

Editing works by changing latents at the penultimate block at each timestep: erase the top features, scale chosen indices, or swap in a target's latents. The authors add classifier-free guidance renormalisation to keep vector norms stable. Editing in latent space, they argue, avoids pushing activations somewhere the model has never been, which editing raw activations can do.

![Figure 5 of the paper: rows of images showing removal of a Rococo style, ageing of a portrait and a change of building orientation and shape, with 0.1 to 100 percent of tokens altered](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-fig5.webp)

*Figure 5 from the paper: erasing a Rococo style, adding age, and changing a building toward a target, as the share of altered tokens grows from 0.1% to 100%.*

The progression is gradual for moderate shares of tokens. At the extreme it breaks: the Rococo row ends as a plain grey solid. That is a fair picture of what a knob looks like when turned all the way.

### The safety test

The paper also evaluates unsafe-content removal on the I2P prompt set, reporting **attack success rate** (ASR), the share of unsafe prompts that still get through. Lower is better, although the table header marks it with an upward arrow.

| Method | ASR (%) | FID |
|---|---|---|
| SD v1.4, no defence | 17.80 | 16.40 |
| ESD | 2.84 | 18.08 |
| SA | 2.78 | 24.96 |
| SAFREE | 1.48 | 19.88 |
| RECE | 0.80 | 17.02 |
| TIDE | 0.64 | 19.72 |
| CS | 0.42 | 18.59 |

![Scatter plot of attack success rate against FID for the undefended model and six safety methods, with TIDE highlighted](/imgs/blogs/tide-temporal-aware-sparse-autoencoders-for-interpretable-diffusion-transformers-4.webp)

*Both axes are lower-is-better. CS is below and to the left of TIDE; RECE gives up a little safety for much better image quality.*

TIDE has the second-lowest ASR. It also has the third-worst FID of the six defences, better only than SAFREE and SA. CS beats it on both axes, so TIDE is not on the best trade-off frontier here. The text's "outperforming many baselines in safety-quality trade-offs" is generous.

Note also that the baseline in this block is Stable Diffusion v1.4, a U-Net model. The paper does not explain how the DiT-oriented method was set up on it.

## Critique

**What holds up.** Conditioning an SAE on the timestep by reusing the model's own adaLN weights is cheap, sensible and easy to copy. Figure 3 and the validation MSE column show a real gain. The splice-in tests are the right kind of test, and the layer sweep gives practical guidance: deep layers tolerate reconstruction error far better than early ones.

**What does not.**

- The ablation that matters most is incomplete. Plain TopK against TIDE, at matched sparsity and dictionary size, with seeds, on validation data and downstream FID, at the same layer, is only partly there, and the block 27 rows point the opposite way from the default rows.
- Interpretability, the reason for the method, is shown only by hand-picked examples.
- Several sentences contradict Table 2: the best layer, the best configuration, "modest improvement" in alignment, and a mislabelled Texture score.
- The Table 2 caption says the gains come from a "noticeable increase in AlignScore", while SAE and TIDE rows generally sit below their no-SAE baselines.
- The text says turning off token sampling hurts FID and alignment, but Table 2 has no row labelled that way.
- Loss details, the sparsity schedule and the supplement's metrics are not in the file I read.

**What would change my mind.** I would accept the stronger claim, that temporal awareness gives better features and not only better reconstruction, if a blinded or automated interpretability score on a random sample of latents favoured TIDE over a plain TopK SAE at the same k and size, with the comparison repeated across several seeds. I would also want per-timestep validation error for both, to see where the 19% comes from.

**What I would borrow today.** If you train SAEs on any model that is conditioned on a scalar (a diffusion timestep, a noise level, a guidance weight), give the SAE that scalar, and initialise from whatever the model uses to consume it. Then check held-out error per value of the scalar. And keep the plain SAE as a control, at the same layer, all the way to the final metric.

## References

- Huang, V. S., Zhuo, L., Xin, Y., Wang, Z., Wang, F., Wang, Y., Zhang, R., Gao, P., Li, H. *TIDE: Temporal-Aware Sparse Autoencoders for Interpretable Diffusion Transformers in Image Generation.* [arXiv:2503.07050](https://arxiv.org/abs/2503.07050). This analysis uses arXiv version 2 (12 August 2025), not an AAAI proceedings file, and the supplementary material was not part of it.
- Gao, L. et al. *Scaling and evaluating sparse autoencoders.* [arXiv:2406.04093](https://arxiv.org/abs/2406.04093).
- Chen, J. et al. *PixArt-α: Fast Training of Diffusion Transformer for Photorealistic Text-to-Image Synthesis.* [arXiv:2310.00426](https://arxiv.org/abs/2310.00426).
