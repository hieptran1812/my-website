---
title: "One-Step is Enough: Sparse Autoencoders for Text-to-Image Diffusion Models"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How sparse autoencoders trained on the one-step updates of SDXL Turbo yield features you can paint onto an image, how they transfer to multi-step models, and what the editing benchmark does and does not show."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - sparse-autoencoders
  - diffusion-models
  - mechanistic-interpretability
  - sdxl-turbo
  - image-editing
  - activation-steering
  - topk-sae
  - neurips-2025
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-fig1.webp"
excerpt: "Train a sparse autoencoder on what four transformer blocks of SDXL Turbo add to the image in a single denoising step, then paint those features back in. The same features keep working in the four-step and the multi-step base model."
paper:
  title: "One-Step is Enough: Sparse Autoencoders for Text-to-Image Diffusion Models"
  authors: "Viacheslav Surkov, Chris Wendler, Antonio Mari, Mikhail Terekhov, Justin Deschenaux, Robert West, Caglar Gulcehre, David Bau"
  venue: "NeurIPS 2025; arXiv 2410.22366"
  url: "https://arxiv.org/abs/2410.22366"
---

> [!tldr]
> **Claim.** A sparse autoencoder (SAE) trained on the changes that individual transformer blocks of SDXL Turbo make during a single denoising step finds features that are interpretable and causal. You can switch one on over a painted region and the image changes accordingly.
>
> **Why it matters.** The training happens on the cheap one-step distilled model, yet the features keep reconstructing and steering in the four-step setting and in the multi-step SDXL base model, with no retraining.
>
> **Most surprising result.** To get comparable edits, the benchmark moves a few hundred SAE features where it moves tens of thousands of neurons.
>
> **Where it fails.** Pose edits do not work for any method. A plain activation-difference baseline is about as strong as the SAE, and several of the paper's own tables and figures disagree with its prose.

This analysis uses arXiv version 5 (27 October 2025), which carries the NeurIPS 2025 footer.

![Figure 1 of Surkov et al.: enabling single SAE features changes generated cats in interpretable ways across SDXL Turbo, SDXL base and Flux-schnell](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-fig1.webp)

The figure is the whole pitch. Each column adds one feature to a generated cat, and the first three rows (Turbo at one and four steps, SDXL base at 25) share feature indices. The Flux-schnell row uses its own SAE.

## The problem: text-to-image models had no dictionary

Sparse autoencoders (SAEs) rewrite a dense activation vector, which mixes many concepts, as a short list of active features drawn from a large learned dictionary. They are standard on language models and had barely been tried on diffusion image models.

One obstacle is structural. A diffusion model builds an image by repeated denoising, so a dictionary trained at one point of that trajectory might be useless at another.

The authors pick SDXL Turbo, a distilled Stable Diffusion XL that generates in one to four steps. With one step there is one set of activations per prompt, and the bet is that a dictionary learned there carries over to longer runs.

## Where the SAE sits: the update, not the state

SDXL Turbo denoises with a U-net that has a downsampling path, a bottleneck and an upsampling path. Eleven of its blocks are cross-attention transformer blocks, the places where the text prompt enters the image. Each block takes a spatial grid of vectors and adds something to it.

The paper writes the block as a residual update:

$$D[\ell]^{out}_{ij} = D[\ell]^{in}_{ij} + T[\ell](D[\ell]^{in}, c)_{ij}$$

Here $D[\ell]^{in}$ and $D[\ell]^{out}$ are feature maps of shape $h \times w \times d$ before and after block $\ell$, the indices $i, j$ pick a spatial location, $c$ is the text embedding, and $T[\ell]$ is the transformer block itself. The SAE is trained on the difference:

$$\Delta D[\ell]_{ij} = D[\ell]^{out}_{ij} - D[\ell]^{in}_{ij}$$

Think of the incoming map as a draft and the update as the block's margin notes. Decomposing the notes tells you what this block contributes.

Not all eleven blocks get an SAE. The authors ablate blocks one at a time, compare the image with the unperturbed one using LPIPS (a learned perceptual distance, where higher means more different), and keep the four attention blocks with the largest effect.

| Block (paper's short name) | LPIPS when ablated | SAE trained |
| --- | --- | --- |
| up.0.1 | 0.521 | yes |
| down.2.1 | 0.512 | yes |
| up.0.0 | 0.395 | yes |
| mid.0 | 0.345 | yes |
| next best attention block (up.0.2) | 0.281 | no |

These numbers come from Table 1 in the appendix, averaged over only 20 random prompts. The same table shows that several ResNet blocks, which get no SAE at all, have larger effects than any of the chosen four. One reaches 0.851 and another 0.733.

The authors added this experiment during the NeurIPS rebuttal and leave ResNet blocks to future work. So the dictionaries cover the most influential places where text enters, not the most influential computations in the U-net.

## The dictionary: TopK sparse autoencoders

### The problem it solves

A single coordinate of $\Delta D_{ij}$ rarely means one thing. The network packs more concepts than it has dimensions, so individual neurons respond to unrelated inputs, a property called polysemanticity. We want a different basis in which each axis means one thing and only a few axes are on at any location.

### Intuition

Think of a paint shop: any wall colour is a few scoops from a few of thousands of tins. The dictionary is the shelf, and the code is the recipe.

![A 16 by 16 grid with one location highlighted, and that location's block update drawn as three coloured feature arrows placed tip to tail with a small reconstruction gap](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-1.webp)

### Mechanism and math

An encoder turns the update vector into a long, mostly zero code, and a decoder rebuilds the vector from that code:

$$s = \sigma\big(W^{ENC}(h - b_{pre}) + b_{act}\big), \qquad h' = W^{DEC}s + b_{pre}$$

Here $h \in \mathbb{R}^d$ is one update vector, $W^{ENC} \in \mathbb{R}^{n_f \times d}$ is the encoder matrix, $b_{pre}$ and $b_{act}$ are learned biases, $\sigma$ is the activation function, $s \in \mathbb{R}^{n_f}$ is the code, and $W^{DEC} \in \mathbb{R}^{d \times n_f}$ holds one feature vector $f_\rho$ per column. The dictionary size is $n_f = 5120$, four times the input width, which implies $d = 1280$.

For $\sigma$ the paper uses a TopK: keep the $k$ largest pre-activations, zero the rest, then apply a ReLU. Sparsity is therefore fixed by construction instead of being tuned through an L1 penalty. This is the recipe from [Gao and colleagues' scaling work](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).

The loss is reconstruction error plus an auxiliary term that gives dead features something to do:

$$\mathcal{L}(h, h') = \lVert h - h' \rVert_2^2 + \alpha \lVert h - h'_{aux} \rVert_2^2$$

The vector $h'_{aux}$ is a reconstruction built from the top $k_{aux}$ features that have not fired recently, with $\alpha = 1/32$ and $k_{aux} = 256$. A feature counts as dead if it stayed zero over the last ten million training examples. The authors report observing no dead features after training.

### Training data and a worked size check

The inputs come from one-step generations of 1.5 million LAION-COCO prompts. Each block produces a $16 \times 16$ grid, so each prompt yields 256 vectors and each block gets about 384 million training vectors. One encoder and decoder pair is shared across all spatial locations of a block.

The paper's per-location approximation is then:

$$\Delta D_{ij} \approx \sum_{\rho=1}^{n_f} S^{\rho}_{ij} f_\rho$$

where $S^{\rho}_{ij}$ is the coefficient of feature $\rho$ at location $(i,j)$ and is zero for almost every $\rho$. One feature's coefficients over all locations form a heatmap $S^\rho$.

As a tiny example with made-up numbers, three active features with coefficients 2.0, 1.2 and 0.7 rebuild the update as $2.0 f_a + 1.2 f_b + 0.7 f_c$, and the remainder is reconstruction error.

### When it breaks

Reconstruction is far from exact. Table 5 in the appendix reports explained variance ratios for one-step generations when a block's update is replaced by its reconstruction.

| Dictionary, k = 10 and 5120 features | down.2.1 | mid.0 | up.0.0 | up.0.1 |
| --- | --- | --- | --- | --- |
| Explained variance (%) | 73.7 | 58.8 | 64.2 | 67.1 |
| LPIPS to original image | 0.258 | 0.163 | 0.162 | 0.145 |

Raising $k$ to 20 lifts explained variance to between 66.5 and 78.8, and the paper's Figure 2 shows it rising with both $k$ and expansion factor. mid.0 is the hardest block to reconstruct, which matches it being the hardest to interpret.

The paper is also not consistent about which dictionary is used. The main text calls $k = 160$ with 5120 features the best and uses it for transfer and editing, while the appendix says $k = 10$ was chosen, takes its case studies from $k = 10$ models, and tabulates only $k$ of 5, 10 and 20.

## One step is enough: transfer to longer trajectories

### The question

The dictionaries never saw a second denoising step. Does a feature learned from a single jump from noise to image still describe what the block does halfway through a 25-step run?

### The test

The authors generate 100 images with four-step SDXL Turbo and with SDXL base, compute explained variance of the one-step SAEs at every step, and compare sparse codes of adjacent steps by cosine similarity.

![Figure 3 of Surkov et al.: explained variance over denoising progress on the left and adjacent-step cosine similarity of SAE codes on the right, for SDXL Turbo and SDXL base](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-fig3.webp)

On the left, explained variance stays high across the whole process for both models, with the base model a little lower and a late sag. SDXL base has different weights from the model that produced the training data, so this is a strong result.

On the right, adjacent-step similarity is very high for the base model, while the four-step Turbo lines sit visibly lower, roughly 0.5 to 0.8 by eye. "Remarkably high" fits the base model better, since each Turbo step covers a much larger change.

### Why it might work

My guess is that a distilled model, trained to imitate its teacher in fewer jumps, keeps much the same internal directions. The paper only observes that reconstruction and qualitative steering carry over.

The practical consequence is to train on the cheap model and deploy on the expensive one. The authors also suggest the dictionaries should carry to SDXL fine-tunes, which they argue from the model-merging literature and do not test.

For Flux, a separate SAE on layer 18 of one-step Schnell (12,288 features, $k = 20$) is reused qualitatively in four-step Schnell and in Flux-dev. Grouping SAE features along a trajectory is covered in [diffusion-time concept manifolds](/blog/paper-reading/ai-interpretability/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno).

## Painting with features

### The intervention

Turning a feature on is vector addition, applied only where you want it:

$$\Delta D'_{ij} = \Delta D_{ij} + A_{ij} f_\rho, \qquad A = \alpha M$$

Here $M \in \{0,1\}^{h \times w}$ is a mask you draw, $\alpha$ is a strength, and $f_\rho$ is the feature's decoder column. The authors built an app called SAEPaint around this.

![A binary brush mask on a small grid, multiplied by a strength and a feature direction, adds only to the masked cells of the block update grid](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-2.webp)

The intervention does not encode, edit and decode. It adds the raw direction to the dense update, which avoids pushing the map through an imperfect reconstruction.

### The classifier-free guidance trap

SDXL base normally uses classifier-free guidance, which runs a text-conditioned pass and an unconditional pass and amplifies the difference between them. Adding a feature to both passes does nothing useful, because the common part cancels in that difference. The authors report that the edit works when added to the conditional pass only, and works best when also subtracted from the unconditional one.

In their Figure 7, a tiger-texture feature added to both passes at double strength leaves no visible stripes. Check which pass your intervention lands in before calling a feature inert.

## RIEBench: measuring causality by editing

### The problem it solves

Showing pretty examples proves only that some features do something. The authors want a number for whether features capture visual content specifically enough to move it from one image to another.

### The mechanism

Start with two prompts that differ in one aspect, such as a leopard on a rock and a bird on a rock, and run both from the same noise. Use Grounded SAM2 (a text-prompted segmentation model) to mask the leopard in one image and the bird in the other. Then rerun the bird prompt while adding some features from the leopard's region and subtracting some of the bird's.

![Figure 4 of Surkov et al.: a source image of a leopard, a target image of a bird, and the result after transferring features inside segmentation masks](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-fig4.webp)

The prompts come from PIEBench, a prompt-based editing benchmark. The authors drop its random category, keep nine, take the first 50 examples of each, and manually keep only the pairs where the segmentation masks select the right content. The footnoted counts add up to 296 examples (my sum).

### Choosing which features to move

Every feature gets a score that compares how large its share of activation is inside the source mask and inside the target mask:

$$\gamma[\ell]_\rho = \frac{s[\ell]^{src}_\rho}{\sum_{\rho'} s[\ell]^{src}_{\rho'}} - \frac{s[\ell]^{tgt}_\rho}{\sum_{\rho'} s[\ell]^{tgt}_{\rho'}}$$

Here $s[\ell]^{src}_\rho$ is the activation of feature $\rho$, averaged over denoising steps and then over the source mask, and $s[\ell]^{tgt}_\rho$ is the same for the target. The scores of all four blocks are concatenated into one vector of length $4 n_f = 20{,}480$. The top-scoring features are added and the bottom-scoring ones subtracted.

In a made-up four-feature case, source shares of 0.50, 0.30, 0.15, 0.05 against target shares of 0.05, 0.30, 0.20, 0.45 give scores +0.45, 0.00, -0.05, -0.40. The first feature is added, the fourth removed, and the shared second one is left alone.

No spatial layout is preserved: coefficients are aggregated over the mask and the same update is applied at every masked location.

### Metrics and competitors

Two numbers are plotted against each other. LPIPS to the original image says how much the picture changed, and the increase in CLIP similarity with the edit prompt says how much it moved toward the goal. Up and to the left is better.

The competitors are the raw MLP neurons of the same blocks, ranked with the same score, and a steering baseline that adds the source region's mean $\Delta D$ and subtracts the target's.

## Results

![Figure 5 of Surkov et al.: CLIP similarity gain versus LPIPS change for SAE features, neurons and activation steering across nine edit categories](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-fig5.webp)

SAE curves are blue, neurons red, steering green. The paper's summary is that most categories show no significant difference between intervention types at a given LPIPS budget. The exceptions are:

| Edit category | Who does better, per the paper |
| --- | --- |
| Change object | neurons, at higher LPIPS values |
| Change content, color, material, style | SAE features and steering over neurons |
| Change pose | nobody succeeds |
| Add, delete, background | no significant difference reported |

The word "significant" is used without a stated test, and the plot has no error bars. The benchmark also shows only one seed per example.

The more interesting comparison is budget. SAE runs move 40 to 640 features, and neuron runs move 12,800 to 204,800 neurons.

![Two rows on a logarithmic axis comparing the number of SAE features moved per edit with the number of neurons moved, against the size of each pool](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-3.webp)

The paper says SAEs need "several orders of magnitude" fewer units. The raw ratio at matched positions is 320 times, about two and a half orders of magnitude (my arithmetic). Pool sizes differ too, so as fractions the gap is smaller.

| Units moved | Share of the SAE pool (20,480) | Share of the neuron pool (204,800) |
| --- | --- | --- |
| smallest run | 0.2% | 6.25% |
| largest run | 3.1% | 100% |

These shares are author-computed. The largest neuron run moves every neuron in the four blocks, so it is not a sparse edit at all. It is closer to swapping the whole MLP state, filtered by a mask.

A feature and a neuron are also not equal units: each feature is a data-built dense direction in a 1,280-dimensional space. The fair statement is that the SAE gives a much more compact handle.

The steering baseline should temper enthusiasm. It needs no dictionary and no training, and the SAE approaches it only as more features are moved, up to reconstruction error. As in [sparse probing on language models](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), the SAE's advantage is that you can name what you move, not that it edits better.

On Flux, the appendix reports that neuron interventions failed to raise CLIP similarity and were dropped from the plots. Flux edits also work better when the same update is applied across 39 layers, from layer 18 to 56.

## Which block does what

The benchmark gives a second reading: for each edit category, what share of the selected features came from each of the four blocks?

![Figure 6 of Surkov et al.: share of selected features contributed by down.2.1, mid.0, up.0.0 and up.0.1 for each edit category](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-fig6.webp)

The clearest pattern is up.0.1. It supplies the largest share for color, material, background and style, peaking above 0.6 for style changes. mid.0 is consistently low, around 0.1, and down.2.1 stays near 0.2 in almost every category.

The paper then says that up.0.0 is the most impactful block for the other categories. Reading the bars, that is only partly so. up.0.0 leads for pose and, on the edit-prompt side, for adding objects. Object changes are a near tie with up.0.1, and for content changes up.0.1 is clearly ahead at about 0.42 against 0.32 (values read off the plot).

The robust finding is that up.0.1 dominates appearance edits, while object-level edits are shared between the two up blocks. The low selection rate of down.2.1 also sits oddly with its strong qualitative effects, as the authors note.

The case studies suggest a division of labour: down.2.1 sets composition, mid.0 holds something abstract and hard to steer, up.0.0 adds local detail, and up.0.1 paints colour, texture and style. The authors rightly call this preliminary.

## Is a feature interpretable? The appendix numbers

The quantitative support for interpretability sits in Appendix I. Specificity is the average pairwise CLIP similarity among top-activating images for a feature: if they look alike, the feature is picking up something coherent.

| Block | SAE specificity | Neuron specificity |
| --- | --- | --- |
| down.2.1 | 0.76 | 0.65 |
| mid.0 | 0.70 | 0.67 |
| up.0.0 | 0.74 | 0.67 |
| up.0.1 | 0.73 | 0.66 |

Random images score 0.57 and images from the same prompt score 0.89. PCA directions on down.2.1 land between 0.58 and 0.66, below the SAE. The value in brackets in the paper's table is the spread across features, not an error bar, and the sampled means are precise enough for the SAE-over-neuron gap to be real.

For down.2.1 only, GPT-4o writes a caption for each feature. The caption's CLIP similarity with the top images is 0.21, against 0.12 for random images and 0.25 for an image generated from the caption itself. Turning the feature on over an empty prompt gives images that score 0.19 against the caption.

By my calculation, the annotation closes about 69% of the gap between random and the ceiling, and the intervention closes about 54%. The captions are decent, not perfect, and they exist for one block.

Sensitivity asks whether a feature fires on prompts that match its caption. It is active somewhere in 60% of matched generations and on more than 30% of the area in 27%, against 6% and 0.1% for random prompts. That is far above chance and far from reliable.

Two crude proxies probe up.0.1. Its empty-prompt images score highest on CLIP similarity with the word "texture" (0.20, above 0.18 for a real texture dataset), and its active regions are the most uniform in colour (distance 73.8 against about 85 elsewhere, with a random baseline spread of 54.9).

## Locality, and a table that contradicts itself

Table 3 measures how far pixels move inside and outside a feature's active area when the feature is amplified or suppressed. The text says up.0.0 and up.0.1 act more strongly inside than outside, and that down.2.1 shows a smaller difference.

The table's caption says the cells are "outside / inside". In every row the first number is the larger one, so the caption's order would mean the edits spill more outside the active area than inside, the opposite of the text. I read the columns as inside first, because that is the only reading consistent with the claim, but the paper should settle it.

![Grouped bars of mean pixel change inside and outside the active area for four blocks at intervention strength ten, using the column order the body text implies](/imgs/blogs/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models-4.webp)

Under that reading, at strength 10 the inside to outside ratio is about 1.22 for down.2.1, 2.01 for mid.0, 2.39 for up.0.0 and 2.85 for up.0.1 (my ratios). That ordering fits the composition-versus-detail story: down.2.1 edits spill across the image, up.0.1 edits stay put. Note that even the "outside" values are large, so "local" is relative.

## Critique

### What is strong

The transfer result is the real contribution: a one-step dictionary reconstructs a multi-step model without retraining, which lowers the cost of studying diffusion internals.

Testing by intervention is the right design. The authors compare against neurons, PCA and a steering baseline, report the steering result although it cuts against the SAE, and release code.

### What is weak or unsettled

- **Which SAE is it?** $k = 160$ in the main experiments and $k = 10$ in the appendix narrative. It is not stated which the Table 2 interpretability numbers use.
- **Internal disagreements.** The Table 3 column order, the Figure 6 summary versus its bars, and the annotation prompt, described as 14 images in one appendix section (five, four, five) and as five, nine and five in the next.
- **Coverage.** Four of eleven attention blocks and no ResNet blocks, although some ResNet ablations are larger.
- **Benchmark selection.** Examples are filtered by hand for mask quality, masks come from an external segmenter, and only 20 to 47 examples per category remain.
- **Credit assignment.** A high CLIP gain can come from the mask and the raw direction as much as from feature meaning. The steering baseline shows how far the mask alone gets you.

The paper's own limitations add that single-block dictionaries may miss features spread across blocks, and that global or compositional edits remain hard.

### The missing ablation

I would want random-feature transfer: same mask, same number of features, matched coefficient magnitude, chosen at random. Without it, it is hard to say how much of the CLIP gain comes from picking the right features as opposed to disturbing the right region. A second useful control is a dictionary with the same size and sparsity but random decoder directions.

### What would change my mind

If random or shuffled features under the same masks reached similar CLIP gain per unit of LPIPS, I would stop reading RIEBench as evidence that these features carry specific visual concepts. If SAE transfer to a genuinely different model, such as a heavily fine-tuned SDXL checkpoint, collapsed in explained variance or edit quality, the "one step is enough" claim would shrink from a property of the architecture to a property of two closely related checkpoints.

## How to use this work

To edit a diffusion model today, start with the steering baseline: two forward passes and a mask. Reach for the SAE when you need to name what is being moved, reuse a direction, or find the responsible block.

To train your own, use one-step update vectors, TopK and expansion factor four, verify on held-out multi-step runs, and report one $k$.

SAE features are also not a unique decomposition, as argued in [sparse autoencoders do not find canonical units of analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis), so treat a feature as a handle and not a discovered atom. For another route to locating concepts, see [unveiling concept attribution in diffusion models](/blog/paper-reading/ai-interpretability/unveiling-concept-attribution-in-diffusion-models).

## References

- Surkov, Wendler, Mari, Terekhov, Deschenaux, West, Gulcehre, Bau. "One-Step is Enough: Sparse Autoencoders for Text-to-Image Diffusion Models." NeurIPS 2025. [arXiv:2410.22366](https://arxiv.org/abs/2410.22366)
- Venue page: [NeurIPS 2025 poster 118488](https://neurips.cc/virtual/2025/poster/118488)
- Code: [github.com/surkovv/sdxl-unbox](https://github.com/surkovv/sdxl-unbox)
- [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders)
- [Are sparse autoencoders useful? A case study in sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing)
- [Diffusion-time concept manifolds](/blog/paper-reading/ai-interpretability/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno)
