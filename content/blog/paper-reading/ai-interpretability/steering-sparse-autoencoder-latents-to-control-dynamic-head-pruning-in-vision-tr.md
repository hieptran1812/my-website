---
title: "Steering Sparse Autoencoder Latents to Control Dynamic Head Pruning in Vision Transformers"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How a three-page AAAI student abstract plugs a sparse autoencoder into AdaViT head pruning, amplifies class-frequent latents, and what the plots do and do not show about control."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - sparse-autoencoders
  - vision-transformers
  - head-pruning
  - activation-steering
  - dynamic-inference
  - adavit
  - mechanistic-interpretability
  - aaai-2026
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-fig1.webp"
excerpt: "Amplify the sparse latents a class uses most, and a pruning network switches off more attention heads while accuracy holds. The result is interesting, and narrower than it first looks."
paper:
  title: "Steering Sparse Autoencoder Latents to Control Dynamic Head Pruning in Vision Transformers (Student Abstract)"
  authors: "Yousung Lee, Dongsoo Har"
  venue: "AAAI 2026 (Student Abstract)"
  url: "https://arxiv.org/abs/2603.26743"
---

A Vision Transformer (ViT) with dynamic head pruning decides, per image, which attention heads to run. That saves compute, but the decision comes from a small network reading a dense vector, so nobody can say why head 2 stayed on and head 4 was switched off. You also cannot ask the model to behave differently without retraining it.

This paper tries a simple fix. It puts a sparse autoencoder (SAE) between the dense vector and the pruning network, turns up a chosen set of sparse features, and watches which heads survive. It is a short student abstract (two pages of body plus an appendix), so this write-up spends extra room on background and on analysis. Everything I add beyond the paper is labelled as mine.

> **TL;DR**
> - The setup is AdaViT-style head pruning on ViT-Small, fine-tuned on CIFAR-100: 30% of heads pruned at 89.79% accuracy, down from 91.27% unpruned.
> - A k-sparse autoencoder (3072 latents, 64 active) is trained on the final layer's input CLS token. Swapping in its reconstruction changes accuracy by only 0.12%.
> - Adding a strength $\alpha$ to the latents a class activates most often lowers final-layer head usage while accuracy stays near baseline. Amplifying globally frequent latents costs accuracy.
> - My main reservation: the class-specific set needs a class, and the paper does not say whether it uses the true label.

I read the arXiv version (2603.26743v1), which has the appendix. All numbers below come from that PDF, and values I read off its plots are marked approximate.

## 1. The problem: a pruning policy nobody can read

### What an attention head costs

A transformer layer splits attention into several parallel heads. Each head has its own query, key and value projections, so each can look for a different relation between image patches. ViT-Small, the model used here, has 12 layers with 6 heads each, on 384-dimensional embeddings.

Many of those heads turn out to be redundant for a given image. Skipping a head skips its share of the query-key-value work, which is why head pruning is a popular efficiency lever. For the broader family of techniques, see the post on [structured pruning that actually speeds things up](/blog/machine-learning/edge-ai/structured-pruning-that-actually-speeds-things-up).

### Static versus dynamic pruning

*Static* pruning removes the same heads for every input. *Dynamic* pruning chooses per input: an easy photo of a plain plate may need fewer heads than a cluttered scene. AdaViT (Meng et al., CVPR 2022) does this with small auxiliary "decision networks" that look at the features and output a keep or drop choice.

The catch is interpretability. The decision network reads a dense embedding, where each coordinate mixes many concepts at once. Think of a mixing desk with 384 unlabelled faders, each of which moves a bit of every instrument.

### Where sparse autoencoders come in

An SAE rewrites that dense vector as a much longer vector in which only a few entries are non-zero. The hope, supported by earlier work on language models, is that each entry then stands for one more readable concept. If the pruning decision flows through those entries, you can turn one up and see what the policy does.

That is the whole idea of the paper: keep the ViT and the decision network frozen, edit the SAE code, and observe the masks.

![Figure 1 of the paper: the pruning pipeline before steering, where the CLS embedding goes straight to the decision network, and after steering, where it passes through an SAE encoder, amplification, top-k and decoder](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-fig1.webp)
*Figure 1 of Lee and Har (2026): the unmodified pipeline on the left, and the SAE detour on the right. Only the input to the decision network changes.*

The right half of the figure is worth a second look. The steered embedding goes to the decision network. As drawn and as described, it is not fed back into the main residual stream, so the only thing steering can change is the set of heads that run.

## 2. The baseline: head pruning with a decision network

### The mechanism in plain terms

Picture a layer as six workers, and a supervisor who reads a one-line summary of the image before deciding who clocks in. The summary is the class token, written `CLS`: a learned extra token that gathers global information for classification. The authors feed it to the decision network because it carries the context relevant to the label.

For layer $\ell$, the network outputs one logit per head, $a_\ell \in \mathbb{R}^H$, where $H$ is the number of heads (6 here). Each logit is turned into a binary mask entry $M_{\ell,i} \in \{0,1\}$ for head $i$ using Gumbel-Sigmoid sampling. The paper then gates the head output:

$$h_{\ell,i} = M_{\ell,i}\,\mathrm{Attn}(Q,K,V)_{\ell,i}$$

Here $\mathrm{Attn}(Q,K,V)_{\ell,i}$ is the output of head $i$ in layer $\ell$, computed from queries $Q$, keys $K$ and values $V$. A zero mask entry removes the head's contribution.

### Why Gumbel-Sigmoid

A keep-or-drop choice is discrete, and you cannot backpropagate through a coin flip. The paper only names the trick, so the next formula is standard background and not taken from it. The Gumbel-Sigmoid (also called binary concrete) relaxation adds noise to the logit and squashes it:

$$\tilde M = \sigma\!\left(\frac{a + g_1 - g_2}{\tau}\right)$$

Here $\sigma$ is the logistic function, $g_1$ and $g_2$ are independent Gumbel noise samples, and $\tau$ is a temperature. As $\tau$ shrinks, $\tilde M$ is pushed toward ${0}$ or ${1}$, while gradients still flow during training.

A tiny example: with logit $a = 2$ and no noise, $\sigma(2) \approx 0.88$, so the head is very likely kept. With $a = -2$ the value is about ${0.12}$ and the head is likely dropped.

### The sparsity target

The backbone and decision networks are trained jointly: keep accuracy, and push head usage toward a target ratio. The paper does not print that loss. In the AdaViT family it is a penalty on the gap between the average mask value and the budget, but treat that as my recollection of the original method.

The reported outcome: the fine-tuned ViT-Small reaches 91.27% on CIFAR-100 unpruned, and the pruned model removes 30% of heads while holding 89.79%. That is a drop of 1.48 points (my subtraction).

### When the mechanism struggles

A decision network is only as good as the vector it reads. If two classes look alike in the CLS token, they get similar masks, whether or not that is ideal. It is also a learned heuristic: it can lock onto a shortcut and you would not see it in the logits.

## 3. The autoencoder: from 384 dense numbers to 64 active features

### Where it is attached

The authors take $x \in \mathbb{R}^{384}$, the CLS token from the residual stream entering the final layer. That choice matters: the SAE only ever sees the vector that the *last* decision network reads. Everything in this paper is a statement about layer 12's mask.

### The k-sparse autoencoder

A plain autoencoder squeezes data through a narrow middle. A sparse one does the opposite: it widens the middle and then forces almost all of it to be zero. Think of a huge dictionary where each sentence may use only 64 words.

The variant here is the **k-sparse** autoencoder of Makhzani and Frey. The encoder keeps only the $k$ largest responses:

$$z = \mathrm{TopK}\big(W_{\mathrm{enc}}(x - b_{\mathrm{dec}})\big), \qquad \hat x = W_{\mathrm{dec}}\,z + b_{\mathrm{dec}}$$

with $W_{\mathrm{enc}} \in \mathbb{R}^{n \times d}$ and $W_{\mathrm{dec}} \in \mathbb{R}^{d \times n}$. The input size is $d = 384$ and the latent size is $n = 3072$, an 8x expansion. $\mathrm{TopK}$ keeps the $k = 64$ largest entries and zeroes the rest, and $b_{\mathrm{dec}}$ is the decoder bias, a learned "average vector" subtracted first and added back later.

So about 2.1% of the latents are active for any image (my division of 64 by 3072). The training loss is just reconstruction error:

$$\mathcal{L}_{\mathrm{rec}} = \lVert x - \hat x \rVert_2^2$$

No L1 penalty is needed, because the top-k rule already fixes the sparsity.

### A worked micro-example

Shrink it to toy size: 3 input dimensions, 8 latents, $k = 3$. Say the encoder responses for one image are (0.9, 0.1, 0.2, 0.6, 0.0, 0.0, 0.4, 0.3). Top-k keeps the three largest, 0.9, 0.6 and 0.4, and sets the other five to zero. The decoder then rebuilds the input as a weighted sum of just three dictionary directions, plus the bias.

### How faithful is the detour?

Before editing anything, you need to know the SAE is not itself breaking the pruning decision. The authors train it for 100 epochs to an MSE of 0.0228, then replace $x$ with $\hat x$. Accuracy moves by −0.12% and final-layer head usage by +0.025, and the appendix states the average usage change is under 0.03.

That is a clean control, and it is the most important one in the paper. It says that later effects are mostly due to the edit, not to reconstruction noise. An MSE on its own says little without the scale of $x$, so the behavioural check is the more useful of the two.

SAE latents are not automatically clean concepts, though. Two posts here are useful antidotes: [dense latents that are features rather than bugs](/blog/paper-reading/ai-interpretability/dense-sae-latents-are-features-not-bugs), and [feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), where a latent silently stops firing when a more specific one takes over.

## 4. Steering: add to a set, then re-sparsify

### The edit

Choose an index set $S$ of latents. For each latent in the set, add a constant $\alpha$, then apply top-k again:

$$z'_i = \begin{cases} z_i + \alpha & i \in S \\ z_i & i \notin S \end{cases}, \qquad \tilde z = \mathrm{TopK}(z')$$

The steered embedding is $\tilde x = W_{\mathrm{dec}} \tilde z + b_{\mathrm{dec}}$, and that goes into the decision network. The scalar $\alpha$ is the steering strength, swept from 0 to 1.5 in the main plot.

### Why the second top-k matters

The second top-k is easy to skim past. It keeps the code at 64 active entries, so boosting one latent can push another out. It also means a latent in $S$ that was **off** for this image gets the value $\alpha$ and may enter the code. The formula applies to every $i \in S$, active or not.

![Three bar panels showing a toy sparse code with three active latents, then a boost added to two chosen latents, then top-3 applied again so one original latent is evicted](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-1.webp)
*A toy version of the steering step, with illustrative values. One boosted latent was off before and enters the code, and a previously active latent is evicted to make room.*

In the toy, latent 6 was zero and becomes 0.5, which beats latent 7 at 0.4. The reconstruction has lost something the image really had and gained something it did not. At small $\alpha$ this is a nudge, and at large $\alpha$ it can rewrite the code.

My inference: if $S$ holds as many latents as $k$ and $\alpha$ is large compared with typical activations, $\tilde z$ approaches "the class's favourite latents" regardless of the image. The paper reports neither the typical size of $z_i$ nor the size of $S$ for this sweep, so I cannot say where in the range that happens.

### Three ways to choose the set

The paper compares three definitions of $S$, all built from activation frequencies on the training set. The idea is borrowed from the top-k masking experiments in PatchSAE (Lim et al., ICLR 2025).

| Strategy | What goes into $S$ | What it needs at test time |
| --- | --- | --- |
| Per-class frequent | Latents most often active within one class | A class for the sample |
| Global frequent | Latents most often active across all classes | Nothing |
| Random | Randomly chosen latents | Nothing |

The overlap between the global and per-class top sets is reported as 0.1641, which the authors read as evidence that the SAE captures class-discriminative concepts. The overlap measure is not defined in the text. If it is shared latents divided by 64, then ${0.1641} \times 64 \approx 10.5$, which would fit an average over classes; that reading is mine.

## 5. Results

### Accuracy versus head usage

![Figure 2 of the paper: accuracy and final-layer head usage as steering strength rises from 0 to 1.5 for per-class, global and random latent sets](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-fig2.webp)
*Figure 2 of Lee and Har (2026). Left: accuracy. Right: head usage in the final layer. Per-class steering lowers usage while accuracy stays flat.*

The two panels need to be read together. Values below are approximate, read off the plot by me.

| Strategy | Strength | Accuracy | Final-layer head usage |
| --- | --- | --- | --- |
| Baseline | 0 | about 89.8% | about 0.68 |
| Per-class | 1.2 | about 89.7% | about 0.30 |
| Global | 1.2 | about 86.6% | about 0.29 |
| Per-class | 1.5 | about 89.6% | about 0.28 |
| Global | 1.5 | about 79% | about 0.16 |
| Random | 1.5 | about 88.4% | about 0.47 |

The sharpest comparison is at strength 1.2. Per-class and global steering land on almost the same head usage, yet accuracy differs by about three points. That is better evidence for "which latents matter" than comparing curves at equal $\alpha$, because it matches the thing being paid for.

Global steering does reach lower usage than per-class at 1.5, but only by giving up about eleven points. Random steering moves usage much less, which suggests that arbitrary latents rarely touch the pruning decision.

### Class-level head patterns

![Figure 3 of the paper: heatmaps of final-layer head usage for bowl, girl, pine tree, plate and whale before and after per-class steering at strength 1.2](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-fig3.webp)
*Figure 3 of Lee and Har (2026). Columns are the five classes with the largest accuracy gain; rows are heads h0 to h5. After steering, most cells are close to fully off or fully on.*

The authors highlight two classes. For bowl, accuracy rises from 76% to 82% while head usage falls from 0.72 to 0.33, mostly on heads h2 and h5. For pine tree it rises from 79% to 84% while usage falls from 0.93 to 0.35, on heads h2 and h3.

Bowl and plate both keep h2 and h5, which the authors read as semantically related classes sharing head subsets. A usage ratio times 6 gives an average number of heads: bowl drops from about 4.3 to 2.0, and pine tree from about 5.6 to 2.1 (my arithmetic).

The heatmap shows something the text does not dwell on. Before steering, cells take many intermediate values, so different bowl images used different heads. After steering, bowl's h2 and h5 sit at about 1.0 and the rest at about 0. The mask has become nearly the same for every image in the class.

That is control, but it is a particular kind. The input-dependent part of *dynamic* pruning has largely disappeared for these classes, replaced by something close to a per-class lookup table. My reading is that large boosts overwrite the image-specific content of the code.

### What the headline gain is in images

The CIFAR-100 test set has 100 images per class. That is a property of the dataset rather than a number from the paper. So the bowl result is a net change of 6 images.

![Two dot grids of one hundred bowl test images, 76 correct before steering and 82 correct after, with the six extra correct images highlighted](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-3.webp)
*Author-made picture of the reported bowl accuracies, assuming the standard 100 test images per class. Only the net change is known, not which images flipped.*

These five columns were also picked as the classes with the largest accuracy gain. With 100 classes and 100 images each, some classes will gain several images by chance alone. The overall accuracy line in Figure 2 moves by only about a tenth of a point, so the two showcased classes are not typical.

### How much compute is actually saved

The steering only touches the final layer's decision. Dropping final-layer usage from about 0.68 to about 0.30 removes about 0.38 × 6 ≈ 2.3 head evaluations per image, out of 72 in the model.

![A grid of twelve layers by six heads with only the last layer highlighted, showing about 4.1 heads in use before steering and about 1.8 after](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-2.webp)
*The reach of the intervention, computed by me from the approximate plot values: about 2.3 of 72 heads, roughly 3%.*

So the extra saving is around 3% of head evaluations, on top of the baseline's 30%, before counting the cost of running the SAE encoder and decoder. The paper reports no FLOPs or latency, and it does not claim a speed-up from steering. It is best read as a controllability probe, not an efficiency method.

## 6. The appendix: negative steering and latent structure

### Turning latents down

![Figure 4 of the paper: accuracy and head usage as steering strength goes from minus 1.5 to plus 1.5 for the three strategies](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-fig4.webp)
*Figure 4 of Lee and Har (2026). Negative strength raises per-class head usage, while accuracy stays flat.*

With $\alpha \lt 0$, per-class usage climbs to roughly 0.94 at −1.5 (approximate). The authors say this suppresses class-specific features and weakens the pruning signal. Global rises only modestly, to about 0.76, and random barely moves.

The part I find most informative is the accuracy panel. Per-class usage ranges from about 0.94 down to about 0.28 while accuracy stays near 89.7%. That suggests the final layer's head mask has little influence on accuracy over that range, at least under these edits.

This cuts both ways. It explains why the per-class saving is nearly free, and it also means the layer chosen for the study is a forgiving one. The global curve shows the limit: push usage to about 0.16 with the wrong latents and accuracy falls to about 79%.

### Do similar classes share latents?

![Figure 5 of the paper: an overlap matrix of top-64 latents for bowl, plate, beaver and squirrel, above four plots of latent activation frequency for those classes](/imgs/blogs/steering-sparse-autoencoder-latents-to-control-dynamic-head-pruning-in-vision-tr-fig5.webp)
*Figure 5 of Lee and Har (2026). Top: overlap of the top-64 latents between four classes. Bottom: how often each latent fires within each class.*

The matrix shows bowl and plate sharing about 0.38 of their top-64 latents, and beaver and squirrel about 0.39. Cross-pairs sit between 0.02 and 0.05. If overlap means shared latents over 64, then 0.38 is about 24 latents (my arithmetic).

The frequency plots show a few tall spikes on a low noisy floor. Each class has a handful of latents that fire on a large share of its images, plus a long tail.

This is correlational. Bowl and plate look alike, so sharing features is what you would expect from almost any reasonable representation. The plot does not show what any single latent encodes, and the paper displays no top-activating images or patches.

## 7. Critique

### The label question

This is the gap I would ask the authors about first. The per-class strategy defines $S$ from the latents frequent in a class, and at test time each sample needs a class to pick its set. The paper says the three strategies are evaluated "for each sample", with statistics from the training set, but not whether that class is the ground-truth label or a model prediction.

If it is the ground truth, the mask is chosen with knowledge of the answer. The classifier never sees $\tilde x$ directly, so the leak is limited to which heads run. It is still a channel from label to prediction, and it could account for the small accuracy bumps and the class-specific gains.

If it is a predicted class, the method needs a preliminary prediction before the final layer, and the paper should say how it gets one. Either way, the per-class versus global comparison is not like for like, because global uses no class information.

### Other things to keep in mind

- **Scope.** One layer, one backbone (ViT-Small), one dataset (CIFAR-100). The conclusion says so, and names earlier layers and foundation models as future work.
- **Missing settings.** The number of latents placed in $S$, the typical activation size, and the overlap definition are not given. Figure 5 uses a top-64, which may or may not match the steering set.
- **No error bars.** Random steering is one curve, with no spread over random draws or seeds.
- **Interpretability claim.** "Head subsets per class" is readable. What each *latent* means is never examined, so the explanation stops one level short.
- **Selection.** The showcased classes are chosen by accuracy gain.

### What would change my mind

I would be much more convinced by three experiments. First, pick $S$ from the model's own early prediction and show that per-class steering still beats global at matched head usage. Second, give a wrong class on purpose: if the accuracy stays flat with the wrong class's latents, the class-specific story weakens a lot.

Third, add a no-SAE baseline that sets the final-layer mask to a fixed per-class pattern, or to the two heads most used by that class. If that matches the steered results, the SAE is an elaborate way to reach a lookup table. If SAE steering does better, the latent level is earning its place.

## 8. Takeaways for practitioners

The recipe is cheap to try on your own dynamic-inference model, because it needs no retraining of the backbone or the gating network:

1. Find the vector your gate reads, and train a k-sparse autoencoder on it.
2. Check that swapping in the reconstruction leaves gate decisions and accuracy almost unchanged.
3. Build latent sets from activation statistics, and always include a random set.
4. Sweep the strength in both directions, and compare strategies at matched cost, not matched strength.
5. Check how much the gate still varies across inputs after steering. If it stops varying, you have built a static policy.

Step 5 is my addition, prompted by the heatmap. Step 4 is also mine, though the paper's two-panel plot gives you what you need to do it.

For a broader view of what gets removed when you prune transformers, see [pruning in LLMs](/blog/machine-learning/large-language-model/pruning-in-llm) and [efficient attention and vision transformers for the edge](/blog/machine-learning/edge-ai/efficient-attention-and-vision-transformers-for-edge).

The paper's contribution is modest and clear: it shows that a pruning gate can be pushed around through sparse latents, and that *which* latents you push matters. Whether that counts as explaining the gate, or only steering it, is still open.

## References

- Yousung Lee and Dongsoo Har. [Steering Sparse Autoencoder Latents to Control Dynamic Head Pruning in Vision Transformers (Student Abstract)](https://arxiv.org/abs/2603.26743). AAAI 2026. arXiv:2603.26743v1.
- Lingchen Meng et al. AdaViT: Adaptive vision transformers for efficient image recognition. CVPR 2022.
- Alireza Makhzani and Brendan Frey. [k-Sparse Autoencoders](https://arxiv.org/abs/1312.5663). 2013.
- Hoagy Cunningham et al. [Sparse autoencoders find highly interpretable features in language models](https://arxiv.org/abs/2309.08600). 2023.
- Hyesu Lim et al. Sparse Autoencoders Reveal Selective Remapping of Visual Concepts during Adaptation (PatchSAE). ICLR 2025.
