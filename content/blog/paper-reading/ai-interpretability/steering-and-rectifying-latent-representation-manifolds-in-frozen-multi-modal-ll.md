---
title: "SteerVAD: Rescaling Four Attention Heads of a Frozen MLLM to Catch Video Anomalies"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How SteerVAD picks four anomaly-sensitive attention heads inside a frozen InternVL3 with a Fisher-style separability score, rescales their outputs per scene with a tiny context-driven controller, and what its ablations really show once you write the scorer's logit out by hand."
tags: ["paper-reading", "interpretability", "video-anomaly-detection", "representation-manifolds", "attention-heads", "multimodal-llm", "representation-geometry", "probing", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Steering and Rectifying Latent Representation Manifolds in Frozen Multi-modal LLMs for Video Anomaly Detection"
  authors: "Zhaolin Cai, Fan Li, Huiyu Duan, Lijun He, Guangtao Zhai"
  venue: "ICLR 2026 (read from the ICLR proceedings camera-ready PDF)"
  url: "https://proceedings.iclr.cc/paper_files/paper/2026/file/634f75be78884d597c04eedeb12cc6fe-Paper-Conference.pdf"
---

> [!tldr]
> - **Claim.** A frozen multimodal LLM already contains a handful of attention heads whose outputs separate normal from anomalous video. SteerVAD finds them with a gradient-free separability score (RSA), then lets a 0.52M-parameter controller rescale those heads' features per scene before a logistic-regression scorer reads them.
> - **The mechanism in one line.** For each chosen head, $h' = h \odot (1 + s\,g)$: a scene-level suspicion scalar $s$ times a per-dimension steering vector $g$, both computed from the MLLM's own summary of the scene.
> - **Headline.** On UCF-Crime it reaches 87.15% frame AUC and on XD-Violence 83.02% AP, calibrating on 1% of the training videos (about 16 videos on UCF-Crime). That tops the tuning-free field but sits below fine-tuned Holmes-VAD (89.51 / 90.67).
> - **Most surprising.** The same four heads (L18H4, L23H24, L21H21, L22H7) are chosen on all 10 random calibration seeds, and going from 1% to 100% of the data buys only +0.27 AUC.
> - **Where it is weaker than it looks.** The "steering" never touches the model's forward pass, so it is closer to a context-gated probe than to activation steering. Two of its ablation baselines are, on paper, the same function class as plain linear probing, and the cleanest competing baseline (a probe on the context vector alone) is missing.

The diagram below is the whole method at a glance. The rest of this post unpacks it piece by piece, then writes out what the scorer actually computes and asks which part of the gain the geometry story really explains.

![Figure 3 from Cai et al. (2026): the SteerVAD framework. RSA picks latent anomaly expert heads inside a frozen MLLM; the hierarchical meta-controller turns the global context vector into gating and scaling signals that rectify those heads' features before a lightweight anomaly scorer](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-fig1.webp)

## The problem

Video anomaly detection (VAD) asks, frame by frame, whether something in a video is out of the ordinary: a fight, an explosion, a car crash. The classic recipes train a dedicated network, supervised, weakly supervised or unsupervised. All of them are expensive to train and generalize poorly to scenes they never saw.

Multimodal LLMs (MLLMs) changed the economics. You can fine-tune one for VAD (Holmes-VAD, Holmes-VAU), which works well but brings the data and compute bill back. Or you can stay tuning-free: freeze the model and read its output text (LAVAD, EventVAD) or its hidden states (HiProbe-VAD, by the same first author). These are cheap, but they read the model passively. Whatever biases pre-training baked into the representation, they inherit.

The paper names two such biases. **Representational bias**: a web-trained model allocates geometry to frequent, prototypical concepts, so rare anomalous events land close to normal ones. **Contextual ambiguity**: a person running is jogging in one scene and fleeing in another, and a feature read in isolation cannot tell which. The proposed fix is to stop reading and start reshaping: find the internal subspaces where anomalies already partly separate, then deform them per scene so they separate fully.

This post belongs to a cluster on representation geometry. If you want the contrast with methods that do edit the forward pass, read the posts on [rank-1 steering cost](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) and [kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) alongside this one.

## Contributions

In my words, the paper claims four things:

1. **A geometric reframing.** Normal and anomalous segments form two "representation manifolds" inside each attention head's 128-dimensional output space, and VAD failures are those manifolds sitting too close or tangling.
2. **RSA, a head-selection score.** An inter-to-intra scatter ratio, computed in one forward pass over a tiny calibration set, that ranks all 784 heads of InternVL3-8B and keeps the top $K = 4$ as "latent anomaly experts" (LAEs).
3. **The hierarchical meta-controller (HMC).** A global gate and $K$ low-rank adapters that turn one context vector into an elementwise rescaling of each LAE feature, which the paper calls anisotropic manifold scaling.
4. **Results.** State of the art among tuning-free methods on UCF-Crime and XD-Violence using 1% of the training data.

## Method

Offline, a small labeled calibration set $\mathcal{D}_{\text{calib}}$ goes through the frozen MLLM once to pick the LAE heads and train the controller and scorer. Online, each video is cut into 48-frame segments, 16 frames are sampled from each, and one forward pass yields the LAE features and the context vector. The output is a probability $p_t \in [0, 1]$ per segment.

The backbone is InternVL3-8B: an InternViT-300M vision encoder feeding a Qwen2.5-7B language model with 28 layers of 28 heads, so 784 candidate heads, each with $d_{\text{head}} = 128$ and a model width of $d_{\text{model}} = 3584$.

### Representational Separability Analysis: which heads already see anomalies

**The problem.** Most of the 784 heads have nothing to do with anomalies, and training a probe per head would cost 784 optimization runs. You want a cheap score that says "this head already partly separates the two classes."

**The intuition.** Picture each head as a camera pointed at the data. A good camera shows two tight crowds standing far apart. A bad one shows two overlapping smears. The score is literally "distance between the crowds divided by how spread out they are."

**The mechanism.** Run every calibration segment through the model once, store every head's output vector in a per-head feature bank split by label, compute class centroids and spreads, score, sort, keep the top $K$. The calibration set is first balanced by undersampling the majority class.

**The math.** For head $(l, k)$, layer $l$ and index $k$, let $\mu^{(l,k)}_{\text{anom}}, \mu^{(l,k)}_{\text{norm}} \in \mathbb{R}^{128}$ be the class centroids and $\sigma^2_{\text{anom}}(l,k), \sigma^2_{\text{norm}}(l,k)$ the mean squared distance of each class's vectors to its own centroid. The score is

$$
S_{\text{RSA}}(l,k) = \frac{\lVert \mu^{(l,k)}_{\text{anom}} - \mu^{(l,k)}_{\text{norm}} \rVert_2^2}{\sigma^2_{\text{anom}}(l,k) + \sigma^2_{\text{norm}}(l,k)}
$$

The appendix uses summed scatter instead of variance, which ranks heads identically on a balanced set. It is a Fisher-style ratio, but an isotropic one: both numerator and denominator are taken over all 128 dimensions at once rather than along a single best projection, as Fisher's linear discriminant would.

**Worked example.** The figure below shows two made-up heads in two dimensions (author-constructed numbers, not from the paper). Head A puts normal segments around the origin and anomalous ones around $(3, 2)$, each with variance 0.5, so $S = 13 / 1.0 = 13$. Head B puts the anomalous centroid at $(1, 0.5)$ with variance 2 per class, so $S = 1.25 / 4 \approx 0.31$. Head A wins by a factor of more than 40.

![Two toy heads scored by RSA: Head A has tight, distant clusters and a score of 13; Head B has diffuse, overlapping clusters and a score of 0.31](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-1.webp)

**When it fails.** Isotropic scatter punishes a head that separates the classes perfectly along one direction but is noisy in the other 127. Fisher's projected ratio would rate that head highly; RSA may not. The paper's defense is empirical: against Silhouette and k-NN purity, two nonlinear criteria, RSA selects the identical expert set (Table 17) while taking 0.14 s instead of 0.86 s and 6.87 s. Centroid distance also assumes each class is roughly one blob. The appendix concedes that "anomaly" is a union of very different sub-events (arson, theft, crashes), whose mean may sit somewhere none of them do.

### The hierarchical meta-controller: two signals from one vector

**The problem.** Even the best heads leave normal and anomalous features partly entangled, and the right correction depends on the scene. Amplifying a "fast motion" dimension helps in a parking lot and hurts at a hockey game.

**The intuition.** Think of a sound engineer with a master fader and a graphic equalizer. The master fader decides whether to touch the mix at all. The equalizer decides which frequency bands to boost or cut. SteerVAD's global scrutiny gate is the fader; the local gating module is a separate equalizer for each expert head.

**The mechanism and the context vector.** Both signals come from a single vector $c \in \mathbb{R}^{3584}$: the final-layer hidden state at the position of the first generated token. The prompt (Prompt 3 in the appendix) asks the model to answer Yes or No about abnormal events before anything else. So $c$ is, quite literally, the model's state right before it commits to its yes/no verdict. Keep that in mind for the critique.

**The math.** The global scrutiny gate (GSG) is a two-layer MLP with batch norm that squashes $c$ to one number:

$$
s_{\text{global}} = \sigma\big(W_2\,\mathrm{ReLU}(\mathrm{BN}(W_1 c))\big) \in [0, 1]
$$

where $W_1 \in \mathbb{R}^{128 \times 3584}$, $W_2 \in \mathbb{R}^{1 \times 128}$, BN is BatchNorm1d and $\sigma$ is the sigmoid. Near 0 means "benign, leave it alone"; near 1 means "suspicious, rectify hard."

The local gating module (LGM) has one low-rank adapter per expert head $i \in \{1, \dots, K\}$, each mapping the same $c$ to a dense vector in $[-1, 1]^{128}$:

$$
g_i = \tanh\big(U_i\, D_i\, c\big), \qquad D_i \in \mathbb{R}^{4 \times 3584},\; U_i \in \mathbb{R}^{128 \times 4}
$$

Both linear maps have no bias, by design, so the adapters can only modulate, never shift. The rank is $r = 4$.

**Parameter count.** The GSG holds 459,265 parameters and the LGM 59,392, for 518,657 in the controller and 519,170 with the 513-parameter scorer, about 1 MB on disk and roughly a million extra FLOPs per segment. A small inconsistency: Table 7 annotates the down-projection as shared across the $K$ adapters, yet ${4 \times (3584 \times 4 + 4 \times 128) = 59{,}392}$ is exactly the count for four separate down-projections. A shared one would give ${14{,}336 + 4 \times 512 = 16{,}384}$ (author-computed). The reported count matches unshared adapters.

### Anisotropic manifold scaling: the actual rectification

**The mechanism.** Combine the two signals in a residual, elementwise rescale:

$$
h'_i = h_i \odot \big(1 + s_{\text{global}}\, g_i\big)
$$

Because $s_{\text{global}} \in [0, 1]$ and $g_i \in [-1, 1]^{128}$, every per-dimension factor lies in $[0, 2]$. A dimension can be roughly doubled, left alone, or squeezed toward zero. It can never change sign, and when $s_{\text{global}} \approx 0$ the head passes through untouched. "Anisotropic" just means the factor differs per dimension, so the point cloud is stretched along some axes and squashed along others.

**Worked example.** Take a 6-dimensional toy feature $h = (0.8, -0.5, 1.2, 0.3, -0.9, 0.6)$ and steering vector $g = (0.9, -0.8, 0.1, -0.95, 0, 0.7)$ (author-constructed). In a suspicious scene with $s = 0.9$, the factors are $(1.81, 0.28, 1.09, 0.145, 1.00, 1.63)$ and the rectified feature is $(1.45, -0.14, 1.31, 0.04, -0.90, 0.98)$: dimensions 1 and 6 boosted, 2 and 4 nearly erased. In a benign scene with $s = 0.05$, every factor stays within 5% of one and $h'$ is almost exactly $h$.

![Worked example of anisotropic scaling on a 6-dimensional feature: with suspicion 0.9 some dimensions are amplified up to 1.81x and others suppressed to 0.145x, while with suspicion 0.05 every factor stays near 1](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-2.webp)

The geometric payoff comes from the gate, not from the scaling alone. Normal segments, whose suspicion is pushed toward zero, stay where they were. Suspicious segments get stretched along the dimensions the controller learned to boost and flattened along the ones it learned to suppress. The map is different for every input, which is what lets a fixed linear boundary separate clouds that were entangled before.

![Before and after: raw LAE features of normal and anomalous segments overlap; after rescaling, normal points stay put because their suspicion is near zero while anomalous points are stretched along axis 1 and compressed along axis 2 into a band a linear boundary can separate](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-3.webp)

The appendix frames this in topology (local diffeomorphisms, "singular projections"). I find that framing more decorative than load-bearing. A factor of exactly zero needs $s_{\text{global}} = 1$ and $g = -1$ at once, which a sigmoid and a tanh only approach asymptotically. And because the map depends on the input through $c$, it is not one transformation of a manifold but a family of transformations, one per sample.

**When it fails.** If the gate misfires on a busy but normal scene, features that should be left alone get rescaled, which is why the loss penalizes $s_{\text{global}}$ on normal samples.

### Scoring, smoothing and training

The $K$ rectified features are concatenated into $F^{(t)} \in \mathbb{R}^{512}$ and a logistic regression gives $p_t = \sigma(w^\top F^{(t)} + b)$. The segment probabilities are painted onto their frames and smoothed with a 1D Gaussian kernel of standard deviation $\sigma_g = 6$:

$$
A_t = \frac{\sum_{j=1}^{T} p_j\, G(t - j; \sigma_g)}{\sum_{j=1}^{T} G(t - j; \sigma_g)}, \qquad G(x; \sigma_g) = e^{-x^2 / (2\sigma_g^2)}
$$

Training is end to end over the controller and scorer, with binary cross-entropy plus a sparsity term that keeps the gate quiet on normal data:

$$
\mathcal{L} = \mathcal{L}_{\text{BCE}} + \lambda_{\text{reg}} \frac{1}{\lvert \mathcal{B}_{\text{norm}} \rvert} \sum_{j \in \mathcal{B}_{\text{norm}}} \big(s^{(j)}_{\text{global}}\big)^2
$$

with $\lambda_{\text{reg}} = 0.1$, Adam at learning rate ${10^{-3}}$, batch 64, 1000 epochs, which takes about 28 seconds on one RTX A6000 because the features are pre-extracted. Flagged segments can optionally be re-submitted to the unmodified MLLM to generate a text explanation.

A compact PyTorch-shaped sketch of the trainable part (my paraphrase of Algorithm 2):

```python
class SteerVADHead(nn.Module):
    def __init__(self, d_model=3584, d_head=128, K=4, r=4, d_hidden=128):
        super().__init__()
        self.gsg = nn.Sequential(nn.Linear(d_model, d_hidden), nn.BatchNorm1d(d_hidden),
                                 nn.ReLU(), nn.Linear(d_hidden, 1), nn.Sigmoid())
        self.down = nn.ModuleList(nn.Linear(d_model, r, bias=False) for _ in range(K))
        self.up = nn.ModuleList(nn.Linear(r, d_head, bias=False) for _ in range(K))
        self.scorer = nn.Linear(K * d_head, 1)

    def forward(self, H, c):              # H: [B, K, 128] LAE outputs, c: [B, 3584]
        s = self.gsg(c)                   # [B, 1] global suspicion
        G = torch.stack([torch.tanh(u(d(c))) for d, u in zip(self.down, self.up)], 1)
        H_rect = H * (1 + s.unsqueeze(-1) * G)   # anisotropic scaling, factors in [0, 2]
        return self.scorer(H_rect.flatten(1)), s  # logit, plus s for the sparsity loss
```

### What the scorer actually computes

Here is the derivation the paper does not make, and I think it is the most useful way to read SteerVAD. Split the scorer weights into per-head blocks $w_i \in \mathbb{R}^{128}$ and expand the logit:

$$
z = b + \sum_{i=1}^{K} w_i^\top h_i \;+\; s_{\text{global}}(c) \sum_{i=1}^{K} \big(w_i \odot g_i(c)\big)^\top h_i
$$

The first sum is an ordinary linear probe on the four heads. The second is a probe whose weights are chosen per scene by $c$ and switched on by the gate. If you drop the tanh for small inputs, each head's term becomes $s(c)\, h_i^\top \mathrm{diag}(w_i)\, U_i D_i\, c$: a rank-4 bilinear interaction between the head's output and the model's scene summary. So SteerVAD is, functionally, **a linear probe on four heads plus a gated, low-rank bilinear term that mixes in the context vector.**

Two consequences follow, both author-derived. First, a context-free scaling vector $v$ is absorbed into the scorer, since $w^\top(h \odot (1 + v)) = (w \odot (1 + v))^\top h$, and a context-free additive vector is absorbed into the bias, since $w^\top(h + v) + b = w^\top h + (w^\top v + b)$. Both are the same function class as plain linear probing. Second, the rectified features never flow back into the network. The MLLM's attention, residual stream and generated text are exactly what they would have been without SteerVAD. "Steering" here means reshaping a feature on its way to a classifier, not intervening on the model.

## Experiments & results

The evaluation uses the two standard benchmarks. UCF-Crime has 1,900 surveillance videos over 13 anomaly types (1,610 train, 290 test) and is scored by frame-level AUC. XD-Violence has 4,754 videos from movies, sports and online sources over 6 types (3,954 train, 800 test) and is scored by AP. Calibration uses a random 1% of each training split; testing uses the full official test sets.

![Table 1 from Cai et al. (2026): comparison with weakly supervised, self-supervised, unsupervised, fine-tuned and tuning-free methods on UCF-Crime (AUC) and XD-Violence (AP)](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-fig3.webp)

| Method | Regime | Backbone | UCF AUC (%) | XD AP (%) |
| --- | --- | --- | --- | --- |
| LAVAD | tuning-free, text | BLIP-2 + LLM (~14B) | 80.28 | 62.01 |
| EventVAD | tuning-free | ViT + LLM (~7B) | 82.03 | 64.04 |
| VERA | few-parameter | ~8B | 86.55 | 70.54 |
| HiProbe-VAD | few-parameter probe | ~8B | 86.72 | 82.15 |
| **SteerVAD** | few-parameter, 1% data | InternVL3-8B | **87.15** | **83.02** |
| VadCLIP | weakly supervised, full data | ViT | 88.02 | 84.51 |
| Holmes-VAD | fine-tuned | ViT + LLM (~7B) | 89.51 | 90.67 |

Read it carefully. Over the strongest tuning-free baseline, HiProbe-VAD, the margin is +0.43 AUC and +0.87 AP. VadCLIP, a fully trained weakly supervised CLIP method, still beats SteerVAD on both benchmarks, and Holmes-VAD leads by 2.36 AUC and 7.65 AP (author-computed differences). The fair summary is "best of the cheap methods, close to the expensive ones on UCF-Crime, clearly behind them on XD-Violence."

The t-SNE plots are the paper's visual evidence for the geometry story: overlapping clouds before, two compact clusters after.

![Figure 4 from Cai et al. (2026): t-SNE of aggregated LAE features on XD-Violence and UCF-Crime, original versus rectified, normal in blue and abnormal in red](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-fig2.webp)

I would discount this figure: the controller was trained to separate exactly these labels, and t-SNE exaggerates gaps. Clean clusters after supervised training are expected, not independent confirmation.

### Ablations

The ablations on UCF-Crime carry most of the argument.

![Ablation bars on UCF-Crime: linear probing 81.33, static scaling 84.21, additive steering 85.02, no global gate 85.94, full model 87.15; head selection: first-to-mid layers 63.16, random 69.57, mid-to-last 84.68, RSA 87.15](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-4.webp)

- **Controller design.** A linear probe on the raw four heads gets 81.33. Static scaling reaches 84.21 and additive steering 85.02. The LGM without the global gate reaches 85.94, and the full model 87.15. The 1.21-point drop without the gate is the cleanest evidence that the master-fader design matters.
- **Head selection.** RSA's top four give 87.15. Heads from mid-to-last layers give 84.68, random heads 69.57, first-to-mid layers 63.16. Choosing the right heads is worth far more than any controller refinement.
- **HMC input.** Feeding the adapters $[c, h_i]$ instead of $c$ alone drops AUC to 86.35, which the authors attribute to overfitting on 128-dimensional local noise.
- **Stability.** Ten calibration seeds pick the identical four heads and give ${87.15 \pm 0.04}$ AUC. For the top-20 heads, though, pairwise Jaccard overlap across seeds ranges from 0.38 to 0.90 (Figure 7), so the stability is a property of the very top of the ranking.

![Left: AUC barely moves from 87.15 at 1% calibration data to 87.42 at 100% while training time grows from under a minute to about 49 minutes. Right: AUC versus number of expert heads K peaks at 87.15 for K = 4](/imgs/blogs/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll-5.webp)

The data-efficiency curve is striking: 87.15 at 1%, 87.42 at 100%. Expert count peaks at $K = 4$, and frames per segment saturate at 16 (87.15 versus 87.23 at 24).

### Transfer, cost and robustness

- **Cross-dataset.** Calibrated on UCF-Crime and tested on XD-Violence, SteerVAD gets 71.31 AP against a reproduced HiProbe-VAD's 70.66. The reverse direction gives 81.04 versus 80.82 AUC. That is a drop of 11.71 AP and 6.11 AUC from in-domain (author-computed), with only a fraction of a point over the probing baseline.
- **Cross-backbone and open set.** LLaVA-OV gets 81.52 / 74.65 and Qwen2.5-VL 84.11 / 79.82, so the backbone matters a lot. On UBnormal, without recalibration, it reaches 72.21 AUC, with no baseline reported.
- **Class balance and labels.** A 5:5 calibration ratio is best; 4:6 to 6:4 stays above 86 AUC. Video-level labels cost only 0.14 AUC (87.01).
- **Per class.** Assault (95.17), road accidents (89.64) and vandalism (88.16) are easy. Abuse (68.84) and burglary (75.47), which visually resemble normal interaction and normal entry, are hard.
- **Latency.** A segment with 16 frames takes 1.52 s and 20.4 GB of VRAM on an A6000. A 48-frame segment is 1.6 s of 30 fps footage, so the system runs at roughly real time on one camera (author-computed, assuming 30 fps).

What is load-bearing and may not transfer: the specific prompt that makes $c$ a yes/no pre-commitment state, the InternVL3 backbone (Qwen2.5-VL loses three points on UCF-Crime), and the assumption that anomalies in your domain are visually salient enough for four heads to already partly separate them.

## Critique

**What is genuinely strong.** RSA is a cheap, reproducible way to localize task-relevant heads, and its agreement with Silhouette and k-NN purity plus identical top-4 picks across seeds make a real interpretability point: VAD-relevant signal in this MLLM is concentrated in a few late-middle heads (layers 18 to 23). The controller is tiny, fast and data-efficient, and the gate ablation shows that scene-level gating helps. The appendix is unusually complete about cost.

**What is weak or overstated.**

- **The abstract and the method disagree.** The abstract says the HMC conditions jointly on global context and LAE outputs. Section 3.4, Algorithm 2 and Table 18 all use $c$ alone, and Table 18 shows that adding $h_i$ hurts.
- **Two baselines are reparameterizations.** As derived above, static scaling and additive steering followed by logistic regression span the same function class as the linear probe. Their gains (+2.88 and +3.69 over 81.33) must come from optimization or regularization differences, not from added geometric expressivity, and the paper does not discuss this.
- **The context vector is doing unexamined work.** $c$ is the hidden state right before the model answers Yes or No to "is there an anomaly?" A probe on $c$ alone is the obvious baseline and is missing. HiProbe-VAD, which probes hidden states, already reaches 86.72; the linear probe on the four heads reaches only 81.33. It is plausible that much of the gap between 81.33 and 87.15 is the model's own verdict entering through the gate.
- **"Steering" is a misnomer for interpretability readers.** Nothing is written back into the model. The explanation text comes from the unmodified MLLM, and the "attention" heatmaps in Figure 10 cannot reflect a change in the model's attention, since there is none.
- **Label provenance is unclear.** The default setup uses segment-level labels for calibration, but UCF-Crime's official training split ships only video-level labels. The paper does not say where segment labels came from, although the video-level variant (87.01) suggests it barely matters.
- **Small margins.** The +0.43 margin over HiProbe-VAD comes without seeds or confidence intervals for the baselines.

**Missing ablations.** A scorer on $c$ alone and on $[c, h]$ without any scaling; an RSA variant with Fisher's projected ratio; the controller applied to random or mid-to-last heads, to separate "good heads" from "good controller"; and an actual write-back intervention that feeds $h'$ into the residual stream and checks whether the generated explanations change.

**What would change my mind.** If a logistic regression on the concatenation $[c, h_1, \dots, h_4]$, trained with the same 1% data and regularization, landed within half a point of 87.15, I would read SteerVAD as a well-tuned probe whose geometry story is narrative. If it landed near 81 to 83, the gated multiplicative interaction is doing real work and the "rectification" framing earns its keep.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **RSA as a general head-finder.** The score is task-agnostic. Run it on refusal, deception or hallucination labels to shortlist heads for circuit analysis before spending compute on attribution patching.
2. **A true intervention variant.** Write the rectified head outputs back into the residual stream at their layers and measure whether the model's own yes/no answer improves. That would turn a probe into steering and test the manifold claim causally.
3. **Per-camera calibration.** With 16 videos and 28 seconds of training, each deployment site could calibrate its own controller on its own notion of normal.
4. **Reading the steering vectors.** Inspect which of each head's 128 dimensions the adapters consistently boost or suppress, and whether those align with the difference-in-means direction. The same question is asked of subspace methods in the [Grassmannian geodesic steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti) post.

## References

- Zhaolin Cai, Fan Li, Huiyu Duan, Lijun He, Guangtao Zhai. *Steering and Rectifying Latent Representation Manifolds in Frozen Multi-modal LLMs for Video Anomaly Detection.* ICLR 2026. Camera-ready PDF: https://proceedings.iclr.cc/paper_files/paper/2026/file/634f75be78884d597c04eedeb12cc6fe-Paper-Conference.pdf (this post was written from that version). arXiv: https://arxiv.org/abs/2602.24021. Venue page: https://iclr.cc/virtual/2026/poster/10007378
- Code: https://github.com/CebCai/SteerVAD
- Sibling posts on this site: [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [Kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering), [Grassmannian geodesic steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti)
