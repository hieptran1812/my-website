---
title: "Manifold-Aligned Guided Integrated Gradients: Moving the Attribution Path Into a VAE's Latent Space"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why Guided Integrated Gradients drifts off the image manifold, how MA-GIG fixes it by running the greedy path in a pretrained VAE's latent space, and what the DiffID, LPIPS and sanity-check numbers actually support."
tags:
  - paper-reading
  - integrated-gradients
  - feature-attribution
  - guided-integrated-gradients
  - data-manifold
  - variational-autoencoder
  - saliency
  - mechanistic-interpretability
  - icml-2026
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Manifold-Aligned Guided Integrated Gradients for Reliable Feature Attribution"
  authors: "Soyeon Kim, Seongwoo Lim, Kyowoon Lee, Jaesik Choi"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2605.02167"
---

> [!tldr]
> **Claim.** Integrated Gradients explanations get noisy when the path from a black baseline to the input passes through images that no camera would ever produce. Guided IG (GIG) avoids noisy gradients but still walks through pixel space, so its intermediate images drift off the data manifold. MA-GIG runs the same greedy, low-gradient-first path in the latent space of a pretrained VAE and decodes each step back to an image.
> **Why it matters.** It reframes attribution noise as a path-geometry problem, not only a gradient-noise problem, and it keeps the path-integral semantics of IG.
> **Most surprising result.** In the model-randomization sanity check, MA-GIG scores 0.625 against GIG's 0.308 and plain IG's 0.073, a bigger gap than any faithfulness metric shows.
> **Where it fails.** Its quality is capped by the VAE's domain fit, it still loses to GradCAM-style methods on ImageNet insertion, and a few numbers in the paper do not agree across tables.

Path attribution has a quiet assumption baked into it. To explain why a classifier called a photo "bull terrier", Integrated Gradients (IG) fades the photo in from black and adds up the gradients along the way. Every intermediate frame of that fade is an input the model was never trained on. If the model's gradients are wild on those frames, the wildness ends up in your saliency map.

This post walks through how Kim, Lim, Lee and Choi (KAIST and INEEJI) attack that assumption in **Manifold-Aligned Guided Integrated Gradients** (MA-GIG). I read the arXiv v3 PDF (2605.02167, May 2026), which carries the ICML 2026 proceedings header; the OpenReview copy sits behind a bot check. The method is short. The interesting parts are the geometric argument for why pixel-space paths fail, and the evidence the authors assemble that a decoder-guided path really is "more on-manifold".

## The problem: completeness does not care where the path goes

Start with the object everyone agrees on. A path method picks a curve $\gamma(t)$ from a baseline $x'$ (usually an all-black image) to the input $x$, and credits each pixel with the gradient it collected along that curve:

$$
A_i(\gamma) = \int_0^1 \frac{\partial f(\gamma(t))}{\partial \gamma_i(t)} \, \frac{\partial \gamma_i(t)}{\partial t} \, dt .
$$

Here $f$ is the classifier's probability for the target class, $i$ indexes one of the $n$ input features (pixels times channels), and $A_i$ is that feature's attribution. Plain IG uses the straight line $\gamma(t) = x' + t(x - x')$, which collapses the formula to $(x_i - x'_i)$ times the average gradient along the line.

Every path method satisfies **completeness**: the attributions sum to $f(x) - f(x')$. That is a budget constraint, not a quality guarantee. The paper makes this point well in its related-work section. Completeness fixes the total, but it says nothing about whether the gradients that make up the total came from sensible images or from garbage in between.

| Method | Path | What it fixes | What it ignores |
| --- | --- | --- | --- |
| IG | straight line in pixel space | nothing about the path | noisy regions, off-manifold frames |
| GIG | greedy, low-gradient pixels first | noisy, high-gradient regions | manifold drift |
| EIG / MIG | line or geodesic in VAE latent space | off-manifold frames | the classifier's noisy regions |
| MA-GIG | greedy, low-gradient latent dims first | both | depends on the VAE |

The table is the paper's thesis in one view. Earlier methods fix one of the two failure modes. MA-GIG claims to fix both by combining GIG's guidance with the latent space that EIG and MIG use.

![Figure 1 from Kim et al. (2026): the MA-GIG overview. Panel a compares IG, GIG and MA-GIG paths on a logit surface; panel b shows latent updates decoded onto the high-density region; panel c shows pixel-space updates crossing low-density regions and collecting noisy gradients](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-fig1.webp)

Figure 1 packs three ideas together. Panel a is the logit surface: the pink IG line crosses the peaks, while the guided paths skirt them. Panel b is the new part: steps are taken in a latent space $\mathcal{Z}$ and decoded through $D(\cdot)$ into the yellow high-density band. Panel c is the failure being fixed: GIG's pixel-space path wanders into the dark blue low-density region, and its gradient strips light up early, near the black baseline.

## Technique 1: Guided IG, and why its steps are axis-aligned

**The problem it solves.** The straight IG line can pass through regions where the classifier's output surface is jagged. Sum gradients through a jagged region and you accumulate noise that has nothing to do with the input.

**The analogy.** Think of crossing a mountain range to reach a valley town. IG walks the compass bearing straight over the peaks. GIG is a hiker who at every step moves only in the directions where the ground is flattest, leaving the steep moves for last.

**The mechanism.** Kapishnikov et al. (2021) frame the ideal path as the one minimizing total absolute gradient along the way, then approximate it greedily. At step $k$ the current image is $x^{(k)}$. GIG picks the set of features whose gradient magnitude is below a threshold:

$$
S^{(k)} = \left\{ i \;:\; \left| \frac{\partial f(x^{(k)})}{\partial x_i} \right| \le \tau^{(k)} \right\},
$$

where $\tau^{(k)}$ is an adaptive threshold, in practice a quantile so that a fixed fraction $q$ of features is selected. It then moves only those features toward the input:

$$
x^{(k+1)} = x^{(k)} + \Delta x^{(k)}, \qquad \Delta x^{(k)}_i = \begin{cases} \delta_i & i \in S^{(k)} \\ 0 & \text{otherwise.} \end{cases}
$$

Here $\delta_i$ is the step for feature $i$. The paper's key observation is about the shape of $\Delta x^{(k)}$: it is **sparse and axis-aligned**. It lives on a handful of coordinate axes of pixel space, the directions "brighten this pixel, leave every other pixel alone".

**Why that is a problem.** Natural images do not vary one pixel at a time. Edges, textures and shading move many correlated pixels together. So the directions along which an image can change while staying a plausible image, the tangent space of the data manifold, are almost never aligned with single-pixel axes. GIG's step therefore has a component that points straight off the manifold.

## Technique 2: the off-manifold drift argument

**The setup.** Assume the manifold hypothesis: natural images lie on a smooth $k$-dimensional submanifold $\mathcal{M}$ inside $\mathbb{R}^n$, with $k$ much smaller than $n$. At a point $x$ on it, the tangent space $T_x\mathcal{M}$ holds the directions of natural variation. Any update splits into a part along the tangent space and a part orthogonal to it:

$$
\Delta x^{(k)} = \Delta x^{(k)}_{\parallel} + \Delta x^{(k)}_{\perp}, \qquad \Delta x^{(k)}_{\parallel} = P_{T_{x^{(k)}}\mathcal{M}}\big(\Delta x^{(k)}\big).
$$

$P$ is orthogonal projection onto the tangent space and $\Delta x_{\perp}$ is the manifold-deviation error.

**The reach.** The argument leans on one number describing how curved the manifold is: its **reach** $\tau$ (a new symbol here, unrelated to the GIG threshold). Roughly, $\tau$ is the largest radius such that every point within that distance of $\mathcal{M}$ has a unique nearest point on it. A classical result from Federer (1959) says that any point $y$ that is actually on the manifold and close to $x$ can only sit a little way off the tangent plane:

$$
d(y, T_x\mathcal{M}) \le \frac{1}{2\tau}\, \lVert y - x \rVert^2 .
$$

The right-hand side is **quadratic** in the step length. A point on the manifold can bend away from the tangent plane, but only by the square of how far you went.

**Proposition 3.1 (off-manifold drift).** If $\lVert \Delta x \rVert \le \tau / 2$ and the orthogonal part satisfies $\lVert \Delta x_{\perp} \rVert > \frac{1}{\tau}\lVert \Delta x \rVert^2$, then $x^{(k+1)}$ is not on $\mathcal{M}$. The proof is two lines: if it were on the manifold, Federer's bound would cap the orthogonal part at half of that. The real content is the scaling. For an axis-aligned step that is misaligned with the tangent space, $\lVert \Delta x_{\perp} \rVert$ is a fixed fraction of $\lVert \Delta x \rVert$, so it is **first order**, while the manifold only tolerates **second order** deviation. Small steps make it worse, not better, in relative terms.

![A pixel-space GIG step splits into a small tangential part and an equal off-manifold part and lands off the arc, while a latent step decoded through the VAE follows the manifold](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-1.webp)

**A worked micro-example (author-computed).** Let the manifold be the unit circle in the plane, so the reach is $\tau = 1$. Stand at the 45 degree point $x = (0.707, 0.707)$. The tangent direction there is $(-0.707, 0.707)$. Now take a GIG-style step that moves only the second coordinate: $\Delta x = (0, 0.1)$.

- Tangential part: the dot product with the unit tangent is about 0.071.
- Orthogonal part: also about 0.071, because the step sits at 45 degrees to the tangent.
- Threshold in the proposition: the squared step length over the reach, which is 0.01. The orthogonal part is seven times larger.
- Check directly: the new point $(0.707, 0.807)$ has norm 1.073, so it sits 0.073 off the circle.

Now do the latent version. Parametrize the circle by angle, $D(\theta) = (\cos\theta, \sin\theta)$, and step $\theta$ by 0.1 radians. The decoded point is exactly on the circle, by construction. That is the whole idea of the paper in two dimensions.

**Accumulation.** The paper then states that drift accumulates over the path, $d(x^{(K)}, \mathcal{M}) \le \sum_k \lVert \Delta x^{(k)}_{\perp} \rVert + O(\kappa)$, with $\kappa$ collecting curvature terms, and notes that GIG needs on the order of ${1}/q$ steps. This bound is stated, not proved, and it is loose: the next GIG step starts from an off-manifold point, which the proposition does not cover. I read it as motivation rather than a theorem.

## Technique 3: MA-GIG, greedy guidance on latent coordinates

**The analogy.** Instead of walking the hiker through the mountains by compass, put them on a road network built by someone who knows the terrain. The road is the VAE decoder's image: every point on it looks like a real image. The hiker still chooses, at every junction, the flattest direction first.

**The mechanism.** Take a pretrained VAE with encoder $E$ and decoder $D$, mapping a latent space $\mathcal{Z} \cong \mathbb{R}^d$ to images, $d$ much smaller than $n$. Encode both ends: $z = E(x)$ and $z' = E(x')$. Start at $z^{(0)} = z'$. At each step, compute the gradient of the class probability with respect to the latent code by the chain rule through the decoder:

$$
g^{(k)} = \nabla_z f\big(D(z^{(k)})\big) = J_D(z^{(k)})^{\top} \, \nabla_x f\big(D(z^{(k)})\big).
$$

$J_D(z)$ is the $n \times d$ decoder Jacobian, the matrix of how each pixel responds to each latent coordinate. Then select the latent dimensions in the lowest $q$ quantile of $|g^{(k)}|$, and move only those a fraction $\eta \in (0, 1]$ of the way to the target:

$$
z_j^{(k+1)} = z_j^{(k)} + \eta \, \big(z_j - z_j^{(k)}\big) \cdot \mathbb{1}\{ j \in S^{(k)} \}.
$$

The latent update is still sparse and axis-aligned, but in $\mathcal{Z}$, not in pixel space. Its image in pixel space is approximately $J_D(z^{(k)}) \Delta z^{(k)}$, a weighted sum of decoder Jacobian columns. Each column $\partial D / \partial z_j$ is a direction the decoder can actually produce, so it is tangent to the decoder's manifold.

![Illustrative latent-selection grid: with q of 25 percent, the two lowest-gradient latent dimensions move first at each step, and the two highest-gradient dimensions stay at the baseline until the end of the path](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-2.webp)

**A worked micro-example (illustrative numbers).** Suppose a toy latent code has 8 dimensions with gradient magnitudes 0.90, 0.05, 0.40, 0.02, 0.60, 0.10, 0.03 and 0.70 at step 0. Use $q$ of 25 percent (two dims per step) and $\eta = 1$ for clarity.

1. Step 1 moves z4 and z7 (gradients 0.02 and 0.03) all the way to the input's code.
2. Step 2, assuming the ordering holds, moves z2 and z6.
3. Step 3 moves z3 and z5.
4. z1 and z8, the dims the classifier is most sensitive to, arrive last, right next to the input.

That ordering is the mechanism behind the paper's qualitative claim. Low-gradient background structure gets filled in first; the class-defining latent factors are deferred to the end, so the big gradients are collected on frames that already look like the object.

**The geometric guarantee, and its fine print.** Under Assumption 3.2, a "perfect autoencoder", the paper proves the decoded path lies on the manifold. The assumption has three parts: exact reconstruction $D(E(x)) = x$ on the manifold, surjectivity $D(\mathcal{Z}) = \mathcal{M}$, and a full-column-rank Jacobian everywhere. Then $\mathrm{Im}(J_D(z)) = T_{D(z)}\mathcal{M}$, and the first-order pixel update lies in the tangent space exactly. No real VAE satisfies any of the three parts exactly. The authors say so plainly and fall back to an empirical claim: a well-trained imperfect VAE still biases the path toward plausible images.

## Technique 4: making the attribution add up

Decoding a path is not enough; you still need an attribution that satisfies completeness against the real input. A real VAE reconstructs $x$ only approximately, so a path from $D(E(x'))$ to $D(E(x))$ would explain the wrong output difference.

The paper's fix is **endpoint correction**. The discrete path is $\tilde{x}^{(0)} = x'$, $\tilde{x}^{(K)} = x$, and $\tilde{x}^{(k)} = D(z^{(k)})$ in between. Attribution is a left Riemann sum over this polygon in pixel space:

$$
A_i = \sum_{k=0}^{K-1} \frac{\partial f(\tilde{x}^{(k)})}{\partial x_i} \, \big(\tilde{x}^{(k+1)}_i - \tilde{x}^{(k)}_i\big).
$$

As $K$ grows, this sum approaches $f(x) - f(x')$, so completeness holds up to discretization error. The appendix measures that residual at $K = 200$ on ResNet18 and reports a reduction relative to GIG of 9.8% on ImageNet, 33.0% on Oxford-IIIT Pet and 30.9% on Oxford 102 Flower.

![The MA-GIG pipeline: encode, loop over decode, pulled-back gradient, lowest-5-percent selection and latent move, then decode the path with corrected endpoints and sum gradient times pixel change](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-4.webp)

One consequence the paper does not dwell on, and which is my own reading: the final segment jumps from the last decoded frame $D(z^{(K-1)})$ to the true input $x$. That jump contains the whole reconstruction gap, all the fine pixel detail the VAE cannot represent, and it is attributed in a single step using the gradient at $D(z^{(K-1)})$. The first segment, from black to the first decoded frame, has the same character. For a sharp VAE this is small. For a VAE far from the target domain, this segment is where pixel-space artifacts can re-enter.

Two more practical notes from Algorithm 1 and Appendix F. The default is $K = 200$ steps, $q = 0.05$ (5% of latent dims per step) and a zero baseline. And the algorithm as written re-selects the lowest-gradient dims every step without saying what happens to dims that have already reached their target; GIG's reference implementation excludes finished features, and I assume the code does too, but the paper does not specify it.

## How the results are measured

The faithfulness metric is **DiffID** (Yang et al., 2023). It builds on insertion and deletion games: insertion keeps the top-ranked pixels and replaces the rest with the mean, deletion removes the bottom-ranked ones. DiffID compares the two at each perturbation level $\delta$:

$$
\psi(x, \delta) = f\big(\mathrm{Ins}(x, 1 - \delta)\big) - f\big(\mathrm{Del}(x, \delta)\big), \qquad \mathrm{DiffID} = \int_0^1 \psi(x, \delta)\, d\delta .
$$

At $\delta = 0$ both images are the full input, and at $\delta = 1$ both are the baseline, so $\psi$ is zero at both ends. The idea is that both perturbed images suffer similar distribution shift, so their difference cancels much of it. Higher is better.

The setup is three datasets (ImageNet, first 500 validation images; Oxford-IIIT Pet, a 370-image holdout; Oxford 102 Flower, first 500 validation images), three CNNs (ResNet18, VGG16, InceptionV1), and seven baselines: Gradient times Input, IG, IG2, AGI, EIG, MIG and GIG. The main VAE is the continuous-token autoencoder from MAR, trained on ImageNet.

![Figure 2 from Kim et al. (2026): attribution maps for Gradient times Input, IG, IG2, AGI, EIG, MIG, GIG and MA-GIG on ImageNet, Oxford-IIIT Pet and Oxford 102 Flower examples](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-fig2.webp)

Qualitatively, the difference is easy to see in Figure 2. The baselines spread speckle over the whole frame. GIG is sparser but scattered. MA-GIG concentrates on the dog's head and the lily's petals. In the appendix the authors also show MA-GIG lighting up dataset watermarks on Flower classes such as sunflower and sweet pea, a nice sign that it reports what the model uses rather than what a human expects.

## Results

![DiffID on ResNet18 for IG, GIG and MA-GIG across the three datasets, redrawn from Table 1 of the paper](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-3.webp)

Here are the ResNet18 rows of Table 1, with the strongest baseline per column. Relative gains are author-computed.

| Dataset (ResNet18) | IG DiffID | GIG DiffID | Best baseline | MA-GIG DiffID | MA-GIG vs GIG |
| --- | --- | --- | --- | --- | --- |
| Oxford-IIIT Pet | 0.3790 | 0.3634 | IG2 0.3823 | **0.4637** | +27.6% |
| Oxford 102 Flower | 0.1769 | 0.1891 | GIG 0.1891 | **0.2389** | +26.3% |
| ImageNet | 0.1358 | 0.2536 | GIG 0.2536 | **0.2707** | +6.7% |

MA-GIG has the best DiffID in 8 of the 9 dataset and classifier cells. The exception is Oxford-IIIT Pet on VGG16, where IG2 scores 0.6075 against MA-GIG's 0.5913. On deletion it is less dominant: GIG has the best deletion score on Pet/VGG16 (0.0333 against 0.0817) and on ImageNet/VGG16 (0.0524 against 0.0547). The ImageNet gain over GIG is also much smaller than on the fine-grained datasets.

![Table 1 from Kim et al. (2026): DiffID, insertion and deletion for all methods across ResNet18, VGG16 and InceptionV1 on the three datasets](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-fig4.webp)

**Is the path actually more on-manifold?** This is the claim that justifies the method, and the authors attack it from four directions.

- **LPIPS to the input.** Along the path, GIG's frames are perceptually much farther from the input than MA-GIG's (Figure 3). The mean area under the LPIPS curve drops by 27.4% to 28.7% across datasets.
- **Distributional diagnostics.** In ResNet18 feature space, the fraction of path frames inside the real-image k-nearest-neighbor support rises from 0.4024 to 0.5658, and PRDC recall from 0.1378 to 0.2055. The CLIP-space kNN check moves the same way. Mahalanobis distance barely moves (29.93 to 29.84), and energy scores were mixed.
- **Classifier confidence along the path.** MA-GIG recovers the target class earlier.
- **Model randomization (Efficient MPRT).** MA-GIG scores 0.625 against GIG's 0.308. Explanations that change more when weights are randomized are more tied to what the model learned, and less to the input or decoder.

![Figure 3 from Kim et al. (2026): LPIPS distance from each intermediate path sample to the input on ImageNet with ResNet18, GIG in red and MA-GIG in green](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-fig3.webp)

**Robustness and cost.** DiffID is flat across selection fractions of 0.05, 0.1 and 0.2, and it holds when the VAE is swapped for the Stable Diffusion 1, Stable Diffusion 2 or Kandinsky 2.1 autoencoders. On a 5,000-image ImageNet run the ranking survives (MA-GIG 0.2670, GIG 0.2532). The cost is about 5.1 seconds per image on Pet/ResNet18, against 2.2 for GIG, 1.0 for IG and 46.5 for MIG.

![Figure 4 from Kim et al. (2026): DiffID across selection fractions for MA-GIG and GIG, and across four VAE backbones with and without spherical interpolation](/imgs/blogs/manifold-aligned-guided-integrated-gradients-for-reliable-feature-attribution-fig5.webp)

**What is load-bearing and might not transfer.** Three things. First, a VAE that matches the data domain: the ImageNet-trained MAR autoencoder matches or beats SD2's despite SD2's much larger training set, and Kandinsky's has the lowest reconstruction error yet the lowest DiffID (0.2333). Reconstruction MSE correlates only moderately with DiffID (average Pearson r of 0.406). Second, image-classifier CNNs: no ViTs, no text, no audio. Third, DiffID with mean imputation as the faithfulness yardstick.

## Critique

**What is strong.** The framing is the contribution. Completeness lets a path method look principled while its path wanders through nonsense, and the paper names that gap precisely. The reach argument gives a crisp reason why axis-aligned pixel steps are the wrong primitive. The authors also do the extra work most attribution papers skip: four independent manifold-adherence diagnostics, a sanity check, a large-sample rerun and a runtime table. The limitations section openly concedes that GradCAM, I-GOS and iGOS++ beat it on ImageNet insertion.

**What is weak.**

- **The theory proves less than it sounds.** Proposition 3.1 shows that GIG leaves the manifold after one step; it does not bound how much that hurts attributions. The accumulation bound is unproved. The positive result needs a perfect autoencoder, which no experiment uses.
- **Numbers that do not agree across tables.** For ImageNet/ResNet18 with the MAR VAE, MA-GIG's DiffID is 0.2707 in Table 1, 0.2627 in Table 2, 0.2598 in the "without Slerp" column of Table 5, and 0.2670 on the 5,000-image run. The 0.2598 versus 0.2707 gap is larger than some of the margins the paper reports. The Pet and Flower figures, by contrast, agree between Table 1 and Table 5.
- **A mislabeled percentage.** Table 11 reports the confidence-AUC gain on ResNet18 as "+2.43%". The AUCs are 0.0267 and 0.0511, so that is a difference of about 0.024 in absolute AUC, or roughly a 91% relative gain (author-computed). Either way, the standard deviations (about 0.06) exceed the means, so this diagnostic is weak evidence.
- **The hyperparameter figure uses a different configuration.** Figure 4(a)'s fraction sweep uses the SD2 VAE with Slerp, not the MAR, linear-interpolation setup behind Table 1.
- **Missing ablation.** The obvious control is MA-GIG with random latent selection instead of lowest-gradient selection. That would separate the manifold effect from the guidance effect. EIG and MIG partially cover the other half, but they also change the interpolation scheme.

**What would change my mind.** If MA-GIG's advantage held up with a deliberately mismatched VAE (say, a face autoencoder on ImageNet), I would conclude the gain comes from smoothing or reordering, not from manifold alignment. Conversely, an experiment showing that DiffID tracks the measured support ratio across many VAEs would turn the manifold story from plausible into demonstrated.

For more on how much "data lies on a manifold" can be trusted, see [token embeddings violating the manifold hypothesis](/blog/paper-reading/ai-interpretability/token-embeddings-violate-the-manifold-hypothesis) and [approximating latent manifolds with vanishing ideals](/blog/paper-reading/ai-interpretability/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals). For the same "stay on the manifold" idea applied to steering instead of attribution, see [steering and rectifying latent representation manifolds](/blog/paper-reading/ai-interpretability/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll).

## References

- Kim, Lim, Lee, Choi. *Manifold-Aligned Guided Integrated Gradients for Reliable Feature Attribution.* ICML 2026. arXiv: https://arxiv.org/abs/2605.02167 (v3 used for this post). Venue page: https://icml.cc/virtual/2026/poster/65250
- Code: https://github.com/leekwoon/ma-gig
- Sundararajan, Taly, Yan. *Axiomatic Attribution for Deep Networks* (Integrated Gradients). ICML 2017.
- Kapishnikov et al. *Guided Integrated Gradients: An Adaptive Path Method for Removing Noise.* CVPR 2021.
- Federer. *Curvature Measures.* Transactions of the AMS, 1959.
- Related posts: [token embeddings violate the manifold hypothesis](/blog/paper-reading/ai-interpretability/token-embeddings-violate-the-manifold-hypothesis), [latent manifolds via vanishing ideals](/blog/paper-reading/ai-interpretability/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals), [steering and rectifying latent representation manifolds](/blog/paper-reading/ai-interpretability/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll)
