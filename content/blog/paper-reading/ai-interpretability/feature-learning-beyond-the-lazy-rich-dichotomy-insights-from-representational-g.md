---
title: "Feature Learning beyond the Lazy-Rich Dichotomy: Reading Feature Learning off the Geometry of Neural Manifolds"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Chou, Le, Wang and Chung measure feature learning by how packable a network's class manifolds are, and what manifold radius, dimension and alignment reveal that weight changes and kernel alignment miss."
tags: ["paper-reading", "ai-interpretability", "representational-geometry", "manifold-capacity", "feature-learning", "lazy-vs-rich", "neural-manifolds", "glue", "out-of-distribution", "icml-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Feature Learning beyond the Lazy-Rich Dichotomy: Insights from Representational Geometry"
  authors: "Chi-Ning Chou, Hang Le, Yichen Wang, SueYeon Chung"
  venue: "ICML 2025 (spotlight)"
  url: "https://arxiv.org/abs/2503.18114"
---

> [!tldr]
> - **What it proposes.** Stop asking "did the weights move?" and ask "did the class manifolds untangle?". The paper measures feature learning with **manifold capacity**: how many class point clouds a layer can pack per neuron while staying linearly separable under random labelings.
> - **The mechanism.** Capacity comes with a set of effective geometric measures (GLUE): manifold **radius**, **dimension**, and three **alignment** terms. A rough formula ties the first two to capacity: $\alpha_M \approx (1 + R_M^{-2})/D_M$.
> - **Why it matters.** Capacity orders networks correctly by how rich their training was, it can tell a network that *started* with good features from one that had to learn them, and the geometry splits "rich learning" into distinct strategies and stages.
> - **Most surprising result.** RNNs initialized with low-rank and high-rank recurrent weights end training at about the same capacity, yet with opposite geometry: one has larger radius and smaller dimension, the other the reverse.
> - **Where it falls short.** The theory covers one gradient step in a 2-layer network; the deep-net evidence is VGG-11 and ResNet-18 on CIFAR, analysed at the last layer only, and the OOD story is correlational.

![Figure 1 from Chou et al. (2025): a network maps images to class manifolds; lazy training leaves them tangled, rich training untangles them](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-fig1.webp)

The schematic above is the whole paper in one picture. Each class of inputs (all the cats, all the dogs) becomes a cloud of points in a layer's activation space. A network that learns task-relevant features pulls those clouds into small, well-separated shapes. A network that does not leaves them sprawling and interleaved. The rest of this post unpacks how to turn that picture into numbers, and what the numbers reveal.

## The problem: "lazy versus rich" is a single bit

A decade of deep-learning theory sorts training into two regimes. In the **lazy** (or kernel) regime, a wide network barely moves its weights. It behaves like a fixed random-feature model, and learning amounts to fitting a linear readout on top. In the **rich** (or feature-learning) regime, the hidden layers change and build features tailored to the task. Chizat, Oyallon and Bach showed you can slide between the two by scaling the network's output: a large output scale makes training lazy, a small one makes it rich.

The tools people use to decide which regime a network is in all share a blind spot. They measure **change**, and they measure it on **weights or kernels**:

| Measure | What it computes | What it cannot see |
| --- | --- | --- |
| Accuracy curves | Train and test accuracy over epochs | Lazy and rich nets can reach the same accuracy |
| Weight change | $\lVert W_t - W_0 \rVert_F / \lVert W_0 \rVert_F$ | Whether the change helps the task |
| NTK-label alignment | CKA between the tangent kernel and $yy^\top$ | Needs gradients; not representation-based |
| Representation-label alignment | CKA between $X_t X_t^\top$ and $yy^\top$ | Can rank initial feature quality wrongly |

The authors push on three gaps. First, change is not the same as good features: catastrophic forgetting is also a large representational change. Second, many different architectures, objectives and initializations all count as "rich", yet they may learn very differently. Third, in neuroscience you cannot measure synaptic weights across a circuit, but you can record neural activity. So you want a method that runs on **activations alone** and that **quantifies** task-relevant structure, not just detects motion.

If you have read our posts on [superposition](/blog/machine-learning/ai-interpretability/what-is-superposition) or the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), this is a different angle on the same question: what makes a representation useful to a linear reader? Those posts look at individual feature directions. This paper looks at whole class clouds at once.

## Contributions

1. **Capacity as a feature-learning meter.** Use the change in manifold capacity over training as a representation-based measure of how rich learning was, justified empirically on 2-layer nets and VGG-11/ResNet-18, and theoretically for one gradient step in a 2-layer net (Theorem 3.1).
2. **Wealthy versus poor initialization.** The capacity value at initialization separates networks that start with many task-relevant features from those that start with few, something change-based measures cannot do.
3. **Subtypes of rich learning.** The effective geometry (radius, dimension, alignments) reveals distinct learning **strategies** and multiple learning **stages** hidden under a smooth accuracy curve.
4. **Two applications.** Structural inductive biases in RNNs trained on neuroscience tasks, and the failure of out-of-distribution transfer in an "ultra-rich" regime.

## Method

![Figure 3 from Chou et al. (2025): (a) lazy and rich training both raise test accuracy but only rich training moves the weights; (b) capacity as packability, and capacity over epochs; (c) how each geometric measure pushes capacity](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-fig3.webp)

The method has three moving parts: a definition of a **class manifold**, a number for how **packable** a set of manifolds is (capacity), and a decomposition of that number into **geometry** (GLUE). I will climb each one from the problem to the math.

### Technique 1: class manifolds as convex hulls

**Problem.** "The representation of class $i$" is a cloud of points, not a single vector. You need an object you can reason about for linear separation.

**Mechanism.** Let $P$ be the number of classes and $N$ the number of neurons in the layer you study. Let $\Phi(x) \in \mathbb{R}^N$ be the layer's activation vector for input $x$, and let $X_i$ be the inputs in class $i$. The paper defines the $i$-th class manifold as

$$
M_i = \operatorname{conv}\big(\{\Phi(x) : x \in X_i\}\big) \subseteq \mathbb{R}^N ,
$$

the convex hull of the class's activation points. Taking the hull costs nothing for linear classification: a hyperplane separates two point sets exactly when it separates their convex hulls. In the deep-net experiments, $\Phi$ is the 512-dimensional layer just before the 10-way classifier, with $P = 10$ manifolds and 50 sampled images per class, all from the **test** set.

**Analogy.** Think of each class as a balloon wrapped tightly around its points. Feature learning is the network shrinking, flattening and moving balloons so that a flat sheet can slide between any grouping of them.

![What the geometry measures: two class manifolds with centers, axes, radius, dimension and center alignment](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-1.webp)

The sketch above names the parts you will meet again. Each manifold has a **center** (a vector from the origin) and **axes** (directions of within-class variation around that center). Their sizes and angles are what GLUE measures.

### Technique 2: manifold capacity, or how many balloons fit per dimension

**Problem.** Separability is usually a yes or no question with a margin attached. A margin is worst-case: one stray point sets it. The authors want an **average-case** number that grows smoothly as manifolds get easier to separate.

**Start from points.** Cover's 1965 theorem is the classic baseline. Place $P$ points in general position in $\mathbb{R}^N$ and give them random $\pm 1$ labels. The probability that some hyperplane through the origin separates them is

$$
p(N, P) = 2^{1-P} \sum_{k=0}^{N-1} \binom{P-1}{k} .
$$

As $N$ grows with $P/N$ fixed, this probability jumps from 1 to 0 at $P/N = 2$. So the **storage capacity** of random points is $\alpha = 2$: a layer of $N$ neurons can linearly store about ${2N}$ randomly labeled points.

**Tiny worked example.** Take $N = 2$. With $P = 3$ points, the sum is $\binom{2}{0} + \binom{2}{1} = 3$, so $p = 2^{-2} \cdot 3 = 0.75$: 6 of the 8 labelings are separable. With $P = 4 = 2N$, the sum is $\binom{3}{0} + \binom{3}{1} = 4$, so $p = 2^{-3} \cdot 4 = 0.5$: exactly half of the 16 labelings. That half-way point at $P = 2N$ is where the sharp threshold sits for large $N$.

![Cover's theorem: fraction of separable labelings against load P/N, collapsing at P/N = 2](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-2.webp)

**From points to manifolds.** Manifold capacity asks the same question for clouds instead of points: every point of manifold $i$ must land on the side its label $y_i$ says. The paper's simulated version (its Definition 2.1) makes "how many dimensions do I need?" explicit. For each $n \le N$, let $\Pi_n$ be a random projection from $\mathbb{R}^N$ to $\mathbb{R}^n$ and $y$ a random labeling in $\{\pm 1\}^P$. Define

$$
p_n = \Pr_{y,\,\Pi_n}\Big[\exists\, \theta \in \mathbb{R}^n : \; y_i \langle \theta, s \rangle \ge 0 \;\; \forall i \in [P],\; s \in \Pi_n M_i \Big], \qquad
\alpha_{\text{sim}} = \frac{P}{\sum_{n=1}^{N} (1 - p_n)} .
$$

Here $\theta$ is the readout direction and $s$ ranges over every point of the projected manifold. The denominator is a soft count of the dimensions where separation still fails, so it estimates the **critical dimension** you need. Capacity is then "manifolds per needed dimension".

Worked example: suppose $P = 10$ manifolds fail to separate for $n = 1, \dots, 4$ and always separate from $n = 5$ on. Then $\sum (1 - p_n) = 4$ and $\alpha_{\text{sim}} = 10/4 = 2.5$. Make the manifolds bulkier so that you need $n = 20$ dimensions, and capacity drops to ${10/19 \approx 0.53}$.

**The mean-field formula.** Simulating projections for every $n$ is expensive. Building on Chung, Lee and Sompolinsky (2018), the companion work of Chou et al. (2025) gives a mean-field capacity $\alpha_M$ that differs from $\alpha_{\text{sim}}$ by $O(1/N)$ and has a closed form:

$$
\alpha_M^{-1} = \frac{1}{P}\; \mathbb{E}_{\substack{y \sim \{\pm 1\}^P \\ t \sim \mathcal{N}(0, I_N)}} \Big[ \max_{s_i \in M_i} \big\lVert \operatorname{proj}_{\operatorname{cone}(\{y_i s_i\})}\, t \big\rVert_2^2 \Big] .
$$

Read it symbol by symbol. $t$ is a random Gaussian direction in the $N$-dimensional space. For each manifold you pick one point $s_i$ and flip it by its label, $y_i s_i$. The cone $\operatorname{cone}(\{y_i s_i\}) = \{\sum_i \lambda_i y_i s_i : \lambda_i \ge 0\}$ is everything you can reach by non-negative combinations of those signed points. The squared length of $t$'s projection onto that cone measures how much of a random direction the labeled manifolds "occupy". The more they occupy, the lower the capacity.

Sanity check (my own, not in the paper): let each manifold be a single point and let the points be orthonormal, say $e_1$ and $e_2$ in 2D with $P = 2$. The cone is a quadrant, and projecting a Gaussian onto a quadrant keeps each coordinate only when it has the right sign, which happens half the time. So $\mathbb{E}\lVert \operatorname{proj}\, t \rVert^2 = 2 \times \tfrac{1}{2} = 1$, giving $\alpha_M^{-1} = 1/2$ and $\alpha_M = 2$. Cover's number comes back out. Give each point some spread and the cone gets wider, the projection gets longer, and capacity falls below 2.

**When it fails.** Capacity is about **linear** readouts of a fixed layer and **random** labelings of the classes, not the task's actual labels. It also needs enough points per class to estimate the hull; with 50 images per class in 512 dimensions the estimate is a sample hull, not the true one.

### Technique 3: GLUE, turning one number into a geometry

**Problem.** A single capacity number tells you the clouds untangled, not **how**. Did they shrink? Flatten? Move apart?

**Mechanism.** For each draw of $(y, t)$, the maximizer in the formula above picks out one **anchor point** $s_i(y, t)$ per manifold. These act like support vectors for that random projection and labeling. Averaging over draws gives each manifold a center, and the leftover is the axis part:

$$
s_i^0 = \mathbb{E}_{y,t}\big[s_i(y,t)\big], \qquad s_i^1(y,t) = s_i(y,t) - s_i^0 .
$$

From these, the paper (following Chou et al., 2025) defines five effective measures:

- **Dimension** $D_M$: the degrees of freedom of within-class variation. Formally $D_M = \mathbb{E}_{y,t} \lVert \operatorname{proj}_{\operatorname{cone}(\{s_i^1\})}\, t \rVert_2^2$, close to $\mathbb{E}\, \tfrac{1}{P}\sum_i \langle s_i^1, t\rangle^2 / \lVert s_i^1 \rVert^2$, a Gaussian-width style count.
- **Radius** $R_M$: the noise-to-signal ratio, roughly the size of the axis part $\lVert s_i^1 \rVert$ relative to the size of the center $\lVert s_i^0 \rVert$.
- **Center alignment** $\rho^c_M = \frac{1}{P(P-1)} \sum_{i \ne j} \lvert \langle s_i^0, s_j^0 \rangle \rvert$: how much different classes' centers point the same way.
- **Axis alignment** $\rho^a_M$: the same average of $\lvert\langle s_i^1, s_j^1\rangle\rvert$ for axis parts.
- **Center-axis alignment** $\psi_M$: the same average of $\lvert\langle s_i^0, s_j^1\rangle\rvert$, how much one class's variation points along another class's center.

The payoff is an approximate formula linking the first two to capacity:

$$
\alpha_M \approx \frac{1 + R_M^{-2}}{D_M} .
$$

**Worked example.** Take manifolds with $R_M = 1$ and $D_M = 4$: $\alpha_M \approx (1 + 1)/4 = 0.5$, so a layer of 512 neurons packs about 256 such manifolds. Halve the radius to $R_M = 0.5$: $R_M^{-2} = 4$, so $\alpha_M \approx 5/4 = 1.25$, a 2.5 times jump. Alternatively keep $R_M = 1$ and compress to $D_M = 2$: $\alpha_M \approx 1$. Both routes raise capacity, but they are different geometric moves. Note too that very different $(R_M, D_M)$ pairs can share one capacity: $(0.5, 10)$ and $(1, 4)$ both give $0.5$.

![Iso-capacity curves in the radius-dimension plane: two different geometries with the same capacity](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-3.webp)

The plot above is the key mental model for the rest of the paper. Capacity is a contour map over geometry. A network climbing toward higher capacity can go "left" (shrink radius), "down" (compress dimension), or trade one against the other along a contour. The three alignment terms sit outside this simple formula; the paper's Figure 3c notes that center-axis alignment in particular has a more complex relationship with capacity.

**When it fails.** The formula is an approximation derived for the mean-field limit. The paper validates that each effective measure tracks its ground-truth counterpart on synthetic Gaussian and spherical manifolds (its Appendix B.5), but real activations are not isotropic spheres, so read the measures as descriptors, not exact physical sizes.

### Dialing the regime: the inverse scale factor

To have ground truth for "how rich", every experiment uses the Chizat et al. knob. The network output is scaled, and its inverse $\bar\eta$ (the normalized effective learning rate) is varied. A larger $\bar\eta$ means hidden layers learn faster relative to the readout, so training is richer.

## Experiments and results

### Does capacity track richness?

![Figure 4 from Chou et al. (2025): capacity, test accuracy, weight change, NTK-label and representation-label alignment over epochs, varying (a) inverse scale factor and (b) input dimension](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-fig4.webp)

The 2-layer testbed uses $N = 300$ hidden ReLU units, inputs of dimension $d = 200$, and $P = 20$ synthetic class manifolds (spheres of chosen radius and intrinsic dimension plus small noise), trained with squared loss over 40 seeds. In row (a), the inverse scale factor runs from ${2^0}$ to ${2^4}$. The capacity curves fan out in the same order as the ground-truth richness, and the authors report that capacity separates the settings better than the conventional measures in the same panel. VGG-11 and ResNet-18 trained on CIFAR-10 show the same ordering (Figure 3b and the appendix).

Row (b) is the more interesting one. Here the scale is fixed and the **input** manifolds are made worse by raising their dimension. Capacity at epoch zero correctly ranks the initializations from "wealthy" to "poor". The paper states that representation-label alignment gets this ordering wrong. That is the second contribution: a change-based meter would call a network that started with excellent features "lazy", when it simply had little left to learn.

### The theorem: one gradient step

For the 2-layer model $f(x) = \frac{1}{\sqrt{N}}\, a^\top \sigma(W^\top x)$, with input $x \in \mathbb{R}^d$, hidden weights $W$, a fixed random readout $a \in \mathbb{R}^N$ and activation $\sigma$, the authors extend Ba et al. (2022) from regression to classification. In a teacher-student setup with a hidden signal direction $\beta^*$, the first gradient step is approximately a rank-1 update that tilts $W$ toward $\beta^*$, by an amount set by the learning rate $\eta$. In the proportional limit ($P_{\text{train}}, d, N \to \infty$ at fixed ratios $\psi_1 = N/d$ and $\psi_2 = P_{\text{train}}/d$), Theorem 3.1 says:

- capacity converges to a deterministic $\alpha(\eta, \psi_1, \psi_2)$ that is **strictly increasing** in $\eta$, and
- test accuracy converges to $h_{\psi_1,\psi_2}\big(\alpha(\eta, \psi_1, \psi_2)\big)$ for an increasing, invertible $h$.

So in this model, more feature learning means more capacity, and capacity and accuracy are one-to-one. The authors note the proof required new margin analysis of the Gaussian-equivalent model, because classification is harder to handle than regression here.

### Strategies and stages

![Figure 5 from Chou et al. (2025): (a, b) capacity contours over radius and dimension with training trajectories; (c) normalized geometry dynamics of VGG-11 on CIFAR-10, split into four stages](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-fig5.webp)

Panels (a) and (b) plot training trajectories on exactly the contour map from the iso-capacity sketch earlier. Two distinct **strategies** appear:

- From lazy toward moderately rich, the network shrinks **both** radius and dimension.
- In an even richer regime, it **sacrifices radius** (the clouds get relatively bigger) to compress dimension further. The trajectory bends back to the right while still moving down to higher capacity.

Initialization changes the strategy too. With the wealthiest inputs the network mostly compresses radius; with poorer inputs and rich training it again trades radius for dimension.

Panel (c) is the result I find most useful in practice. VGG-11's training and test accuracy saturate early, yet the geometry keeps moving through at least four stages.

![Four geometric stages of VGG-11 training under an early-saturating accuracy curve](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-4.webp)

| Stage | What the geometry does |
| --- | --- |
| Clustering | Manifolds compress (radius and dimension fall) |
| Structuring | Alignment between manifolds increases |
| Separating | Alignment decreases, pushing manifolds apart |
| Stabilizing | Center alignment keeps falling |

The accuracy curve would tell you training was "done" during the first stage. The geometry says the representation is still reorganizing for a long time after.

### Application 1: inductive biases in RNNs

Using neurogym tasks (perceptual decision making, delayed match-to-sample and others), the authors train 300-unit ReLU RNNs for 10,000 SGD iterations, initializing the recurrent matrix at different ranks via SVD, following Liu et al. (2024). Prior work found, from weight changes, that low-rank initialization trains "richer". Capacity agrees, but adds two facts:

1. All ranks end at **about the same final capacity**. The richer-looking low-rank nets simply **started lower**. They are "poorer-richer"; high-rank nets are "wealthier-lazier".
2. Despite equal capacity, the final geometry differs: low-rank initialization ends with **larger radius and smaller dimension**, high-rank with the opposite. That is the two marked points on one contour in the iso-capacity sketch.

### Application 2: out-of-distribution transfer

![Figure 7 from Chou et al. (2025): (a) CIFAR-10, CIFAR-10C and CIFAR-100 examples; (b) accuracy and capacity against inverse scale factor across lazy, rich and ultra-rich regimes; (c) geometry per dataset](/imgs/blogs/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g-fig7.webp)

VGG-11 models are trained on CIFAR-10 across the scale range. Their last layer is then probed linearly on CIFAR-100 (new labels, the OOD task) and evaluated on CIFAR-10C (corrupted images, a domain-adaptation task). In-distribution and CIFAR-10C accuracy keep rising with richness. CIFAR-100 probe accuracy rises into the rich regime, near $\bar\eta \approx 0.1$, then **drops sharply** in the ultra-rich regime near $\bar\eta \approx 1.0$.

The geometry of the CIFAR-100 manifolds explains the drop in capacity: their **radius expands** and **center-axis alignment rises**. In other words, the new classes' within-class variation starts pointing along other classes' centers. ResNet-18 fails differently: there it is a rise in **dimension** (the paper's Figure 17).

**What might not transfer.** Every deep-net result is at the **last pre-readout layer** of small CIFAR models trained with squared loss and the Chizat output scaling. Production models use cross-entropy, normalization layers and no explicit output scaling, so the "inverse scale factor" knob has no direct analogue. The OOD probe is one dataset pair.

## Critique

**What is strong.** The framing is the right one for interpretability: measure the thing a downstream linear reader cares about, on activations, in a way that has a theorem behind it in at least one setting. The wealthy versus poor distinction is a real conceptual fix; change-based measures genuinely conflate "had nothing to learn" with "refused to learn". And the R-D contour view is a compact way to compare learning trajectories that would otherwise be a pile of curves.

**What is weak.**

- The theorem covers a **single gradient step**, as in Ba et al., because the Gaussian-equivalence argument may not hold beyond it. Everything multi-step is empirical.
- "Capacity is better than conventional measures" is shown largely by eye on curve panels. A quantitative score (say, rank correlation with $\bar\eta$ across seeds, per measure) would make the claim checkable.
- The stage boundaries in Figure 5c come from a min-max normalized heatmap. Normalizing each row to $[0, 1]$ makes small wiggles look like phase changes; the absolute magnitudes are not shown in the main text.
- The OOD analysis is correlational. Nobody intervenes on radius or center-axis alignment to see if CIFAR-100 accuracy recovers.

**Missing ablations.** Layer-wise analysis (do the stages appear in earlier layers too, and in what order?), cross-entropy training, and a transformer, which the authors themselves list as future work.

**What would change my mind.** If, on a model trained with cross-entropy and no output scaling, capacity at the last layer failed to separate checkpoints that differ sharply in linear-probe transfer, I would treat capacity as a property of the Chizat setup rather than of feature learning in general. Conversely, a regularizer that directly penalizes center-axis alignment and rescues ultra-rich OOD accuracy would turn the correlational story into a causal one.

## What I would build with this

These are my extrapolations, not claims from the paper.

- **A training dashboard.** Track $\alpha_M$, $R_M$, $D_M$ and the alignments on held-out data each epoch. If accuracy has plateaued but geometry is still in its separating stage, keep training; if radius and center-axis alignment start climbing late, suspect over-specialization before your transfer evals catch it.
- **Concept manifolds in language models.** Treat each concept or entity type as a manifold over contexts and measure capacity per layer. This complements the direction-based view in our post on [what arranges features in activation space](/blog/paper-reading/ai-interpretability/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in): a single direction is a point summary, while radius and dimension describe the cloud around it.

## References

- Chou, C.-N., Le, H., Wang, Y., and Chung, S. (2025). *Feature Learning beyond the Lazy-Rich Dichotomy: Insights from Representational Geometry.* ICML 2025 (spotlight). [arXiv:2503.18114](https://arxiv.org/abs/2503.18114) · [ICML poster page](https://icml.cc/virtual/2025/poster/44480)
- Code: [github.com/chung-neuroai-lab/feature-learning-geometry](https://github.com/chung-neuroai-lab/feature-learning-geometry)
- Chung, S., Lee, D. D., and Sompolinsky, H. (2018). Classification and geometry of general perceptual manifolds. *Physical Review X.*
- Chizat, L., Oyallon, E., and Bach, F. (2019). On lazy training in differentiable programming. NeurIPS.
- Ba, J. et al. (2022). High-dimensional asymptotics of feature learning: How one gradient step improves the representation. NeurIPS.
- Cover, T. (1965). Geometrical and statistical properties of systems of linear inequalities with applications in pattern recognition.
- On this site: [What is superposition](/blog/machine-learning/ai-interpretability/what-is-superposition), [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [what arranges features in activation space](/blog/paper-reading/ai-interpretability/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in).
