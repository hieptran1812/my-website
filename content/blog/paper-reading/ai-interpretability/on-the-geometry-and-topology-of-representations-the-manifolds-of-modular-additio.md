---
title: "Clock or Pizza? The Manifolds of Modular Addition Say It Was One Algorithm All Along"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Why transformers with uniform and trainable attention, once said to learn two different circuits for modular addition, actually build the same disc-shaped representation, and how a rank argument, a phase distribution and Betti numbers prove it across hundreds of trained networks."
tags: ["paper-reading", "interpretability", "mechanistic-interpretability", "modular-addition", "representation-manifolds", "topological-data-analysis", "universality", "feature-geometry", "persistent-homology", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "On the Geometry and Topology of Representations: the Manifolds of Modular Addition"
  authors: "Gabriela Moisescu-Pareja, Gavin McCracken, Harley Wiltzer, Vincent Létourneau, Colin Daniels, Doina Precup, Jonathan Love"
  venue: "ICLR 2026 (preprint: arXiv 2512.25060)"
  url: "https://arxiv.org/abs/2512.25060"
---

> [!tldr]
> - **Claim.** The "Clock" and "Pizza" circuits for modular addition, reported in 2023 as two disjoint algorithms learned by transformers with trainable versus uniform attention, are the same algorithm. Both architectures build first-layer representations with the same geometry (a 2D "vector addition disc") and the same topology.
> - **Why it matters.** Clock versus Pizza was the standard counter-example to *universality*, the hope that similar networks trained on similar data learn similar circuits.
> - **The engine.** A short theorem: if every first-layer neuron is a sum of one sinusoid in $a$ and one in $b$, the only freedom left is the pair of phases. Equal phases force a rank-2 disc; independent phases force a rank-4 torus. The Clock representation cannot appear under these assumptions.
> - **The evidence.** PCA on first-layer neuron clusters (over 99% of variance in two components for MLP-Add, Pizza and Clock), a "phase alignment distribution" over 703 trained models per architecture compared with MMD, and Betti numbers from persistent homology over 100 seeds per depth.
> - **Where it is soft.** "Nearly the same" is a judgment call: every MMD comparison is significant, and trainable attention shows measurably more off-diagonal spread.

Interpretability has a quiet existential worry. If two networks trained on the same data can learn different algorithms, a circuit you reverse-engineer in one model tells you nothing about the next. In 2023, Zhong et al. seemed to show exactly that, on the cleanest task anyone studies: modular addition, $(a + b) \bmod n$.

They trained transformers that differed only in their attention. Trainable attention, they argued, learned the **Clock** circuit that Nanda et al. had found while studying grokking. Uniform (constant) attention learned a different circuit they called the **Pizza**. Two architectures, one dataset, two algorithms.

This paper says that story is an artifact of looking at single neurons. Study each *group* of neurons as one geometric object, a **representation manifold**, and the Clock and Pizza networks build the same shape.

## 1. The two pictures that started the fight

Every network here embeds each input number $a \in \mathbb{Z}_n$ as a point on a circle. For a "frequency" $f$ (an integer the network picks, several per network), the embedding of $a$ is the point at angle $\theta_a = 2\pi f a / n$:

$$
E_a = \big[\cos\theta_a,\ \sin\theta_a\big], \qquad E_b = \big[\cos\theta_b,\ \sin\theta_b\big].
$$

Here $n$ is the modulus (the paper uses $n = 59$), $a$ and $b$ are the two inputs, and $E_a, E_b$ are 2D slices of the learned 128-dimensional embedding vectors. The two circuits differ in what happens after attention mixes $E_a$ and $E_b$ into a combined vector $E_{ab}$:

- **Clock (angle sum).** $E_{ab} = [\cos(\theta_a + \theta_b), \sin(\theta_a + \theta_b)]$. The result lands back *on* the circle, at the angle of the answer. Getting there needs a multiplication of embedding components, a second-order interaction.
- **Pizza (vector sum).** $E_{ab} = E_a + E_b$. Purely linear. The result lands *inside* a disc of radius 2.

The figure below runs both on a tiny instance: $n = 8$, $f = 1$, $a = 1$, $b = 2$, so $\theta_a = 45^\circ$ and $\theta_b = 90^\circ$.

![Clock versus Pizza on n = 8: angle sum lands on the circle, vector sum inside a disc](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-1.webp)

The Clock answer is the point at ${135^\circ}$, which is exactly the angle of $a + b = 3$ (three steps of ${45^\circ}$). The Pizza answer is $(0.707, 1.707)$. That vector points at ${67.5^\circ}$, half the angle sum, and has length ${1.85}$.

A small identity, my own unpacking rather than the paper's, explains why the Pizza is not a broken Clock:

$$
E_a + E_b = 2\cos\!\Big(\frac{\theta_a - \theta_b}{2}\Big)\Big[\cos\frac{\theta_a + \theta_b}{2},\ \sin\frac{\theta_a + \theta_b}{2}\Big].
$$

The **direction** carries the sum $a + b$ (as a half-angle). The **length** carries the difference $a - b$. Plug in our numbers: ${2\cos(-22.5^\circ) = 1.85}$, matching the figure. Keep this in mind, because the paper later finds that the difference $a - b$ leaks into every Pizza-like network's activations. That leak is the length term above.

## 2. Setup: four architectures, one task

All models share one learnable embedding matrix that maps $a$ and $b$ to vectors $E_a, E_b \in \mathbb{R}^{128}$. They differ only in what sits between the embeddings and the first MLP layer.

| Architecture | What it does with $E_a, E_b$ | Prior claim | Learning rate / weight decay |
| --- | --- | --- | --- |
| MLP-Add | feeds $E_a + E_b$ into an MLP | (baseline: vector addition) | 0.0005 / 0.0001 |
| MLP-Concat | feeds $E_a \oplus E_b \in \mathbb{R}^{256}$ into an MLP | (baseline: torus) | 0.0005 / 0.0001 |
| Attention 0.0 | constant attention, then MLP | Pizza | 0.00025 / 0.000001 |
| Attention 1.0 | trainable softmax attention, then MLP | Clock | 0.00075 / 0.000025 |

The names "Attention 0.0" and "1.0" come from Zhong et al.'s interpolation parameter. Every model uses 1,024 neurons per layer, Adam, batch size 59 and a 90/10 split. The Clock and Pizza checkpoints in the headline PCA figure come directly from Zhong et al.'s GitHub, not a reimplementation.

The two MLPs are controls. MLP-Add literally performs vector addition, so it should produce a Pizza. MLP-Concat keeps $a$ and $b$ in separate coordinates, so it should produce something with more room: a torus.

## 3. Technique 1: a neuron is a sum of two waves, and only the phases are free

**The problem.** A first-layer neuron is a function on a ${59 \times 59}$ grid of inputs. Studying 1,024 of them one at a time invites the per-neuron storytelling that produced two competing interpretations.

**The analogy.** Think of each neuron as two tuning forks, one listening to $a$ and one to $b$, both tuned to the same pitch $f$. The only thing a neuron gets to choose is *when* each fork starts its swing: its phase.

**The mechanism.** Prior work (McCracken et al., 2025) found that first-layer neurons in all these architectures are well fit by a **simple neuron**:

$$
N(a, b) = \cos\!\Big(\frac{2\pi f a}{n} + \phi_L\Big) + \cos\!\Big(\frac{2\pi f b}{n} + \phi_R\Big).
$$

Here $N(a,b)$ is the neuron's pre-activation on input pair $(a,b)$, $f$ is its frequency, and $\phi_L, \phi_R \in [0, 2\pi)$ are the phase shifts on the left input $a$ and right input $b$. The paper treats the empirical fit as given (its "Empirical Fact 3.2") and builds on it. Deeper layers need degree-2 terms, which is why the theory below is about layer 1.

**Grouping.** The paper never analyzes a neuron alone. For each neuron it builds the $n \times n$ matrix of pre-activations, takes a 2D discrete Fourier transform, and reads off the neuron's key frequency $f$. All neurons sharing a key frequency form a **cluster**. Flattening each neuron's matrix into a column of length $n^2$ and stacking the columns gives an $n^2 \times m$ matrix $X$, one row per input pair and one column per neuron. That matrix, viewed as $n^2$ points in $\mathbb{R}^m$, is the representation manifold $\mathcal{M}^{\text{pre}}_{1,f}$.

Inputs are also **remapped** by the modular inverse $d = (f / \gcd(f,n))^{-1} \bmod (n / \gcd(f,n))$, so every cluster is drawn as if it had frequency 1 and plots across frequencies compare directly.

**When it fails.** Everything rests on the simple neuron fit; some Attention 1.0 neurons break it slightly (see the critique).

## 4. Technique 2: the phase distribution decides disc or torus (Theorem 4.1)

**The problem.** Given a cluster of simple neurons, what shape do its $n^2$ points make? If the answer depends only on the phases, then comparing architectures reduces to comparing phase statistics.

**The analogy.** Microphones recording two instruments. If every microphone hears both with the *same* delay, all recordings mix one combined signal and its quadrature twin: two dimensions. Independent delays span both instruments separately: four.

**The math.** Expand one entry of $X$ with $\cos(x + y) = \cos x \cos y - \sin x \sin y$:

$$
X_{(a,b),i} = \cos\theta_a \cos\phi^L_i - \sin\theta_a \sin\phi^L_i + \cos\theta_b \cos\phi^R_i - \sin\theta_b \sin\phi^R_i.
$$

The subscript $i$ indexes the $m \geq 2$ neurons in the cluster. The left half of every term depends only on the input pair, the right half only on the neuron. So $X$ factors as $X = VW$, an "inputs" matrix $V$ times a "neurons" matrix $W$. Two cases:

- **Perfect phase correlation** ($\phi^L_i = \phi^R_i = \phi_i$ for every neuron). The terms pair up and $X = V^{\text{disc}} W$ with rows $V^{\text{disc}}_{(a,b)} = (\cos\theta_a + \cos\theta_b,\ \sin\theta_a + \sin\theta_b)$ and columns $W_{:,i} = (\cos\phi_i, -\sin\phi_i)$. Rank 2.
- **Phase independence** (anything else). $X = V^{\text{torus}} W$ with $V^{\text{torus}}_{(a,b)} = (\cos\theta_a, \sin\theta_a, \cos\theta_b, \sin\theta_b)$ and a 4-row $W$. Rank 4.

The theorem says these ranks hold *almost surely*, under two assumptions: $\phi^L$ and $\phi^R$ are identically distributed (the commutativity of addition suggests they should be), and the phase distribution is continuous rather than sitting on a few discrete values.

Look at $V^{\text{disc}}$ again. Its rows are exactly $E_a + E_b$. **The disc is the Pizza.** And the disc is a linear projection of the torus, $(x_1, x_2, x_3, x_4) \mapsto (x_1 + x_3, x_2 + x_4)$. So both possible first-layer shapes belong to one family.

**Worked micro-example.** Take $n = 8$, $a = 1$, $b = 2$, and two aligned neurons with $\phi_1 = 0^\circ$ and $\phi_2 = 90^\circ$. The input row is $V^{\text{disc}}_{(1,2)} = (0.707, 1.707)$. The neuron columns are $(1, 0)$ and $(0, -1)$. So the two pre-activations are ${0.707}$ and $-1.707$. Check neuron 2 directly: $\cos(45^\circ + 90^\circ) + \cos(90^\circ + 90^\circ) = -0.707 - 1 = -1.707$. However many aligned neurons you add, every row of $X$ is a mix of the same two numbers.

**The punchline (Remark 4.2).** Under these hypotheses, the Clock representation $[\cos(\theta_a + \theta_b), \sin(\theta_a + \theta_b)]$ *cannot occur* in the first-layer pre-activations. A sum of a wave in $a$ and a wave in $b$ never produces a wave in $a + b$. So if Attention 1.0 networks satisfy the hypotheses, they are not Clocks at layer 1, whatever their attention does.

**The test this predicts.** Run PCA on a cluster. A disc puts essentially all variance in two components. A torus spreads it evenly over four.

![Predicted PCA spectrum: two components for a disc, four for a torus](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-2.webp)

That is what the paper finds. For MLP-Add, Pizza and Clock, the first two principal components explain more than 99% of the variance. For MLP-Concat, each of the first four explains about 25%. Here are the authors' own PCA projections:

![Figure 2 from Moisescu-Pareja et al. (2026): first-layer PCA for MLP-Add, Pizza, Clock and MLP-Concat](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-fig2.webp)

The Clock panel, from Zhong et al.'s own checkpoint, is a filled disc indistinguishable from the Pizza panel: the paper's most striking image.

**When it fails.** The dichotomy is measure-theoretic: any imperfect phase correlation lands in the rank-4 case "almost surely," so strictly every noisy network is a torus. The PCA shows two of the four directions carry under 1% of the variance. Deciding which shape a real network is closer to needs a statistic, which is Technique 3.

### The diagonal and the leak of $a - b$

Section 1 predicted that a Pizza-style representation leaks the difference $a - b$ through its length. The paper sees this directly. For each neuron it draws the $n \times n$ post-ReLU activation map, then sums the maps over the whole cluster:

![Figure 3 from Moisescu-Pareja et al. (2026): summed post-ReLU activations per cluster](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-fig3.webp)

In MLP-Add, Attention 0.0 and Attention 1.0, activation concentrates on the diagonal $a = b$ and falls off smoothly with distance from it. MLP-Concat activates almost evenly. Zhong et al. had called this diagonal dependence the defining signature of the Pizza. Here it shows up in the Clock network too.

The link to PCA: in the disc, inputs with $a \approx b$ sit at the rim (length near 2) and inputs half a turn apart sit near the center. Activation strength and distance from the PCA origin are the same quantity, which is why disc networks reach an annulus, not a clean circle, at the logits.

## 5. Technique 3: the phase alignment distribution, measured at scale

**The problem.** A PCA plot of one cluster from one seed is an anecdote. To claim two architectures learn the *same* thing you need a distribution over many seeds and a distance between distributions.

**The analogy.** Instead of photographing one tree, survey a forest. Record where each tree's tallest branch points, then compare the histograms of two forests.

**The mechanism.** The **Phase Alignment Distribution (PAD)** of an architecture is a distribution over $\mathbb{Z}_n \times \mathbb{Z}_n$. To draw one sample:

1. Pick a random seed and train the network.
2. Pick one neuron from it uniformly at random.
3. Return the input pair $(a, b)$ at which that neuron is most active.

Why the argmax? A simple neuron peaks at $\theta_a = -\phi_L$ and $\theta_b = -\phi_R$, so the peak location *is* the phase pair, read out without fitting sinusoids to noisy activations. Aligned phases put the peak on the diagonal. A second estimator, the activation's center of mass, gives similar PADs.

![Aligned phases peak on the diagonal; independent phases peak a torus distance of 3 away](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-3.webp)

On the left, both phases are 0, so the peak value 2.0 sits at $(0, 0)$. On the right, $\phi_R = 135^\circ$ shifts the $b$-wave by three steps, so the peak moves to $b = 5$.

**Torus distance.** To summarize how far a peak sits from the diagonal, the paper uses the discrete graph distance on the torus from $(a, b)$ to the line $a = b$. My reading of that definition, for a grid where each step changes one coordinate, is

$$
d_{\mathbb{T}}(a, b) = \min\big(|a - b|,\ n - |a - b|\big),
$$

where the $\min$ accounts for wrap-around. For the right-hand grid, $d_{\mathbb{T}}(0, 5) = \min(5, 3) = 3$. With $n = 59$ the largest possible value is 29.

**Comparing distributions with MMD.** The paper compares PADs with the **maximum mean discrepancy**. For two distributions $P$ and $Q$ and a kernel $k$,

$$
\mathrm{MMD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[k(x, x')] + \mathbb{E}_{y, y' \sim Q}[k(y, y')] - 2\,\mathbb{E}_{x \sim P,\, y \sim Q}[k(x, y)].
$$

Here $k(x, y) = \exp(-\lVert x - y \rVert^2 / 2\sigma^2)$ is a Gaussian kernel with bandwidth $\sigma$ from the pooled median heuristic. MMD asks whether points from $P$ resemble each other more than they resemble points from $Q$; it is zero only when $P = Q$. A permutation test supplies significance.

![Figure 5 from Moisescu-Pareja et al. (2026): where neurons peak, over 703 models per architecture](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-fig5.webp)

MLP-Add, Attention 0.0 and Attention 1.0 all pile up on the diagonal. MLP-Concat spreads over the whole torus. The MMD numbers make it quantitative.

| Comparison (703 models each) | MMD, peak location | MMD, center of mass |
| --- | --- | --- |
| Attention 0.0 vs Attention 1.0 | 0.0338 | 0.0210 |
| MLP-Add vs Attention 0.0 | 0.0968 | 0.0583 |
| MLP-Add vs Attention 1.0 | 0.1239 | 0.0689 |
| Attention 1.0 vs MLP-Concat | 0.1723 | 0.1947 |
| Attention 0.0 vs MLP-Concat | 0.1987 | 0.2126 |
| MLP-Add vs MLP-Concat | 0.2889 | 0.2614 |

(Appendix Table 1: 20,000 samples per distribution, 50,000 permutations; every p-value is below 0.01.)

The ordering is the result: Pizza and Clock are the closest pair, MLP-Add a step further, MLP-Concat far from everything. On the torus-distance histograms the gap widens (Appendix Table 2): Attention 0.0 vs 1.0 scores 0.0705, MLP-Add vs Attention 0.0 scores 0.3032, and MLP-Add vs MLP-Concat 0.9508. MLP-Add neurons sit exactly on the diagonal, with an average torus distance of 0.00.

**Old metrics, same verdict.** The appendix recomputes Zhong et al.'s gradient symmetricity and distance irrelevance over all 205,379 input-output triples rather than 100 sampled ones. MLP-Add and MLP-Concat land at opposite extremes, suggesting the metrics just detect whether $\phi_L \neq \phi_R$. Neither separates Attention 0.0 from 1.0, the job they were designed for.

**When it fails.** Argmax is a crude summary. A neuron with two nearly equal peaks flips between them under noise, and the PAD only analyzes one-hidden-layer networks, where the simple neuron model is validated.

## 6. Technique 4: Betti numbers across depth

**The problem.** Deeper layers carry degree-2 terms, so no closed form exists. We still want to know whether two architectures pass through the same *kinds* of shapes.

**The analogy.** Topology ignores stretching and bending and keeps only what a rubber-sheet deformation cannot change: how many pieces, how many loops, how many enclosed hollows.

**The mechanism.** The $k$-th **Betti number** $\beta_k$ counts $k$-dimensional holes: $\beta_0$ counts connected pieces, $\beta_1$ loops, $\beta_2$ enclosed voids. The three shapes that matter here:

![Betti numbers of a disc, a circle and a torus](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-4.webp)

A disc has $(\beta_0, \beta_1, \beta_2) = (1, 0, 0)$. A circle has $(1, 1, 0)$. A 2-torus has $(1, 2, 1)$: two independent loops (around the tube and through the hole) and one enclosed hollow.

The paper estimates these with **persistent homology** (Ripser) on 3,481 points, one per input pair, with a $k$-nearest-neighbor parameter of 250. It grows balls around the points and keeps the holes that survive across many scales.

**Why a circle is the destination.** Appendix H frames the whole task as a map from a torus to a circle. Embed the pair $(a, b)$ as $(x_1, x_2, x_3, x_4) = (\cos u, \sin u, \cos v, \sin v)$ with $u = 2\pi a / n$ and $v = 2\pi b / n$. Modular addition is then

$$
(x_1, x_2, x_3, x_4) \mapsto (x_1 x_3 - x_2 x_4,\ x_1 x_4 + x_2 x_3) = \big(\cos(u + v),\ \sin(u + v)\big),
$$

which is complex multiplication of two unit numbers. The hypothesis is that every architecture computes this same map. They only differ in how they factor it through intermediate layers.

![Figure 4 from Moisescu-Pareja et al. (2026): factorizations of the torus-to-circle map](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-fig4.webp)

**What they find.** Across 100 seeds each for 1-, 2- and 3-layer models:

![Figure 6 from Moisescu-Pareja et al. (2026): Betti number distributions across layers and depths](/imgs/blogs/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio-fig6.webp)

At layer 1, MLP-Add and both attention variants mostly yield discs; MLP-Concat yields tori. From layer 2 on, the disc architectures become a circle (the answer's topology) or stay a disc for another layer. MLP-Concat jumps straight to a circle, because the torus already has the loops it needs. Attention 0.0 and 1.0 trace nearly identical flows, trainable attention with fewer transient discs.

The authors flag one caveat themselves: some logits register as discs, and every such case they checked by hand was persistent homology failing to detect a loop of small radius.

## 7. Results at a glance

| Question | Evidence | Verdict |
| --- | --- | --- |
| Do Pizza and Clock build different layer-1 shapes? | PCA: top 2 components hold over 99% of variance in both; same filled disc | No, both are vector addition discs |
| Is that a fluke of one checkpoint? | PAD over 703 models per architecture; MMD 0.0338 / 0.0210 between them | No, they are the closest pair of all four |
| Can the Clock appear at layer 1? | Theorem 4.1 plus the near-diagonal PADs | Not under the simple neuron model |
| Do deeper layers diverge? | Betti flows over 100 seeds per depth | Same disc-to-circle route for both attention variants |

**What is load-bearing and might not transfer.** Everything runs at $n = 59$, one task, 1,024-neuron layers. The theorem rests on the simple neuron model, an empirical fit from the same group on these architectures, and the PAD covers only one-hidden-layer networks. The transferable idea is the recipe: find the degrees of freedom in a representation's closed form, then estimate their distribution across seeds. Natural-language tasks rarely hand you that closed form.

## 8. Critique

**What is strong.** Clusters as manifolds is the right level of description. One checkpoint from each side of the debate, from the original authors, already makes the point visually. The theorem is one angle-sum identity plus a rank argument, and it explains *why* the Clock cannot show up rather than just failing to find it. Scale is respectable for a toy: 703 models per architecture, 100 seeds per depth.

**What is weak.**

- **"Nearly the same" is not "the same."** Every MMD comparison, including Attention 0.0 vs 1.0, has p-values near zero. On torus distance the paper's own table labels that gap a "moderate difference." Trainable attention neurons do sit further off the diagonal on average. The honest reading is "same family, measurably different spread," which is what the section title's italicized *nearly* concedes.
- **Internal inconsistencies.** The Figure 5 caption gives Attention 0.0 vs 1.0 MMD values of 0.0237 and 0.0181, while Appendix Table 1, which claims to report the same comparison, gives 0.0338 and 0.0210. The main text also cites "Table 2" for the PAD distances when Table 2 is the torus-distance comparison. Neither changes the ordering, but both should be fixed.
- **The Clock-like residue is in the appendix.** Some Attention 1.0 neurons carry a second-order $\cos(f(a + b - c)/n)$ term, visible as off-diagonal patches in Figure 3. The authors call attention a "weak nonlinearity." Plausible, but it means trainable attention does a little of what the Clock story said, in a minority of neurons.
- **The almost-sure dichotomy blurs in practice.** The theorem gives two clean cases, but real phases are never perfectly correlated, so strictly every network is in the torus case. The paper uses variance shares and PAD concentration as the real criterion, without a stated threshold for "disc enough."

**Missing ablation.** Sweep the attention parameter from 0.0 to 1.0 and plot PAD spread against it, and repeat at a composite modulus to rule out a prime-specific result.

**What would change my mind.** If a sweep of attention strength showed PAD off-diagonal spread jumping discontinuously at some value, with first-layer PCA on the far side spreading into three or four comparable components, I would believe there really are two regimes rather than one family. Equally, if a non-trivial fraction of trained Attention 1.0 seeds had layer-1 clusters best fit by angle-sum features rather than simple neurons, Remark 4.2 would stop mattering in practice.

**Where this sits.** The closing question, whether networks recover "a universal manifold, or linear projections of it," connects to the [Platonic representation hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis). It contrasts with evidence that [token embeddings violate the manifold hypothesis](/blog/paper-reading/ai-interpretability/token-embeddings-violate-the-manifold-hypothesis): with known task structure, these representations are low-dimensional manifolds in closed form. And it shares the shift, visible in [belief-state geometry in activation space](/blog/paper-reading/ai-interpretability/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in), from single features to the shape of a population.

## References

- Moisescu-Pareja, G., McCracken, G., Wiltzer, H., Létourneau, V., Daniels, C., Precup, D., and Love, J. *On the Geometry and Topology of Representations: the Manifolds of Modular Addition.* ICLR 2026. [arXiv:2512.25060](https://arxiv.org/abs/2512.25060). ICLR page: [iclr.cc/virtual/2026/poster/10011700](https://iclr.cc/virtual/2026/poster/10011700).
- Zhong, Z., Liu, Z., Tegmark, M., and Andreas, J. *The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks.* NeurIPS 2023. [arXiv:2306.17844](https://arxiv.org/abs/2306.17844).
- Nanda, N., Chan, L., Lieberum, T., Smith, J., and Steinhardt, J. *Progress Measures for Grokking via Mechanistic Interpretability.* ICLR 2023. [arXiv:2301.05217](https://arxiv.org/abs/2301.05217).
- McCracken, G., Moisescu-Pareja, G., Létourneau, V., Precup, D., and Love, J. *Uncovering a Universal Abstract Algorithm for Modular Addition in Neural Networks.* 2025. [arXiv:2505.18266](https://arxiv.org/abs/2505.18266).
- Gretton, A., Borgwardt, K., Rasch, M., Schölkopf, B., and Smola, A. *A Kernel Two-Sample Test.* JMLR 2012.
- Related on this site: [What is superposition?](/blog/machine-learning/ai-interpretability/what-is-superposition).
