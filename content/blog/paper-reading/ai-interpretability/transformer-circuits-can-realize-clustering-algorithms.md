---
title: "Transformer Circuits Can Realize Clustering Algorithms: Lloyd's k-Means as Attention Weights"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How hand-set attention and residual connections run one exact k-means step per layer, what the exactness depends on, and what happens when the weights are learned."
tags: ["paper-reading", "mechanistic-interpretability", "transformer-circuits", "clustering", "k-means", "in-context-algorithms", "attention", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Transformer Circuits Can Realize Clustering Algorithms"
  authors: "Kenneth L. Clarkson, Lior Horesh, Takuya Ito, Charlotte Park, Parikshit Ram"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/clarkson26a.html"
---

> [!tldr]
> - **Claim.** With hand-chosen weights, one encoder-decoder attention layer performs exactly one iteration of Lloyd's k-means algorithm, and stacking ${T}$ layers performs ${T}$ iterations. No feed-forward block is needed if attention scores are squared distances.
> - **Mechanism.** Cross-attention from points to centres picks the nearest centre. Cross-attention from centres to points averages the members. Self-attention plus the residual connection erases the previous answer.
> - **Surprise.** Train the same skeleton on Gaussian mixtures and it reaches a lower k-means objective than Lloyd's, using weights that do not look like the hand-built ones.
> - **Catch.** "Exact" needs an infinitely sharp softmax. In my reading it also needs no ties and no empty clusters, two conditions the theorem does not state.

A transformer is usually trained as a statistical sequence model. So it is fair to ask whether its parts can carry out a precise algorithm, step by step, or only something that resembles one on average.

This paper, by a team at IBM Research with an intern from MIT, answers that for one classic algorithm by construction. The authors do not probe a trained model and guess what it computes. They write down every weight matrix, then prove that the forward pass equals [Lloyd's algorithm](https://proceedings.mlr.press/v306/clarkson26a.html).

That makes it an unusual interpretability object: a circuit where the ground truth is known because someone designed it. I read the version published in PMLR volume 306, including all appendices, and compared it with the [public code repository](https://github.com/rithram/kmeans-trf) at commit `6fe5f63`. Every number I computed myself is marked "my check".

## The problem: an algorithm that loops over two steps

k-means asks for ${k}$ centres that minimise the total squared distance from each point to its closest centre. Given points $x_1, \dots, x_n \in \mathbb{R}^d$, the objective is

$$
L(C) = \sum_{i=1}^{n} \min_{j \in [k]} \lVert x_i - c_j \rVert^2 .
$$

Here $c_j \in \mathbb{R}^d$ is centre number $j$, $n$ is the number of points and $d$ the number of coordinates. Finding the best centres is NP-hard, even for two clusters.

Lloyd's algorithm is the standard heuristic, and it alternates two steps:

1. **Assign.** Give every point to its nearest centre.
2. **Update.** Move every centre to the mean of its members.

Think of choosing where to put ${k}$ post offices. Every household walks to the closest one. Then each office relocates to the middle of its customers, and some households switch.

A forward pass has no loop, but it does have depth. The idea is to spend one layer per iteration and share the same weights across layers. The questions are whether attention can express each step, and what has to be added to make the steps compose.

## The key idea: attention can both choose and average

A softmax with inverse temperature $\gamma$ turns a score vector $a$ into weights:

$$
\sigma_\gamma(a)_i = \frac{\exp(\gamma a_i)}{\sum_{m} \exp(\gamma a_m)} .
$$

As $\gamma \to \infty$, all the weight moves to the largest score. If several scores tie for the maximum, they share the weight equally. The paper writes this limit as $\sigma_\infty$ and calls it limiting softmax; others call it averaging hard attention.

That one function does both halves of Lloyd's algorithm:

- **Choosing.** Scores are negative squared distances to the ${k}$ centres. The limit returns a one-hot vector naming the nearest centre.
- **Averaging.** Scores are ${1}$ for members of cluster $j$ and ${0}$ for everyone else. The limit returns weight $1/m_j$ on each of the $m_j$ members.

The second line is the clever part. A maximum that ties across all members is a uniform average over the members. The division by cluster size comes free from normalisation.

![Three heatmaps showing distance scores, the winner-per-point assignment table, and the equal-weight averaging table for four points and two centres](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-1.webp)

### A worked instance with four points

Take $P_1=(0,0)$, $P_2=(1,0)$, $P_3=(4,0)$, $P_4=(5,1)$, with starting centres $A=(0,0)$ and $B=(1,0)$. This example is mine, and I ran it through the paper's matrices in NumPy.

| Step | Cluster A members | Cluster B members | New centre A | New centre B |
| --- | --- | --- | --- | --- |
| Iteration 1 | $P_1$ | $P_2, P_3, P_4$ | $(0, 0)$ | $(3.33, 0.33)$ |
| Iteration 2 | $P_1, P_2$ | $P_3, P_4$ | $(0.5, 0)$ | $(4.5, 0.5)$ |

In iteration 2, point $P_2$ is at squared distance ${1}$ from A and about ${5.56}$ from B, so it switches to A. The centre scores for A are then $(1,1,0,0)$, and limiting softmax gives weights $(\tfrac12, \tfrac12, 0, 0)$. A third iteration changes nothing.

## The architecture: two token streams and four attention blocks

The points live in the encoder and the centres live in the decoder. Each token gets $d + k$ numbers.

- A **point token** is $[x_i ; y_i]$: its coordinates, then ${k}$ slots for a one-hot cluster assignment, initially zero.
- A **centre token** is $[c_j ; e_j]$: its coordinates, then a fixed one-hot name $e_j$.

One layer then applies two updates:

$$
X^{(t+1)} = X^{(t)} + \mathcal{A}_2\!\left(X^{(t)}, \tilde C^{(t)}\right) + \mathcal{A}_2\!\left(X^{(t)}, X^{(t)}\right)
$$

$$
\tilde C^{(t+1)} = \tilde C^{(t)} + \mathcal{A}_{\langle,\rangle}\!\left(\tilde C^{(t)}, X^{(t+1)}\right) + \mathcal{A}_{\langle,\rangle}\!\left(\tilde C^{(t)}, \tilde C^{(t)}\right)
$$

The symbols are as follows:

- $X^{(t)} \in \mathbb{R}^{(d+k) \times n}$ holds the point tokens as columns, and $\tilde C^{(t)} \in \mathbb{R}^{(d+k) \times k}$ holds the centre tokens.
- $\mathcal{A}(U, Z)$ means queries from $U$, keys and values from $Z$. It returns $VZ\,\sigma(\text{scores})$, with its own projections $Q, K, V$.
- The subscript ${2}$ means the score is $-\lVert Kz_m - Qu_i \rVert^2$. The subscript $\langle,\rangle$ means the usual dot product.

Note the order: the decoder reads $X^{(t+1)}$, so centres are updated from the fresh assignments, as Lloyd's requires.

![Figure 2 from Clarkson et al. (2026): the k-means transformer, with point tokens in the encoder, centre tokens in the decoder, and two layers of self-attention, cross-attention and residual connections](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-fig1.webp)

### The weights, written out

Let $I_{:d}$ be the diagonal matrix that keeps the first $d$ entries and zeroes the rest, and $I_{d+1:}$ the one that keeps the last ${k}$. Theorem 2.1 sets:

| Block | Queries and keys read | Value writes | Sign | Role |
| --- | --- | --- | --- | --- |
| Encoder cross | coordinates, $I_{:d}$ | assignment slots, $I_{d+1:}$ | $+$ | pick nearest centre |
| Encoder self | coordinates, $I_{:d}$ | assignment slots, $I_{d+1:}$ | $-$ | erase old assignment |
| Decoder cross | name slots, $I_{d+1:}$ | coordinates, $I_{:d}$ | $+$ | average the members |
| Decoder self | name slots, $I_{d+1:}$ | coordinates, $I_{:d}$ | $-$ | erase old centre |

Every matrix is a block mask. Coordinates are read to decide who belongs where, and names are read to gather members.

## Technique 1: erase with self-attention, then write

**Problem.** A residual connection adds to the old state. After iteration 2, a point's assignment slot would hold the old one-hot vector plus the new one. Lloyd's needs overwrite, not accumulate.

**Analogy.** On a whiteboard with only an "add ink" tool, you need a second stroke that adds exactly the negative of what is already there.

**Mechanism.** In encoder self-attention, each point compares its coordinates with every point's coordinates. The closest match is itself, at distance zero, so the attention matrix is the identity. With $V = -I_{d+1:}$, the block returns $-y_i$.

For the decoder, the name slots of different centres are orthogonal one-hot vectors, so the attention matrix is again the identity. With $V=-I_{:d}$, the block returns $-c_j$. The proof for the whole encoder side is one line:

$$
X^{(t)} + \begin{bmatrix} 0 \\ Y(C^{(t)}, X) \end{bmatrix} - \begin{bmatrix} 0 \\ Y^{(t)} \end{bmatrix} I_n = \begin{bmatrix} X \\ Y(C^{(t)}, X) \end{bmatrix} .
$$

Here $Y(C, X) \in \{0,1\}^{k \times n}$ is the nearest-centre table and $I_n$ is the self-attention matrix.

![Token cells for one point and one centre showing self-attention subtracting the old value and cross-attention adding the new one](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-2.webp)

**Why it works, and a detail the proof skips.** The proof states $\sigma_\infty(\cdot) = I_n$ for point self-attention, which is literally true only if all points are distinct. With duplicates, self-attention averages the duplicates' assignment slots. Duplicates have identical slots anyway, so the result still comes out right (my check, on an instance with a repeated point).

This erase step is what makes "attention only" possible. It is also the most fragile part, as the finite-temperature experiment below shows.

## Technique 2: the same step with ordinary dot-product attention

**Problem.** Standard transformers score with dot products, not squared distances.

**Intuition.** Squared distance expands as $\lVert x - c \rVert^2 = \lVert x \rVert^2 - 2\langle x, c \rangle + \lVert c \rVert^2$. If each token also carries its own squared norm, a dot product can reassemble all three terms.

**Mechanism.** Each point token is lifted to $\ell(x) = [x ; \lVert x \rVert^2 ; -\tfrac12]$. A fixed matrix $\pi$ doubles the vector and swaps the last two entries. Then

$$
\ell(x)^\top \pi \, \ell(c) = 2\left( \langle x, c\rangle - \tfrac12 \lVert c \rVert^2 - \tfrac12 \lVert x \rVert^2 \right) = -\lVert x - c \rVert^2 .
$$

For a tiny case, let $x = 3$ and $c = 1$ in one dimension. The lifted vectors are $(3, 9, -\tfrac12)$ and $(1, 1, -\tfrac12)$, and $\pi\ell(c) = (2, -1, 2)$. The product is $6 - 9 - 1 = -4$, which is $-(3-1)^2$.

**The new cost.** When a centre moves, its stored norm must be recomputed, and attention only forms weighted averages. So Theorem 2.2 adds a feed-forward block with a rectified quadratic activation, $\sigma_F(z) = [z]_+^2$. The token width grows from $d+k$ to $d+k+2$.

The lesson is concrete. Distance-based attention lets you drop the feed-forward block; dot-product attention needs it to maintain one derived feature.

## Technique 3: swap one component, get another algorithm

Once each part of Lloyd's algorithm maps to a named component, changing a component changes the algorithm predictably. Table 3 of the paper lists the variants.

| Change to the base circuit | Algorithm obtained | Status in the paper |
| --- | --- | --- |
| Finite softmax on assignment, linear attention for centres | Soft k-means | Proved (Theorem E.1) |
| Dot-product scores plus layer or RMS normalisation on centres | Spherical k-means | Proved (Theorem G.1) |
| "Norm-max" attention for the centre update | Trimmed k-means | Constructed |
| Distance-weighted attention within a cluster | A robust k-means variant | Proposed, small test |
| Gumbel-softmax attention for the centre update | Randomised k-medoids | Proposed, small test |

The first two are the cleanest. For soft k-means, linear attention means weights $a_i / \sum_m a_m$ with no exponential, which turns partial assignments into a weighted mean. For spherical k-means, normalisation projects each new mean back onto the unit sphere.

The two "new" algorithms get only preliminary tests. In Table 4, the paper says the distance-weighted variant beats Lloyd's on 6 of 10 OpenML datasets. From the printed four or five significant digits I count 5 strictly lower and 2 ties, and most gaps are in the third decimal place of the log objective or smaller.

Table 5 says the best k-medoids objectives come from a penalty $\delta \gt 0$. That holds for nine rows, but the `ringnorm` row is best at $\delta = 0$ (7.6342).

## How exact is exact?

The theorem uses $\gamma = \infty$. The authors also run the construction with a large finite value, $\gamma = 10^4$, on ${10{,}000}$ two-dimensional points and ${5}$ clusters. Over 10 layers, the centre paths and final assignments match Lloyd's.

![Figure 3 from Clarkson et al. (2026): objective curves, centre trajectories and final assignments for Lloyd's algorithm on top and the hand-built transformer below](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-fig2.webp)

Appendix A sweeps the parameters. Parity improves as $\gamma$, the dimension or the data scale grows, and worsens with more points or clusters. The reason is that what matters is $\gamma$ times the gap between squared distances, and crowded points have small gaps.

### What the validation code actually runs

The released constructed model is worth reading. Its self-attention blocks take a flag (`osa=True`) that skips the softmax and returns the values directly. Its centre cross-attention uses linear attention (`ldp=True`).

So three of the four attention matrices are set to their ideal limit, and only the assignment softmax has a finite $\gamma$. This is mathematically legitimate, because the lemmas show these three equal the identity or a linear average when the inputs are exactly binary. But the parity plot therefore tests one softmax, not four.

I wrote a NumPy version to see what the difference costs. Each run uses 500 two-dimensional points, 5 clusters, 10 layers and 50 random tasks. My data generator is not theirs, so read this as a probe and not a reproduction.

| $\gamma$ | Label disagreement, one finite softmax | Label disagreement, all four finite |
| --- | --- | --- |
| $10^2$ | 5.97% | 46.13% |
| $10^4$ | 0.64% | 39.37% |
| $10^5$ | 0.03% | 22.21% |

![Line chart of disagreement with Lloyd against softmax inverse temperature for one finite softmax and for all four finite softmaxes](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-4.webp)

The gap comes from the erase step. With close neighbours, point self-attention at finite $\gamma$ subtracts a blend of neighbours' assignments instead of the point's own. Residual connections then carry the error into the next layer.

In 32 dimensions with 512 points and 10 clusters, distances are better separated. All-finite disagreement was 0.86% at $\gamma = 10^4$ (my check).

So the statement "a softmax transformer with large $\gamma$ runs Lloyd's" depends strongly on data geometry. The paper's theorem is unaffected.

### Two cases outside the theorem

Theorem 2.1 says the output "exactly matches" Lloyd's, for any points and initial centres. I could not find a discussion of ties or empty clusters, and both change the answer (my check).

- **A tie.** A point equidistant from two centres gets ${0.5}$ in two slots. The centre update then takes the maximum over slots, and any full member with ${1}$ beats it, so the tied point is dropped from both means.
- **An empty cluster.** Every score for that centre is ${0}$, so limiting softmax spreads weight over all ${n}$ points. The centre jumps to the global mean.

![Number lines showing a tied point dropped from both centres and an empty cluster centre jumping to the global mean](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-3.webp)

Ties have probability zero for continuous random data, so this is minor for the first case. Empty clusters do happen in practice. In my 32-dimensional runs, 10 of 50 tasks had one at some iteration.

The released code divides by the cluster size there, and in my version of that setup some large-$\gamma$ runs returned `NaN`. The fix is to state the assumption, or to add a fifth mechanism that keeps the old centre.

## Training the skeleton

The second half of the paper asks what gradient descent does with the same structure. The model is one layer, randomly initialised, with standard softmax at $\gamma = 1$. It is trained to lower a smoothed version of the k-means objective:

$$
\tilde L_\lambda(X, C) = \sum_{i=1}^{n} \sum_{j=1}^{k} \frac{\exp(-\lVert x_i - c_j \rVert^2/\lambda)}{\sum_{m} \exp(-\lVert x_i - c_m \rVert^2/\lambda)} \, \lVert x_i - c_j \rVert^2 .
$$

The smoothing temperature $\lambda \gt 0$ makes the minimum differentiable, and $\lambda \to 0^+$ recovers the hard objective. They use $\lambda = 0.1$. For multi-step clustering, the single trained layer is applied repeatedly, resetting the assignment slots and names each time.

Tasks are Gaussian mixtures scaled into the unit cube. The headline setting is $d = 32$, $k = 10$, $n = 512$, tested on 320 unseen tasks for 20 steps.

![Figure 4 from Clarkson et al. (2026): average log k-means objective against clustering steps for the trained transformer and Lloyd's, across embedding sizes, initialisations and sample counts](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-fig3.webp)

| Setting (average log objective, lower is better) | Lloyd's | Trained model |
| --- | --- | --- |
| Random initial centres | about 5.25 | about 5.0 |
| k-means++ initial centres | about 5.0 | about 4.85 |
| Ablation with token width $d$ instead of $d+k$ | about 5.25 | about 5.35 |

The logs are natural in the released evaluation code, so a gap of ${0.25}$ means an objective roughly 22% lower in geometric mean (my conversion). The advantage persists for 128 to 2,048 points. The model also keeps it when started from k-means++ centres it never trained on.

The ablation matters too. Without the ${k}$ extra dimensions the model loses to Lloyd's, so the scratch space is doing work.

### What did it learn?

Not the textbook circuit. In three of four modules, the product $Q^\top K$ looks roughly diagonal as constructed, though $Q$ and $K$ individually do not. That is expected: rotating both leaves every distance unchanged, so infinitely many weights implement the same circuit.

![Figure 6 from Clarkson et al. (2026): constructed and learned attention maps for the four attention modules on four clustering tasks](/imgs/blogs/transformer-circuits-can-realize-clustering-algorithms-fig4.webp)

The self-attention maps come out close to diagonal, like the erase step. The centre cross-attention is more diffuse than the construction, and the encoder value matrix for self-attention has the wrong shape relative to $-I_{d+1:}$. The paper reads this as a different, better update rule, and leaves it uncharacterised.

This is a familiar warning for circuit analysis. Matching attention maps in one block do not imply matching computation. The [computational complexity of circuit discovery](/blog/paper-reading/ai-interpretability/the-computational-complexity-of-circuit-discovery-for-inner-interpretability) is one reason such claims are hard to certify in general.

### The trained model is not quite the constructed one

Three details in the released training code differ from the architecture in the theory:

- All four modules score with negative squared distance, including the decoder blocks that use dot products in the equations. The column labels of Figure 6 are consistent with the code.
- Scores are divided by $\sqrt{42}$, so $\gamma = 1$ acts like about ${0.15}$ on raw squared distance (my arithmetic).
- The projections are linear layers with bias terms.

None of this undermines the learning result. It does mean the learned-versus-constructed comparison spans two slightly different architectures.

## Generalisation beyond the training distribution

Table 1 keeps the Gaussian-trained model and changes the test mixture.

| Test family | Lloyd's | Trained model |
| --- | --- | --- |
| Gaussian | 5.2636 | 5.0052 |
| Gumbel | 5.2557 | 5.0723 |
| Laplace | 5.1014 | 4.9505 |
| LogNormal | 5.2406 | 5.0026 |
| Cauchy | 3.2528 | 3.3443 |

It wins on four of five and loses on heavy-tailed Cauchy data.

Real data is harder. On 15 OpenML datasets, run for 10 iterations with 40 trials each, the model improves on the initial centres everywhere and loses to Lloyd's everywhere. The paper summarises the deficit as 1 to 7%.

Those percentages are relative differences of the **log** objective. In objective units, the smallest gap (7.88 against 7.95) is about 7% worse, and the largest listed for `pc3` (5.08 against 5.44) is about 43% worse (my conversion, assuming the same natural log). That changes how I would describe the transfer: the model learned clustering behaviour, but not a general-purpose replacement.

One structural limit remains. The width is $d + k$, so a model trained for ${10}$ clusters cannot run with ${25}$. It does handle more points than it saw.

## Critique

**What is strong.** The construction is explicit, short and checkable. With exact limiting softmax, my implementation agreed with Lloyd's to about $10^{-15}$ on random tasks without empty clusters. The mapping from components to algorithm variants is a good test of understanding, because each swap makes a falsifiable prediction.

**What is modest.** The size bound $O(d+k)$ describes the token width and the non-zeros of the hand-built masks. A trained dense version at $d=32$, $k=10$ has 12 matrices of size ${42 \times 42}$, or ${21{,}168}$ entries before biases (my arithmetic). Each layer also builds an $n \times n$ point self-attention matrix only to recover the identity, so it costs more than running Lloyd's directly.

**Missing comparison.** A trained model with soft, diffuse updates should be compared with tuned soft k-means, ideally with an annealed temperature. Plain Lloyd's is a weak baseline on the smooth objective the model optimised. Without that control, we do not know whether the gain needs a transformer.

**Small inconsistencies.** The spherical proof writes $V_3 = V_4$ where its own displayed computation needs a negative sign. The trimmed-clustering appendix says non-members are shifted by $-2\delta$, but the stated matrices give $-2\delta^2$. Neither affects a conclusion.

**What would change my mind.** If tuned soft k-means reached about 5.0 on the same 320 tasks, I would read the trained-model result as "the loss was smooth", not "the circuit found a better algorithm". If the all-softmax construction stayed exact on dense low-dimensional data without hardwired identities, I would drop my concern about fragility.

**What it does not show.** Nothing here says a pretrained language model clusters this way. It is an existence proof plus a small training study. For related existence results, compare the [two-layer induction head construction](/blog/paper-reading/ai-interpretability/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head), and for whether depth really runs a loop, the [looped transformer study](/blog/paper-reading/ai-interpretability/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation).

## When to reach for this, and when not to

Use it as a **reference circuit**. If you build interpretability tools, this is a known answer to test them against: plant the weights, then check whether your method recovers "assign, erase, average, erase".

Use it as a **design vocabulary** if you are building differentiable clustering layers. Scratch slots for state, a self-attention reset, and a swappable attention activation are reusable pieces.

Do not use it as a faster k-means. It computes the same thing with more memory, and at finite temperature it can compute something else.

## References

- Clarkson, Horesh, Ito, Park, Ram. [Transformer Circuits Can Realize Clustering Algorithms](https://proceedings.mlr.press/v306/clarkson26a.html). ICML 2026, PMLR 306. Preprint of an earlier version: [arXiv 2506.19125](https://arxiv.org/abs/2506.19125).
- Code: [rithram/kmeans-trf](https://github.com/rithram/kmeans-trf), read at commit `6fe5f63`.
- Related on this site: [What one cannot, two can: induction heads in two layers](/blog/paper-reading/ai-interpretability/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head).
- Related on this site: [Inside the loop: does a looped transformer run an algorithm?](/blog/paper-reading/ai-interpretability/inside-the-loop-a-mechanistic-study-of-looped-transformers-on-permutation)
