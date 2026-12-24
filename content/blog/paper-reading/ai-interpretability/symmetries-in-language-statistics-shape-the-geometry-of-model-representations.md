---
title: "Symmetry in Language Statistics Shapes Representation Geometry: Why Months Form a Circle"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Karkada, Korchinski, Nava, Wyart and Bahri derive the circles, rippled curves and linearly decodable maps inside language models from one statistical fact: words for times and places co-occur according to their distance, which makes the co-occurrence matrix circulant and its eigenvectors Fourier modes."
tags: ["paper-reading", "interpretability", "representation-geometry", "feature-manifolds", "fourier-features", "word2vec", "translation-symmetry", "spectral-analysis", "gemma", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Symmetry in language statistics shapes the geometry of model representations"
  authors: "Dhruva Karkada, Daniel J. Korchinski, Andres Nava, Matthieu Wyart, Yasaman Bahri"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2602.15029"
---

> [!tldr]
> - **Claim.** The circles, rippled curves and linearly decodable maps that interpretability work keeps finding inside language models come from one property of text: how often two month names (or two years, or two US states) co-occur depends only on the distance between them, not on where they sit.
> - **Mechanism.** That translation symmetry makes the co-occurrence matrix of those words circulant. Circulant matrices are diagonalized by Fourier modes, and word embeddings learn the top eigenmodes, so each principal component is a sinusoid of the latent coordinate. The slowest pair draws a circle; faster modes add ripples.
> - **Exact predictions.** An exponential kernel yields the full parametric curve (amplitudes, and non-integer frequencies for open sequences like years) and a decoding law: probe error falls like $r^{-1/D}$ in the number of components $r$.
> - **Most surprising result.** Delete every month-month co-occurrence from a Wikipedia PMI matrix and the months still form a circle, because seasonal words like "ski" and "beach" carry the same time-of-year signal.
> - **Where it is thin.** Proofs live in a spectral model of word2vec; the LLM match is visual, and robustness is proven only in a stylized latent-variable model.

## The puzzle: three geometries, no explanation

Look inside a language model and you find shapes. Months sit on a circle ([Engels et al., covered here](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear)). Historical years trace a one-dimensional curve with "ripples", extra wiggles in higher dimensions. A linear probe on a few principal components reads off a city's latitude or an event's year. Each finding came with its own story.

This paper asks whether one principle predicts all three, including the exact shape. Their answer: representational geometry reflects **pairwise co-occurrence statistics**, and those statistics carry a **symmetry**. It is the same move as [hierarchical concept geometry derived from co-occurrence on a tree](/blog/paper-reading/ai-interpretability/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o), with a line or circle in place of the tree.

The strategy is minimal. Word embedding models (word2vec and its cousins) learn from nothing but pairwise co-occurrence. If the shapes appear there, a theory of co-occurrence can explain them; then check a text embedding model and an LLM.

![Figure 1 from Karkada et al. (2026): theory (top), Wikipedia word embeddings (middle) and Gemma 2 2B activations (bottom) for calendar months and historical years, with the Gram matrices](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-fig1.webp)

Figure 1 is the paper in one panel: theory from measured corpus statistics (top), Wikipedia word embeddings (middle), Gemma 2 2B residual-stream activations (bottom). Months make a closed loop in all three, years an open arc, and the Gram matrices (pairwise dot products) share one banded structure. The rest of this post explains why the top row had to look like that.

## Step 1: word embeddings learn the eigenmodes of a co-occurrence matrix

**The problem.** To predict geometry analytically you need a model whose learned weights you can write down in closed form. Deep transformers do not give you that. Word embedding models nearly do.

**The intuition and mechanism.** A word embedding model compresses a giant table of "how surprisingly often do these two words appear together" into short vectors, and the best compression of a symmetric table keeps its biggest eigen-directions, like PCA. Count co-occurrences in a window, normalize by what independence predicts, factor. Prior work by the same group (Karkada et al., 2025) showed word2vec-style training approximately does exactly this.

**The math.** Let $V$ be the vocabulary size, $P_{ij}$ the probability that words $i$ and $j$ appear in a shared context window, and $P_i = \sum_j P_{ij}$ the unigram probability of word $i$. The target matrix is

$$
M^\star_{ij} \;=\; \frac{P_{ij} - P_i P_j}{\tfrac{1}{2}\left(P_{ij} + P_i P_j\right)} \;\approx\; \log \frac{P_{ij}}{P_i P_j},
$$

which is approximately the pointwise mutual information (PMI). Write its eigendecomposition $M^\star = \Phi \Lambda^\star \Phi^\top$, where column $\mu$ of $\Phi \in \mathbb{R}^{V \times V}$ is the $\mu$-th eigenvector and $\Lambda^\star$ is the diagonal matrix of eigenvalues sorted by size. The learned embedding matrix $W \in \mathbb{R}^{V \times d}$, whose row $w_i$ is the $d$-dimensional vector for word $i$, is

$$
W_{i\mu} \;=\; \Phi_{i\mu}\,\sqrt{\left|\Lambda^\star_{\mu\mu}\right|}, \qquad \mu = 1, \dots, d .
$$

In words: the $\mu$-th coordinate of every word is the $\mu$-th eigenvector of $M^\star$, scaled by the square root of its eigenvalue. If $d$ is at least the rank of $M^\star$ and $M^\star$ is positive semi-definite, the Gram matrix $W W^\top$ exactly recovers $M^\star$.

**Why this matters for geometry.** To describe how a subset $S$ of words (the 12 months, say) is arranged, you only need its PCA coordinates. So predicting geometry reduces to predicting the eigenvectors of $M^\star_S$, the $|S| \times |S|$ block of $M^\star$ for those words. Everything below is about the structure of that block.

**When it fails.** Real $M^\star$ is not positive semi-definite; the appendix shows the Gram matrix then recovers $|M^\star|$ and the predictions survive. The bigger leap is to LLMs, which never optimize this objective; the paper leans on evidence that transformers learn low-order token correlations first.

## Step 2: the symmetry assumption, and the evidence for it

**The problem.** A generic ${12 \times 12}$ block has eigenvectors with no particular shape. To get circles you need structure.

**The intuition.** No month is special. April pairs with May about as often as September pairs with October, so the statistics care only about the gap, not which months. That is a translation symmetry.

**The math.** Give each word $i \in S$ a latent coordinate $x_i \in \mathbb{R}^D$ on its semantic continuum ($x_{\text{april}} = 4$ for months, latitude and longitude for places), and let $\text{dist}(x, x')$ be the shortest distance, wrapping around if the continuum is periodic. **Assumption 3.1** says that for some function $\tilde{C}$,

$$
P_{ij} = P_i P_j\, \tilde{C}\!\left(\text{dist}(x_i, x_j)\right)
\;\;\Longrightarrow\;\;
M^\star_{ij} = C\!\left(\text{dist}(x_i, x_j)\right),
$$

where $C$, the **co-occurrence kernel**, is just $\tilde{C}$ pushed through the normalization of $M^\star$. The dimension $D$ of the continuum and its boundary conditions matter: calendar time has $D = 1$ with periodic boundaries (December wraps to January), historical time has $D = 1$ with open boundaries, and geography has $D = 2$ with open boundaries. The theory always rescales coordinates into $[-1, 1]^D$, so a year of 12 months spans length 2 and adjacent months are ${1/6}$ apart.

This is a strong assumption, so the paper measures it (Figure 5).

![Figure 5 from Karkada et al. (2026): the month block of the Wikipedia co-occurrence matrix is circulant, and co-occurrence versus month interval fits a periodized exponential kernel](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-fig5.webp)

Each quadrant shows the banded, wrap-around pattern of a circulant matrix, and co-occurrence falling smoothly with the interval, matching a **periodized exponential kernel** except on the main diagonal. A diagonal offset $\kappa I$ shifts every eigenvalue equally, so it cannot reorder eigenvectors. Their Figure 6 shows the same fit for years with a plain exponential.

Why periodized? Because the co-occurrence of April with January has to count the closest January, the next January, and last year's January. The kernel sums over all wraps:

$$
C(\Delta x) \;=\; \sum_{n \in \mathbb{Z}} \exp\!\left(-\frac{|\Delta x + 2n|}{\sigma}\right),
$$

where $\Delta x$ is the coordinate gap, the shift ${2n}$ is a whole number of years (each year spans length 2), and $\sigma$ is a single free length scale fitted to the corpus. Here is what that structure looks like as a matrix.

![Illustrative 12 by 12 month matrix: every cell depends only on the circular interval between the two months, so each diagonal band, including the wrap-around corners, carries one value](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-1.webp)

The numbers are illustrative, not fitted. January-December sits in the corner but has interval 1, so it matches January-February. A matrix whose rows are cyclic shifts of each other is **circulant**.

## Step 3: circulant matrices are diagonalized by Fourier modes

**The problem.** We now know the block is circulant. What are its eigenvectors?

**The intuition.** A circulant matrix treats every position identically. The only vectors that look the same after you shift every entry by one place are waves: shift a cosine along a circle and you get the same cosine with a phase change. So the eigenvectors must be sines and cosines of position, and the eigenvalue tells you how strongly the kernel responds to that wavelength.

**The math (Proposition 1, simplified).** On a periodic lattice with kernel $C$ and $d \ge \text{rank}(M^\star)$, the allowed wavevectors are $k = \pi n$ for integer vectors $n \in \mathbb{Z}^D$. Let $m(x) = C(\text{dist}(x, 0))$ and let $\lambda_\mu = \tilde{m}(k_\mu)$ be its discrete Fourier transform at the $\mu$-th wavevector. Then the PCA-projected embedding of word $i$ is

$$
\bar{w}_i \;=\; \sqrt{\tfrac{2}{|S|}}\;\Big[\sqrt{\lambda_1}\cos(k_1^\top x_i),\; \sqrt{\lambda_1}\sin(k_1^\top x_i),\; \sqrt{\lambda_2}\cos(k_2^\top x_i),\; \sqrt{\lambda_2}\sin(k_2^\top x_i),\; \dots\Big].
$$

Each principal component is a sinusoid of the latent coordinate. Because $m$ is even, $m(x) = m(-x)$, cosine and sine at the same frequency share one eigenvalue, so modes come in **degenerate pairs**. The amplitude of each pair is the square root of a Fourier coefficient of the kernel.

**A worked example in 2D.** Shrink the year to 4 "months" with kernel values $a = 1$ for the same month, $b = 0.5$ for neighbours and $c = 0.25$ for opposites. The circulant matrix and its eigenvalues are

$$
M_S = \begin{pmatrix} 1 & 0.5 & 0.25 & 0.5 \\ 0.5 & 1 & 0.5 & 0.25 \\ 0.25 & 0.5 & 1 & 0.5 \\ 0.5 & 0.25 & 0.5 & 1 \end{pmatrix},
\qquad
\lambda_0 = a + 2b + c = 2.25,\;\; \lambda_1 = a - c = 0.75 \;(\times 2),\;\; \lambda_2 = a - 2b + c = 0.25 .
$$

Check one: multiply $M_S$ by $v = (1, 0, -1, 0)$. The first row gives ${1 - 0.25 = 0.75}$, the second gives ${0.5 - 0.5 = 0}$, the third gives ${0.25 - 1 = -0.75}$, and the fourth gives ${0}$. So $M_S v = 0.75\, v$. The other vector with eigenvalue 0.75 is $(0, 1, 0, -1)$, the "sine" partner.

- The eigenvalue 2.25 belongs to the constant vector $(1,1,1,1)$, which mean-centering removes.
- The degenerate pair at 0.75 are exactly a cosine and a sine sampled at the four months. Plot month $i$ at $\sqrt{0.75}\,(v_i, v'_i)$ and you get $(0.87, 0)$, $(0, 0.87)$, $(-0.87, 0)$, $(0, -0.87)$: four points evenly spaced on a circle.
- The smallest eigenvalue, 0.25, belongs to the alternating wave $(1, -1, 1, -1)$, the fastest oscillation possible on four sites.

With 12 months the same thing happens with more resolution.

![Left: the first two principal components are a cosine and a sine of month position. Right: plotting PC1 against PC2 puts the 12 months on a circle in calendar order](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-2.webp)

The highlighted month carries its PC1 and PC2 values from the curves to a point on the circle. That is the circle Engels et al. found, now derived. Nothing in the argument is specific to months: days of the week or hues on a colour wheel should give the same loop.

**When it fails.** The proof needs equally spaced words and exact symmetry. "May" breaks it in static embeddings because it is also a modal verb, so May is excluded from the PCA basis there. In Gemma 2 2B the prompt "The month of the year is x" disambiguates it, and Figure 14 shows the loop growing more circular through the layers.

## Step 4: the exponential kernel gives the exact curve

**The problem.** Proposition 1 tells us the shape of each mode but leaves the amplitudes abstract. To predict the actual curve you need a concrete kernel.

**The intuition.** The measured kernel is exponential in the gap. An exponential in space has a Lorentzian Fourier transform: large at low frequency, falling off like one over frequency squared. So slow waves get big amplitudes and fast waves get small ones. That ordering is what makes the top two PCs a circle and pushes the wiggles into later dimensions.

**The math (Corollary 2, periodic boundaries).** With the periodized exponential kernel and large $d$, the embeddings take the Proposition 1 form with frequencies and amplitudes

$$
k_n = \pi n, \qquad a_n = \sqrt{\frac{2\sigma}{1 + \sigma^2 k_n^2}} \quad (\text{as } |S| \to \infty),
$$

where $n = 1, 2, \dots$ indexes the mode pairs, $k_n$ is its angular frequency on the $[-1, 1]$ coordinate, and $a_n$ replaces $\sqrt{\lambda_n}$. Integer $n$ means mode $n$ completes exactly $n$ cycles over the year, so every mode closes on itself and the manifold is a closed loop.

**Worked numbers.** Take $\sigma = 0.5$ (my choice for illustration). Then $\sigma^2 k_1^2 = 0.25 \pi^2 \approx 2.47$ and $a_1 = \sqrt{1 / 3.47} \approx 0.54$. For $n = 2$, $\sigma^2 k_2^2 \approx 9.87$ and $a_2 \approx 0.30$. Continuing gives $a_3 \approx 0.21$, $a_4 \approx 0.16$, $a_5 \approx 0.13$.

![Bar chart of mode amplitudes a_n for n = 1 to 5 with sigma = 0.5, drawn as equal-height cosine and sine pairs that shrink with frequency](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-3.webp)

Read left to right, the bars are the anatomy of a feature manifold. The top pair is the circle. The second pair bends it into a saddle (the appendix's "Calendar Pringles", the first overtone). Higher pairs are the fine detail: Gurnee et al.'s "ripples".

**Open boundaries: years (Proposition 3).** Historical time does not wrap, so the authors diagonalize the exponential kernel directly. Modes alternate between normalized sine-like and cosine-like functions on $[-1, 1]$, with the same amplitude formula, but frequencies solve a self-consistent condition involving $\tan^{-1}(\sigma k_n)$ and are not integers. So the ends do not meet: the year manifold is an **open** arc.

![Figure 2 from Karkada et al. (2026): left, pairs of principal components of year embeddings trace Lissajous curves; right, linear-probe error for decoding years 1900 to 2020 versus probe rank, with the predicted 1/r trend and a double-descent peak](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-fig2.webp)

A new prediction falls out for free. Project onto any two components and you plot one sinusoid against another, which is a **Lissajous curve** $(A \sin(at),\, B \sin(bt + \delta))$. The left of Figure 2 confirms these curves in Wikipedia embeddings of years 1700 to 2020. The authors point out that local kinks in the empirical curves line up with World War I and World War II, when the flood of war articles weakly breaks the time-translation symmetry.

## Step 5: why linear probes can read coordinates

**The problem.** Gurnee and Tegmark decoded years and coordinates linearly from a few principal components. Why is a curved manifold linearly decodable?

**The intuition.** If the components are Fourier modes, a linear probe is a weighted sum of sinusoids, which is a Fourier series. A truncated Fourier series approximates $f(x) = x$ better with every mode added.

**The math (Proposition 4, simplified).** Let $\bar{w}_{i,r} \in \mathbb{R}^r$ keep only the top $r$ PCA coordinates, and let $\Omega \in \mathbb{R}^{r \times D}$ be a linear probe. The normalized decoding error is

$$
\varepsilon^2(r) \;=\; \frac{\mathbb{E}_{i \in S}\, \lVert \bar{w}_{i,r}^\top \Omega - x_i \rVert^2}{\mathbb{E}\, \lVert x_i \rVert^2}.
$$

If the eigenvalues $\lambda_\mu$ decrease monotonically with $|k_\mu|$ (slow modes first, which the exponential kernel guarantees), there is a probe whose error, as $|S| \to \infty$, is bounded by an expression in $r$, $D$ and the volume of the unit $D$-sphere that scales as $\varepsilon^2 \sim r^{-1/D}$. The best rank-$r$ probe computes the truncated Fourier series of $f(x) = x$, and the error is the missing high-frequency tail.

**Worked reading.** For years, $D = 1$, so the error should fall like ${1/r}$: double the number of components, halve the error. For a 2D map, $D = 2$, so you need four times as many components to halve the error. Geography is harder to decode precisely than time, for a reason that is about dimension, not about the model.

The right of Figure 2 tests this on years 1900 to 2020: 100 trials, each a random 60/60 train/test split with unregularized regression. Training error follows the $r^{-1}$ line; test error tracks it until the interpolation threshold $r = n_{\text{train}} = 60$, then spikes (double descent), which ridge removes.

## Step 6: two dimensions, uneven spacing

States are not equally spaced, so nothing diagonalizes in closed form, but top modes should still vary slowly across space. The theory matrix is $M^\star_{ij} = 10 \exp(-d_{ij}/20)$, with $d_{ij}$ an approximate centroid distance; the constants were chosen by eye and the modes are reported insensitive to them.

![Figure 3 from Karkada et al. (2026): top PCA modes over the 48 contiguous US states for the theory model, word embeddings, EmbeddingGemma and Gemma 2 2B](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-fig3.webp)

The theory gives slow east-west and north-south gradients, like the lowest standing waves on a drum, and word embeddings, EmbeddingGemma and layer-6 Gemma 2 2B show similar patterns. Caveat: for Gemma the true first mode is dropped because it tracks tokenization (two-token names like New York). Notice too that low-dimensional ($d = 1000$) word embeddings reflect geography better than full-rank ones, which sets up the last idea.

## Step 7: the geometry is a collective effect

**The problem.** Everything so far assumed you know the month-month block of $M^\star$. But what if you delete it? Chiang et al. found that word analogies survive even when every sentence containing both analogy words is removed from the corpus. Does the circle survive too?

**The experiment.** Take the full Wikipedia $M^\star$ with $V = 25{,}000$ words, set $P_{ij} = P_i P_j$ for every pair of months (which zeroes the month block), and embed at $d = 1000$, far below $V$.

![Figure 4 from Karkada et al. (2026): left, month embeddings and Gram matrix reconstructed from a PMI matrix with all month-month co-occurrences zeroed; right, the same reconstruction using only months plus a handful of seasonal words](/imgs/blogs/symmetries-in-language-statistics-shape-the-geometry-of-model-representations-fig4.webp)

The months still form an ordered circle, and their Gram matrix approximates the deleted co-occurrences. On the right, just 12 months plus 10 seasonal words, month block still zeroed, also recover the order. Number words "one" through "seventeen" carry no seasonality and fail, and error falls as more seasonal helpers are added.

**The intuition.** Time of year touches much of the vocabulary: "ski" near December, "beach" and "hurricane" near August. Each seasonal word is a small sensor, and the months' positions are pinned by hundreds of sensors, not just by each other.

**The math (Section 4.1).** Let $t \in [-T/2, T/2]$ be the season and give each of $N$ seasonal words a centre $t_i$, equally spaced. Each word's probability is modulated by the season:

$$
P(i \mid t) = P(i)\,\big[1 + g(t - t_i)\big],
$$

where $g$ is a symmetric, zero-mean bump peaked at zero. Averaging over seasons and assuming conditional independence gives

$$
P_{ij} = P(i)\,P(j)\,\big[1 + \tilde{K}(t_i - t_j)\big],
\qquad
\text{PMI}_{ij} = \log\big[1 + \tilde{K}(t_i - t_j)\big] =: K(t_i - t_j),
$$

where $\tilde{K}$ is the circular autocorrelation of $g$. Translation symmetry now follows from the model instead of being assumed, and the PMI is circulant again. Its eigenvectors are Fourier modes $\phi_k(i) \propto e^{2\pi i k t_i / T}$, and its eigenvalues are the discrete Fourier transform of $K$ summed over all $N$ words, so they **grow in proportion to $N$**.

**Why that gives robustness.** Zeroing the ${12^2}$ month-month entries is a fixed-size perturbation, while eigenvalue gaps grow with $N$. By Weyl and Davis-Kahan, it cannot rotate the top eigenvectors, so the embeddings do not move at large $N$. Low $d$ helps by keeping only the big, collectively supported modes.

**When it fails.** The model is stylized: evenly spaced centres, conditional independence, one signal. Appendix D adds king-queen style binary attributes and the circle survives, but real vocabularies tangle many latents.

## Results at a glance

| Prediction | Where tested | Outcome reported |
| --- | --- | --- |
| Months form a closed loop with integer-frequency modes (Cor. 2) | Wikipedia word embeddings, Gemma 2 2B | Loop and circulant Gram matrix match theory (Fig. 1) |
| Years form an open arc with non-integer frequencies (Prop. 3) | Wikipedia word embeddings, Gemma 2 2B | Open loop; Gemma Gram shows extra off-diagonals from digit tokenization (Fig. 1) |
| PC pairs trace Lissajous curves | Years 1700 to 2020; 365 calendar dates | Curves match amplitudes, phases, frequencies (Fig. 2, Fig. 9) |
| Decoding error scales as $r^{-1/D}$ (Prop. 4) | Years 1900 to 2020, 60/60 split, 100 trials | Train error follows $r^{-1}$; double descent at $r = 60$ |
| Top modes vary slowly in 2D | 48 US states: word embeddings, EmbeddingGemma, Gemma 2 2B | Qualitative match to numerically diagonalized theory (Fig. 3) |
| Geometry survives deleting month-month statistics | Wikipedia $M^\star$, $V = 25{,}000$, $d = 1000$ | Circle and order recovered; number words fail (Fig. 4) |

What is load-bearing: embeddings are computed spectrally from a November 2023 Wikipedia dump (2.72 billion tokens, window $L = 16$), not by SGD. So the "word embedding" evidence tests the spectral model the theory assumes; the independent tests are the Gemma panels.

## Critique

**What is strong.** One quantitative derivation replaces a zoo of observations: amplitudes and frequencies, not just "there is a circle". The Lissajous and $r^{-1/D}$ predictions are new, and the number-word control is the right negative experiment. It slots into a coherent line: binary attributes give parallelograms (Korchinski et al.), trees give hierarchies, continua give Fourier manifolds. [The origins of linear representations](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models) is a good companion.

**What is weaker.**

- **LLM evidence is visual.** The Gemma comparisons are PCA plots and Gram matrices that "look like" the theory. There is no quantitative fit (say, a correlation between predicted and measured mode amplitudes) and no causal test that the model uses these modes.
- **Analyst choices.** One layer, one prompt template, and a dropped tokenization mode shape the Gemma picture.
- **The symmetry is approximate.** The diagonal mismatch, May, the war-year kinks and digit-tokenization off-diagonals all break it; the clean theory row is fitted with one free $\sigma$ per concept.
- **Robustness is proven only in a toy.** The ablation shows the effect is real; the mechanism is not demonstrated on the real spectrum.

**What would change my mind.** If someone measured the per-mode amplitudes of the month or year manifold in an LLM layer and found them unrelated to the Fourier coefficients of the corpus kernel (for example, the second harmonic as strong as the first), I would stop believing the theory explains LLM geometry beyond the qualitative "slow modes first". Likewise, if an LLM trained on a corpus where month co-occurrence was deliberately made non-translation-invariant still produced an evenly spaced circle, the statistics would not be the cause.

## What I would build with this

My extrapolation: a **predicted-manifold baseline**. Before probing a cyclic or ordinal concept, compute the corpus kernel and its Fourier modes, and measure how much observed geometry they already explain; the residual is where the model goes beyond co-occurrence (compare the task-side view in the [modular addition manifolds post](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio)). Then train small models on corpora with an edited kernel and check the amplitudes move as Corollary 2 says.

## References

- Karkada, D., Korchinski, D. J., Nava, A., Wyart, M., Bahri, Y. "Symmetry in language statistics shapes the geometry of model representations." ICML 2026. [arXiv:2602.15029](https://arxiv.org/abs/2602.15029). Code: [github.com/dkarkada/symmetry-stats-repgeom](https://github.com/dkarkada/symmetry-stats-repgeom). ICML poster page: [icml.cc/virtual/2026/poster/63405](https://icml.cc/virtual/2026/poster/63405).
- Engels et al. "Not all language model features are one-dimensionally linear." ICLR 2025. [Analysis on this site](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear).
- [Hierarchical concept geometry emerges from word co-occurrence](/blog/paper-reading/ai-interpretability/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o).
- [On the origins of linear representations in large language models](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models).
- [The manifolds of modular addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio).
- Gurnee, W. and Tegmark, M. "Language models represent space and time." ICLR 2024.
- Gurnee, W. et al. "When models manipulate manifolds: the geometry of a counting task." Transformer Circuits Thread, 2025.
