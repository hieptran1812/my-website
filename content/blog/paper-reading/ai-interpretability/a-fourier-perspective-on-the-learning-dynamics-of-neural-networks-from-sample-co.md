---
title: "A Fourier Perspective on Learning Dynamics: Why Phase Is Hard to Learn, and Why Real Image Spectra Make It Easier"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a synthetic Fourier data model turns the amplitude versus phase question into a sample-complexity theorem, and how a power-law spectrum shortcuts it."
tags:
  [
    "paper-reading",
    "ai-interpretability",
    "learning-dynamics",
    "simplicity-bias",
    "fourier-analysis",
    "sgd",
    "sample-complexity",
    "information-exponent",
    "icml-2026",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "A Fourier perspective on the learning dynamics of neural networks: from sample complexities to mechanistic insights"
  authors: "Fabiola Ricci, Claudia Merger, Sebastian Goldt"
  venue: "ICML 2026 (read from arXiv 2605.16913v1)"
  url: "https://arxiv.org/abs/2605.16913"
---

> [!tldr]
> - Networks trained on images use **amplitude** (pairwise pixel correlations) before they use **phase** (edges and higher-order structure).
> - In a synthetic model where only the phase carries the label and the spectrum is flat, spherical online SGD on one neuron needs on the order of $N^3$ samples in input dimension $N$. That part is a theorem.
> - If a few Fourier modes have variance that grows like $\sqrt N$, as a stand-in for the power-law spectra of natural images, the authors argue the cost drops to quasi-linear. That part is a **conjecture**, backed by a drift calculation and simulations.
> - The surprising part: the loud modes need not help tell the classes apart. Both classes share them, and they still speed things up.
> - Where it is thin: one neuron, a hand-built phase distortion, and deep-network experiments that show only the first sliver of loss decrease.

I read the arXiv version 1 dated 16 May 2026, including the appendices. The ICML 2026 camera-ready may differ. Anything I label "my calculation" or "my reading" is not a claim of the authors.

## Why amplitude and phase are the right two knobs

Take any signal and apply the discrete Fourier transform (DFT). Each frequency $k$ gets a complex number $X_k = \rho_k e^{i\phi_k}$. The **amplitude** $\rho_k$ says how much of that wave is present. The **phase** $\phi_k$ says where its crests sit.

For images this split has a famous perceptual demonstration. Combine the phases of a bird photo with the amplitudes of a snake photo, transform back, and you see a noisy bird. The paper reproduces this in panels (a) to (d) of its first figure.

![Figure 1 from Ricci, Merger and Goldt (2026): amplitude and phase swapping, cotton versus uniform phase histograms, and test curves of a texture classifier](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-fig1.webp)

The split also has a statistical meaning. Call a signal **translation-invariant** if its statistics do not change when you shift it (with wrap-around). For such a signal the covariance matrix is circulant, the DFT diagonalises it, and the diagonal entries are the mean squared amplitudes. So amplitudes fix all the pairwise correlations. Phases can only affect third-order and higher statistics.

That makes a clean test of **distributional simplicity bias**, the tendency of networks to fit pairwise statistics before higher-order ones. "Which does the network learn first" becomes "amplitude or phase".

The authors train a two-layer network with ${30}$ hidden units to separate "cotton" from "lace" textures from the ALOT dataset. They evaluate it on a normal test set and on one with phases swapped between classes. Early on the two losses coincide, so only amplitude is being used. Later the swapped set gets worse than the original, so phase has entered.

Read panel (g) for size as well as order. The swapped-phase loss still falls a long way, and the swapped samples keep the label sign of their amplitude. Amplitude remains the larger cue to the end of training. Phase is real but secondary in this experiment.

## Technique 1: the Fourier data model

**The problem.** To prove anything about learning from phase, you need data where the label lives *only* in the phase. Real images do not offer that switch.

**The analogy.** Think of two radio stations with identical volume on every frequency. You can tell them apart only by the timing between the waves.

**The mechanism.** Class $y=-1$ is plain Gaussian noise $z \sim \mathcal N(0, \Sigma)$ with a circulant covariance $\Sigma \in \mathbb R^{N\times N}$. Class $y=+1$ starts from the same noise, then distorts the phase at one chosen frequency $k_0$ (and its mirror $N-k_0$, so the signal stays real):

$$
\psi_{k_0} = \phi_{k_0} + \varepsilon \sin(\phi_{k_0}) + U, \qquad U \in \{0, \tfrac{\pi}{2}, \pi, \tfrac{3\pi}{2}\} \text{ uniformly at random.}
$$

Here $\phi_{k_0}$ is the original uniform phase, $\varepsilon$ is the distortion strength (the experiments use $\varepsilon = 1.2$), and $U$ is a random quarter turn drawn independently of everything else. Amplitudes are untouched.

![Phase scrambling shown as three circular histograms: uniform, clumped after the sine warp, fourfold after random quarter turns](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-1.webp)

The two steps do different jobs.

- **The sine warp** makes the phase non-uniform, which makes the input non-Gaussian. A warp that ignored $\phi_{k_0}$ (a fixed offset) would change nothing, since a shifted uniform angle is still uniform.
- **The quarter turns** clean up the damage. The warp alone would break translation invariance. Adding $U$ makes $\mathbb E[e^{iU}] = \mathbb E[e^{2iU}] = 0$, which wipes out any first-order or second-order trace of the warp.

Because $\mathbb E[e^{4iU}] = 1$, the fourth order survives. That is where the signal hides.

**One correction to the proof text.** The paper's Lemma 1 shows that without $U$ translation invariance breaks, and writes the offending covariance entry as $\mathbb E[Z_{k_0}^2]\,\mathbb E[e^{2i\varepsilon f}]$, where $Z_{k_0}$ is the Gaussian coefficient and $f = \sin\phi_{k_0}$. That factorisation is not valid, because $f$ depends on the phase of $Z_{k_0}$. Also $\mathbb E[Z_{k_0}^2] = 0$ for a circularly symmetric Gaussian, so as printed the entry would vanish. My calculation of the joint average gives $\mathbb E[e^{2i(\phi + \varepsilon\sin\phi)}] = J_2(2\varepsilon)$, a Bessel function, about $0.43$ at $\varepsilon = 1.2$. The lemma's conclusion holds for the sine warp. The "generic function" wording is too broad, since a constant $f$ breaks nothing.

### What the label actually looks like in pixel space

The frequency $k_0$ corresponds to two unit vectors in pixel space, a cosine wave $u$ and a sine wave $v$. Only the projections $(u\cdot x, v\cdot x)$ differ between the classes. For a weight vector $w$, Lemma C.7 gives the fourth moment:

$$
\mathbb E[(w\cdot x)^4] = 3\,(w^\top \Sigma w)^2 + \frac{2 J_4(4\varepsilon)}{N^2}\, \mathbb E[\rho_{k_0}^4]\, \mathrm{Re}(\tilde w_{k_0}^4).
$$

Here $J_4$ is the Bessel function of order four, $\rho_{k_0}$ is the amplitude at $k_0$, and $\tilde w_{k_0}$ is the Fourier coefficient of the weight vector there. The first term is exactly what Gaussian data would give. The second term is the whole signal.

**Worked example (my calculation).** Put $w$ in the phase plane, $w = \cos\theta\, u + \sin\theta\, v$. Let $\lambda$ be the eigenvalue of $\Sigma$ at $k_0$. With the paper's unnormalised DFT, $\mathbb E[\rho_{k_0}^4] = 2N^2\lambda^2$, and $\mathrm{Re}(\tilde w_{k_0}^4) = \cos(4\theta)/4$. The excess over Gaussian is then $\lambda^2 J_4(4\varepsilon)\cos 4\theta$. Divide by $\lambda^2$ and you get the standardised fourth moment:

$$
\mathrm{kurt}(\theta) = 3 + J_4(4\varepsilon)\cos 4\theta \approx 3 + 0.378\cos 4\theta \quad (\varepsilon = 1.2).
$$

So the variance is the same in every direction of the plane, and the fourth moment wobbles between about $3.38$ and $2.62$. Note that $\lambda$ cancels. A louder mode does not make the non-Gaussian *shape* any stronger. Hold on to that for Technique 3.

![Variance stays flat across directions while the planted class fourth moment oscillates four times per turn](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-2.webp)

The choice $\varepsilon = 1.2$ puts $4\varepsilon = 4.8$ near the first peak of $J_4$, so the simulations run with close to the strongest first-peak signal. At $\varepsilon \approx 1.9$, where $J_4$ crosses zero, this fourth-order clue would disappear. That is my reading of the formula, and the paper does not sweep $\varepsilon$.

## Technique 2: the information exponent and the cubic wall

**The problem.** How many samples does online SGD need before $w$ moves off its random starting point toward $u$ and $v$?

**The setup.** One neuron $\sigma(w\cdot x)$ with $\|w\| = 1$, correlation loss $1 - y\,\sigma(w\cdot x)$, and **online SGD**: one fresh sample per step, followed by renormalising $w$ to the unit sphere. The activation $\sigma$ is assumed even, a convenience for the proof.

**The analogy.** You are searching for the lowest point of a landscape from a spot that is almost perfectly flat. The flatter the neighbourhood, the longer the gradient noise drowns the slope.

**The math.** Define the overlaps $\alpha_u = w\cdot u$ and $\alpha_v = w\cdot v$. Expanding both $\sigma$ and the likelihood ratio between the two classes in Hermite polynomials gives, for flat spectrum $\Sigma = I$:

$$
L(w) = 1 - c_1\,(\alpha_u^4 + \alpha_v^4) + c_2\,\alpha_u^2\alpha_v^2 + \text{higher order terms},
$$

where $L$ is the expected loss and $c_1, c_2$ are constants that depend on $\sigma$ and on $\varepsilon$. The lowest non-constant order is four. That order is called the **information exponent** $k^\ast$, introduced by Ben Arous, Gheissari and Jagannath. For online SGD, $k^\ast \ge 3$ means roughly $N^{k^\ast - 1}$ samples.

**The theorem.** With step size in a stated window, the paper's Theorem 3 says:

- If the number of samples satisfies $n \gg N^3\log^2 N$, SGD reaches a constant overlap with $u$ and $v$ (**weak recovery**).
- If $n \ll N^3$, the overlaps go to zero in probability.

The two bounds differ by a logarithmic factor. The lower bound is about this algorithm, spherical online SGD with this loss. It is not a statement that the information is hard to extract by any method.

**Worked example (my calculation).** A random unit vector in ${300}$ dimensions has overlap about $\sqrt{2/300} \approx 0.082$ with a two-dimensional plane, or about $1/\sqrt N$ per direction. The signal in the loss is the fourth power of that, of order $1/N^2 \approx 10^{-5}$. The paper's heuristic for the escape time is a flow $\dot\alpha_v \approx \alpha_v^5 / N$, the squared signal gradient over the gradient noise. Starting at $\alpha_v = 1/\sqrt N$ and integrating gives a time of order $N^3$, the same scaling as the theorem.

![Figure 2 from Ricci, Merger and Goldt (2026): overlap stays at its starting value under linear and quadratic sample budgets and rises only in the cubic regime](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-fig2.webp)

The simulation uses $N = 100$, the fourth Hermite polynomial as activation, and ${60}$ runs. The overlap begins near $0.13$, which matches $\sqrt{2/100} \approx 0.14$, and leaves that value only in the third panel, where the time axis is scaled by $N^3\log^2 N$.

**When the picture fails.** A method that knows the data is translation-invariant need not search all of $\mathbb R^N$. It could test the fourth moment at each of the roughly $N/2$ frequency planes. My rough estimate: at a standardised excess of $0.378$, detecting one direction at three standard errors takes about ${6000}$ samples, plus a logarithmic factor to scan all planes. So the cubic wall is a property of a dense neuron trained from a random start, not of the task. That is why it matters what architectures and data statistics do to that start.

## Technique 3: a shared loud subspace

The cubic result creates a puzzle. The texture network in Figure 1 picked up phase soon after amplitude. Where did the $N^3$ go?

**The clue is the spectrum.** Natural images have amplitudes that fall off roughly as $1/f$ with frequency $f$. A few directions are far louder than the rest. Theorem 3 assumed all directions equal.

The authors test this by editing amplitudes. Each dataset keeps the same phases.

| Condition | What is changed | Phase is the only class cue? | Spectrum |
| --- | --- | --- | --- |
| Original | nothing | no | power law |
| Flat | every amplitude set to one | yes | flat |
| Matched | class two gets class one's amplitudes, sample by sample | yes | power law |

The third row is the decisive control. Amplitudes are identical across classes, so they cannot help classify. If training is still faster than in the flat case, the spectrum's *shape* is doing the work.

![Figure 3 from Ricci, Merger and Goldt (2026): spectral densities of cotton patches and test losses for original, flat-amplitude and amplitude-matched data, including ResNet18 on ten ImageNet superclasses](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-fig3.webp)

In panels (b) to (d) the matched curve leaves the plateau before the flat one. The original data are much faster than both, as expected when amplitudes also separate the classes. The matched-versus-flat gap is modest at 8×8 and clearer at the larger sizes.

### Why a mode that cannot discriminate still helps

**The analogy.** You are looking for a faint mark somewhere on a huge dark wall. Someone shines a lamp on one small patch, and the mark is inside that patch. The lamp tells you nothing about the mark, but it changes where you look.

**The mechanism.** A neuron sees $w\cdot x$. The gradient is an average of inputs weighted by the error, so loud directions dominate it. Measured in the units the neuron actually sees, the overlap with the phase plane is not $\alpha$ but roughly $\sqrt\lambda\,\alpha/\sigma_\Sigma$, where $\sigma_\Sigma^2 = w^\top\Sigma w$ is the variance of the neuron's input. The kurtosis along $u$ did not change (Technique 1), but the random start now has a much larger *effective* overlap. That framing is mine.

**The math.** Proposition 4 generalises the loss to any circulant $\Sigma$ with eigenvalue $\lambda_{k_0}$ on the phase plane:

$$
L(w) = 1 - \lambda_{k_0}^2 \left[c_{04}\alpha_u^4 + c_{22}\alpha_u^2\alpha_v^2 + c_{04}\alpha_v^4\right]\left(c_4^\sigma + c_6^\sigma\,\frac{\sigma_\Sigma^2 - 1}{2}\right) + \text{higher order terms}.
$$

The $c_{ij}$ come from the likelihood ratio, and $c_4^\sigma, c_6^\sigma$ are Hermite coefficients of the activation. I have written the last bracket as one factor, which is how the appendix uses it. The eigenvalues of all the *other* modes enter only through

$$
\sigma_\Sigma^2 - 1 = (\lambda_{k_0}-1)(\alpha_u^2+\alpha_v^2) + \sum_m (\lambda_m - 1)(\alpha_{u^m}^2 + \alpha_{v^m}^2),
$$

where $\lambda_m$ and $(u^m, v^m)$ are the eigenvalue and wave vectors of another loud frequency. The first piece of the bracketed signal therefore carries $\lambda_{k_0}^2$. A random start has overlaps of order $1/\sqrt N$, so the leading signal scales as $\lambda_{k_0}^2/N^2$. With $\lambda_{k_0} = O(1)$ that is $1/N^2$, the flat case. With $\lambda_{k_0}\approx\sqrt N$ it is $1/N$, which behaves like information exponent two.

![Signal against overlap on log axes: the spiked spectrum lifts the same random start from one over N squared to one over N](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-3.webp)

**Worked example (my calculation).** At $N = 300$, $\sqrt N \approx 17.3$ and $\lambda^2 = 300$. The same starting weight receives a signal of about $3.3\times 10^{-3}$ instead of $1.1\times 10^{-5}$.

**When it fails.** This needs the phase information to sit inside the loud subspace. If $\lambda_{k_0}^2 = o(N)$, the paper's Remark F.8 says the rescaled drift is zero in the limit. A phase signal hidden in a quiet, high-frequency mode gets no help from loud modes elsewhere in this analysis, at least at the initial escape.

## Technique 4: the drift analysis behind the conjecture

**The problem.** With extensive eigenvalues (growing with $N$), the usual fixed-size description of SGD blows up. The expected motion per unit time diverges.

**The fix.** Zoom in on the starting neighbourhood. Following the effective-dynamics framework of Ben Arous and co-authors, define rescaled overlaps $m_u = \sqrt N\,\alpha_u$ and similar for every loud direction. These are of order one at initialisation instead of vanishing. Then take $N\to\infty$ with time measured in units of $N$ steps and see whether the drift is non-zero.

Here the authors switch to non-normalised SGD with a quartic norm penalty $\beta\|w\|^4$, to match the theorem they borrow. The resulting equations for the phase overlap and for another loud direction $m$ have the schematic form

$$
\dot m_u = c_1 m_u^3 + c_2 m_v^2 m_u + c_3 \sum_{m}(m_{u^m}^2 + m_{v^m}^2) + 4\beta\|w\|^4 m_u,
$$

with constants $c_1, c_2, c_3$, and a matching equation in which each $m_{u^m}$ is driven by fourth powers of $m_u, m_v$ multiplying $m_{u^m}$. This is equation (16) as printed. The sign convention of the drift and the grouping of terms are not consistent across the main text and appendix, so treat it as structure, not as a formula to simulate.

Two printed details in Lemma F.7 do not agree with its own proof. The lemma states a coefficient $c_6^\sigma/4$ on the loud-direction sum, while the proof ends with $c_6^\sigma/2$. The proof's finite-$N$ line also *multiplies* that sum by the cubic overlap bracket, but the limit is written as a sum of the two. My reading is that the product is intended. Neither slip changes the claim that the drift is non-zero.

**What is proven and what is not.** The population drifts are computed in Lemmas F.5 and F.7. The noise term (the "effective volatility") is not computed, because the data are non-Gaussian and no existing calculation covers them. That is why the two results are conjectures:

| Statement | Spectrum | Claim | Status |
| --- | --- | --- | --- |
| Theorem 3 | flat, $\Sigma = I$ | no recovery for $n \ll N^3$, recovery for $n \gg N^3\log^2 N$ | proven |
| Conjecture 5 | loud modes $O(1)$ | no weak recovery at linear sample size | drift argument |
| Conjecture 6 | $\lambda_{k_0}\approx\sqrt N$, others between $\sqrt N$ and $N$ | weak recovery of the whole loud subspace at quasi-linear sample size | drift argument plus simulation |

The notation for "loud" is loose. The text calls these eigenvalues extensive, "$O(N)$", yet places $\lambda_{k_0}$ at $\sqrt N$, and the proof adds the condition $\lambda_m \ll N$.

### The staircase, seen in simulation

The predicted story has two acts. First SGD finds the whole loud subspace, phase plane included. Then it discards the directions that do not help and settles on the phase plane. The sketch below is schematic, not exact geometry: an overlap of about ${0.55}$ is only partial alignment, although the middle arrow is drawn inside the disc.

![Three snapshots of one weight vector: random start, inside the principal subspace, then aligned with the phase plane](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-4.webp)

![Figure 4 from Ricci, Merger and Goldt (2026): overlap with other principal components rises then falls while phase overlap climbs to one, with the empirical loss](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-fig4.webp)

The run uses $N=300$, five other loud frequencies and ${60}$ averages. Both curves start where geometry says they should: a ten-dimensional subspace gives $\sqrt{10/300}\approx 0.18$, and the plane gives $0.08$ (my check). The other components peak near a million steps, then decay, while the phase overlap approaches one around ten million steps.

Three reading cautions, all mine.

- The loss moves only from about $1.00$ to $0.95$. The geometry changes a lot while the loss changes little.
- The caption invites a comparison with Figure 2, but the setups differ. This run uses step size $0.03/N$ against $0.001/N$ there, a factor of ${30}$, at a different $N$ and spectrum. It is not a controlled before-and-after.
- The appendix lists five eigenvalue names against six values, $N^{0.5}, N^{0.6}, N^{0.55}, N^{0.65}, N^{0.7}, N^{0.45}$. The last is below the $\sqrt N$ floor of Conjecture 6.

A cleaner scaling check sits at the end of the appendix, where only the phase mode is loud.

![Figure F.1 from Ricci, Merger and Goldt (2026): phase overlap versus steps over N log N for three dimensions, with a dashed line marking N squared](/imgs/blogs/a-fourier-perspective-on-the-learning-dynamics-of-neural-networks-from-sample-co-fig5.webp)

The curves for $N = 600, 700, 800$ rise together on the $N\log N$ axis, which supports quasi-linear weak recovery. The caption says recovery happens well before $N^2$ steps. That is true for reaching a constant overlap: the curves are around $0.4$ to $0.5$ at the dashed line. Getting close to one takes several times longer, and the three sizes are too close together to separate $N\log N$ from nearby scalings by eye.

## Results on real data, and what transfers

| Experiment | Model and training | What is shown | What it supports |
| --- | --- | --- | --- |
| Cotton vs lace, 8×8 to 32×32 | two-layer net, ${30}$ hidden, mean squared error, ${8}$ seeds | loss curves | order of onset: original, matched, flat |
| ImageNet, ten superclasses, 64×64 | ResNet18, SGD, batch ${128}$ | loss from about $2.30$ to $2.20$ | earliest descent only |
| CIFAR-100 | ResNet18, SGD and Adam, ${3}$ runs | loss from about $4.62$ to $4.50$ | earliest descent only |

Chance-level cross-entropy is $\ln 10 \approx 2.30$ for ten classes and $\ln 100 \approx 4.61$ for a hundred (my calculation). The two deep-network plots are cropped just below that. They show which dataset leaves chance first, and say nothing about final accuracy. In the ImageNet panel the flat-amplitude curve also drops past the matched one near the bottom edge, so the ordering is not stable even inside the window.

What is load-bearing and may not transfer:

- **Translation invariance.** The theory needs it exactly. Textures are a good approximation, natural photos less so.
- **A single warped frequency inside the loud set.** Real edges come from phase alignment across many frequencies.
- **One neuron.** Nothing here models how convolutions or many neurons split the work.

## Critique

**What is strong.** The data model is the best part. It gives a dial that changes higher-order statistics and provably leaves the covariance alone. The amplitude-matched control is a sharp experimental idea, and it applies to real images directly. The claim that a non-discriminative part of the spectrum speeds up discrimination is crisp and testable. The authors also label their conjectures as conjectures.

**What is weak.**

- The headline speed-up is the unproven half. Theorem 3 covers the slow case, while the fast case rests on drift without noise, under a different SGD variant.
- The abstract says the results confirm "mechanistic insights" into deep networks. No internal units, filters or representations of any trained network are examined. The mechanism is shown for a perceptron.
- The cotton phases in Figure 1(e) are visibly non-uniform at one frequency. Under strict translation invariance that histogram must be flat. A non-flat one means the data carry a mean or other low-order structure in that mode, so phase swapping may change more than higher-order statistics. The Figure 1 methods do not mention mean subtraction, although the ImageNet setup does.
- The edited images also differ in how they look. Flattening amplitudes whitens an image and boosts high frequencies. The paper normalises the inputs, but conditioning changes alone can speed or slow SGD.

**The ablation I would ask for.** Sweep the single variable the theory names. Keep the phase warp fixed, set $\lambda_{k_0} = N^{a}$ for several exponents $a$, and measure the recovery time against $N$ at the *same* step-size rule. Then move $k_0$ outside the loud set while keeping other modes loud. The theory predicts no early help in that case.

**What would change my mind.** If matched-amplitude data trained no faster than flat data once both were given the same input conditioning and a tuned learning rate, I would read Figure 3 as an optimisation-conditioning effect rather than a phase-discovery effect. In the other direction, a volatility calculation that turns Conjecture 6 into a theorem would settle the theory side.

## What I take from it for interpretability

The useful lesson is about *order of acquisition*. What a network learns early is set by statistics that are both loud and low-order. In this model, a higher-order feature can come early if it rides on directions that are already loud. When you probe checkpoints and find that some feature appears late, this suggests checking where it sits in the input spectrum before concluding that it is intrinsically complex.

For related reading on this site, the post on [feature learning beyond the lazy-rich dichotomy](/blog/paper-reading/ai-interpretability/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g) looks at learned structure through representation geometry. The primer on [concentration inequalities and sample complexity](/blog/trading/math-for-quants/concentration-inequalities-sample-complexity-math-for-quants) covers the basic question of how many samples it takes to see a small effect through noise.

## References

- Fabiola Ricci, Claudia Merger, Sebastian Goldt. *A Fourier perspective on the learning dynamics of neural networks: from sample complexities to mechanistic insights.* ICML 2026. Read as [arXiv:2605.16913v1](https://arxiv.org/abs/2605.16913).
- [ICML 2026 poster page](https://icml.cc/virtual/2026/poster/64045).
- G. Ben Arous, R. Gheissari, A. Jagannath. *Online stochastic gradient descent on non-convex losses from high-dimensional inference.* JMLR 2021.
- G. Ben Arous, R. Gheissari, A. Jagannath. *High-dimensional limit theorems for SGD: effective dynamics and critical scaling.* NeurIPS 2022.
