---
title: "The String Method for Diffusion Models: Why the Most Likely Path Between Two Images Is a Cartoon"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Moreau, Coeurdoux, Ferre and Vanden-Eijnden borrow the string method from computational chemistry to trace paths through a pretrained diffusion model's learned landscape, why minimum energy paths pass through cartoonish likelihood maxima, and how finite-temperature principal curves stay in the typical set."
tags: ["paper-reading", "interpretability", "string-method", "diffusion-models", "minimum-energy-path", "principal-curves", "typical-set", "representation-geometry", "protein-conformations", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Probing the Geometry of Diffusion Models with the String Method"
  authors: "Elio Moreau, Florentin Coeurdoux, Grégoire Ferre, Eric Vanden-Eijnden"
  venue: "ICML 2026 (read from arXiv 2602.22122v1)"
  url: "https://arxiv.org/abs/2602.22122"
---

> [!tldr]
> - **Claim.** A pretrained diffusion or flow model already contains an energy landscape: its score is the negative gradient of $V_t = -\log \rho_t$. The authors adapt the *string method*, a decades-old tool for finding transition paths between molecular states, so it runs on that learned score with no retraining.
> - **Three regimes.** By changing one velocity field you get pure transport (smooth morphs with no geometric meaning), minimum energy paths (the maximum-likelihood route, through saddle points), or finite-temperature principal curves (paths that balance energy against entropy).
> - **The surprising result.** On ImageNet with SiT-XL/2, the maximum-likelihood path between two beaver photos passes through an almost single-colour blob. Likelihood along that path climbs far above every real validation image. Principal curves at temperature near 1 give realistic morphs instead, with likelihood back in the range of real data.
> - **Where it is thin.** The evidence is qualitative: no realism metric, no comparison with slerp or DiffMorpher, and the protein section mostly computes MEPs rather than the principal curves its motivation promises. Several captions and one hyperparameter range contain clear typos.

Diffusion models are usually studied one sample at a time. You draw noise, integrate, and inspect the image that falls out. That tells you what the model can produce, but not how its learned distribution is *shaped*: where the modes are, how high the barriers between them are, and whether two samples sit in one connected region or two.

This paper pins a chain of images to two endpoints and lets the learned score pull on it. The curve it settles into depends on how you let it settle, and the difference between two of those answers explains why the images a diffusion model rates as most likely look like cartoons.

I read the arXiv v1 (2602.22122, February 2026); I did not find a separate camera-ready PDF, so every number below comes from that version. Numbers I computed myself are marked *author-computed*.

![Figure 1 from Moreau et al. (2026): the likelihood-realism paradox. Left, a schematic in which the MEP (green) cuts through the yellow high-likelihood region while the principal curve (red) stays among the blue data points. Right, real images: endpoints 1 and 2, the principal-curve midpoint 3 (realistic), and the MEP midpoint 4 (a cartoon).](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-fig1.webp)

## The setup: a diffusion model is an energy landscape you can only touch through its gradient

Start with what a diffusion or flow-matching model actually learns. There is a time-dependent density $\rho_t(x)$ that runs from a simple Gaussian $\rho_0$ at $t = 0$ to the data density $\rho_1$ at $t = 1$. The network learns either a velocity field $b_t(x)$ or a score $s_t(x) = \nabla \log \rho_t(x)$, and the two are linked in closed form for a given interpolation schedule.

Sampling integrates the general forward SDE the paper writes as its Equation 1:

$$
dx_t = \underbrace{b_t(x_t)\,dt}_{\text{transport}} + \underbrace{\gamma_t^2 s_t(x_t)\,dt}_{\text{score correction}} + \underbrace{\sqrt{2}\,\gamma_t\,dW_t}_{\text{noise}}
$$

Here $x_t \in \mathbb{R}^d$ is the sample at time $t$, $\gamma_t \ge 0$ is a tunable volatility, and $W_t$ is a Brownian motion. Setting $\gamma_t = 0$ gives the deterministic probability flow ODE. Any $\gamma_t \ge 0$ preserves $\rho_t$, because the score drift and the noise cancel in the Fokker-Planck flux (the paper checks this in Appendix A.2).

The key move is a renaming. Define the energy $V_t(x) = -\log \rho_t(x)$. Then $s_t = -\nabla V_t$. You cannot evaluate $V_t$ itself, since the model never outputs a normalized density, but you can evaluate its gradient anywhere. The string method from chemistry needs exactly that: forces, not energies.

There is a catch the authors are careful about. The score is trained by denoising, which needs noise in the signal. As $t \to 1$ the noise vanishes and the estimate degrades, so you cannot simply run Langevin dynamics on $s_1$ and call it the data landscape. Their Figure 3 makes this concrete on a toy problem: MLPs (hidden sizes 512, 1024, 512, ten models per dimension) learn a two-Gaussian mixture in 2, 8 and 20 dimensions, and the relative score error rises sharply near $t = 1$. The whole method is built to lean on intermediate times, where the score is reliable.

## Technique 1: the string method, a chain that slides without bunching

**The problem.** You want a *curve* between two points that respects the landscape, not a straight line through it. Moving each point along the force independently does not work: every point slides into the nearest basin and the chain collapses onto two clumps.

**The analogy.** Think of a bead necklace draped over hilly terrain, with both clasps nailed down. Gravity pulls each bead downhill. A rule says the beads must stay evenly spaced along the thread. The necklace ends up lying along a valley floor between the two nails, instead of every bead pooling in the deepest pit.

**The mechanism.** The paper's Equation 2 evolves a curve $\varphi_t(s)$, with $s \in (0,1)$ indexing position along the curve:

$$
\dot{\varphi}_t(s) = v_t\big(\varphi_t(s)\big) + \lambda_t(s)\,\partial_s \varphi_t(s)
$$

The symbols: $v_t$ is whatever velocity field you choose (this choice defines the three regimes below), $\partial_s \varphi_t$ is the tangent to the curve, and $\lambda_t(s)$ is a Lagrange multiplier that slides points along the tangent so the spacing $|\partial_s \varphi_t(s)|$ stays constant in $s$. The endpoints $\varphi_t(0)$ and $\varphi_t(1)$ follow the plain probability flow $\dot{\varphi}_t = b_t(\varphi_t)$, so they land exactly on the two chosen data points at $t = 1$.

In practice nobody computes $\lambda_t$. The string is discretized into $N + 1$ images $\varphi^{(0)}, \dots, \varphi^{(N)}$, and each step alternates two moves. First, evolve: $\varphi^{(i)}_{t+\Delta t} = \varphi^{(i)}_t + \Delta t\, v_t(\varphi^{(i)}_t)$ for every interior image. Second, reparametrize: compute cumulative arc length, fit a spline through the images, and re-sample it at equal spacing.

![One step of the string method: start with equal spacing, evolve each interior point along its velocity (points bunch toward high density), then reparametrize so spacing is restored while the path shape is kept.](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-3.webp)

**A worked micro-example** (*author-computed*). Take four points on a line after an evolve step, at positions 0, 1, 1.5 and 4. Cumulative arc lengths are 0, 1, 1.5, 4, so the normalized parameters are 0, 0.25, 0.375, 1. Re-sampling at the uniform parameters 0, 1/3, 2/3, 1 places the points at 0, about 1.33, about 2.67 and 4. The two middle points were bunched near the left; now they are evenly spread along the same path. On a curved path the spline does the same thing in $d$ dimensions.

**When it fails.** Reparametrization only redistributes points along the current curve. If the initial string lies in the wrong basin, the method cannot jump it to a better one; it relaxes locally. The authors hit this on proteins and fix it with a better initialization (more below).

**Initialization.** For a variance-preserving schedule, Gaussian noise of dimension $d$ concentrates near a sphere of radius about $\sqrt{d}$. So the paper starts from the spherical arc $\varphi_0(s) = z_0 \cos(\pi s/2) + z_1 \sin(\pi s/2)$, where $z_0$ and $z_1$ are obtained by integrating the probability flow backward from the two target images.

## Technique 2: three choices of velocity, three different questions

Everything interesting lives in the choice of $v_t$. The paper builds the three choices as a ladder, each fixing a defect of the one before.

### Pure transport ($\gamma_t = 0$)

Set $v_t = b_t$. The string is just the initial arc of noise pushed through the flow. You get a continuous morph, and every individual frame is a typical sample of $\rho_t$. The defect is that the path has no intrinsic meaning: start from a different arc and you get a different path. 

### Minimum energy paths ($\gamma_t \gg 1$, $T = 0$)

Add the score: $v_t = b_t + \gamma_t^2 s_t = b_t - \gamma_t^2 \nabla V_t$. When $\gamma_t$ is large, the score term dominates and relaxes the string toward high density much faster than $V_t$ itself changes with $t$. The string therefore sees a quasi-static landscape at each moment, which is the classical string method. It converges to a minimum energy path, defined in the paper as a curve where the force has no component across the path:

$$
\big[\nabla V(\varphi^*(s))\big]^{\perp} = -\big[s(\varphi^*(s))\big]^{\perp} = 0 \quad \text{for all } s \in [0,1]
$$

Here $[\cdot]^{\perp}$ is the component perpendicular to the tangent $\partial_s \varphi^*$. In words, the path runs along valley floors and crosses ridges at their lowest points, the saddles. Because $V = -\log \rho$, minimum energy is maximum likelihood: an MEP is the most likely route between the two endpoints.

### The likelihood-realism paradox

High density is not where probability mass lives in high dimensions. Mass is density times volume, and the volume of a thin shell at radius $r$ grows like $r^{d-1}$. For a standard Gaussian, the mass per unit radius is

$$
p(r) \;\propto\; r^{\,d-1}\, e^{-r^2/2}
$$

The density factor $e^{-r^2/2}$ peaks at the mode, $r = 0$. The volume factor $r^{d-1}$ is zero there. Their product peaks at $r = \sqrt{d-1}$. This shell is the typical set, and the paper's footnote states the Gaussian version: the density is maximal at the origin, but samples sit near radius $\sqrt{d}$.

![Where the mass is: probability mass per unit radius for a standard Gaussian in 2, 20 and 200 dimensions, each curve normalized to peak 1. The density is highest at the mode, yet for 200 dimensions almost no mass lies near it; mass peaks near the square root of d.](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-2.webp)

Put numbers on it (*author-computed*). The peaks above sit at radius 1.0, about 4.4 and about 14.1 for 2, 20 and 200 dimensions. The SiT latent in this paper is ${4 \times 32 \times 32}$, so $d = 4096$ and typical noise has norm about 64. The log density at the origin exceeds the log density on that shell by $d/2 = 2048$ nats, yet essentially no sample ever lands near the origin. An image at the mode is the most likely single point and also wildly atypical.

An MEP chases density, so it walks toward modes and away from the shell. In image space, the modes of a learned density are smooth, low-detail images, because detail is what costs likelihood. That is the "cartoon" effect earlier work reported for likelihood-maximizing diffusion samples (Karczewski et al., and Guth et al., both cited as [15, 16]). The paper's claim is that the cartoon is not a model defect. It is concentration of measure doing what it always does.

![The geometry in two dimensions: the mode sits at the centre of the density rings, while samples live on a band around it. The minimum energy path between A and B dives toward the mode and picks up cartoon intermediates; the principal curve follows the band of data and stays realistic.](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-1.webp)

## Technique 3: finite-temperature strings compute principal curves

**The problem.** You want a path with geometric meaning, like an MEP, that nonetheless stays where samples live.

**The analogy.** Instead of asking "where is the lowest point along this cross-section of the valley", ask "where is the centre of mass of everything in this cross-section". In a narrow valley the two answers agree. In a wide, high-dimensional valley the centre of mass sits out on the shell, because that is where the volume is.

**The definition.** A principal curve, introduced by Hastie and Stuetzle in 1989, is *self-consistent*: each point on it is the average of the data that project onto it.

$$
\varphi^*(s) = \mathbb{E}_{\rho}\big[X \mid s^*(X) = s\big], \qquad s^*(X) = \arg\min_{s'} \lVert X - \varphi^*(s') \rVert
$$

$X$ is a random sample from $\rho$ and $s^*(X)$ is the parameter of the nearest point on the curve. The paper uses $\rho_T \propto \rho_1^{1/T}$ with $T \in [0,1]$ and fixes the endpoints to the two images $x_A$ and $x_B$. At $T = 1$ the curve averages over the real data distribution; as $T \to 0$, $\rho_T$ collapses onto its modes and the principal curve becomes the MEP. So temperature is a single dial between "most likely" and "most typical".

**The mechanism.** Discretize the curve into $N + 1$ images. The projection regions become Voronoi cells, the set of points closer to image $i$ than to any other image. Each image gets a *walker* $x^{(i)}_t$ that samples its cell with the full SDE at temperature $T$:

$$
dx^{(i)}_t = b_t(x^{(i)}_t)\,dt + \gamma_t^2\, s_t(x^{(i)}_t)\,dt + \sqrt{2T}\,\gamma_t\,dW_t
$$

Moves that would carry a walker closer to another image than to its own are rejected, which enforces the Voronoi restriction. Each image then trails the running average of its walker through an exponential moving average, $\varphi^{(i)}_{t+\Delta t} = (1 - \eta)\,\varphi^{(i)}_t + \eta\, x^{(i)}_{t+\Delta t}$ with $\eta \in (0, 1]$. Then reparametrize, as before.

Large $\gamma_t$ separates timescales: the walkers equilibrate inside their cells much faster than the landscape $V_t$ drifts, so at every instant the string tracks an approximate principal curve. The price is step size. Stability needs $\Delta t = O(\gamma_t^{-2})$, which dominates the cost; the paper suggests $N$ = 50 to 70 images and $\eta$ between 0.1 and 0.5 as a practical balance.

**A tiny example** (*author-computed*). Picture one Voronoi cell that cuts across the band in the 2D sketch above, with most of its probability on the outer arc and a sliver near the mode. At $T$ close to 0 the walker sits in the sliver, because the density is highest there, and the image is dragged inward. At $T = 1$ the walker spends most of its time on the arc, its running average lands near the arc, and the image follows. Same cell, same score, different temperature, different curve.

**Why not use the training set?** The interesting paths cross between modes, where data are scarce; the walkers generate local samples there from the learned score (Remark 2.3).

**Quenching.** Both score-driven regimes switch $\gamma_t$ off near $t = 1$, where the score is unreliable, and the endpoints always use pure transport. So interior images arrive at clean images rather than at artifacts of a bad score.

| Regime | Velocity | Geometric meaning | Accounts for entropy | Realistic frames |
| --- | --- | --- | --- | --- |
| Pure transport | $\gamma_t = 0$ | No | No | Yes |
| Minimum energy path | $\gamma_t \gg 1$, $T = 0$ | Yes | No | No |
| Principal curve | $\gamma_t \gg 1$, $T > 0$ | Yes | Yes | Yes |

This is the paper's Table 1. The "Realistic: No" for MEPs is a high-dimensional statement, as the protein results show.

## Results on ImageNet: turning the two dials

The image experiments use SiT-XL/2 at 256 by 256 resolution, with images encoded by a VAE into the ${4 \times 32 \times 32}$ latent. Two images are encoded to noise by the backward ODE, a string of $N = 71$ images is initialized on the spherical arc, and the score weight is on only for $t$ between 0.1 and 0.95. The low cutoff keeps the string on the noise sphere early on; the high cutoff avoids the degraded score near the data.

**Dial one: score weight at $T = 0$.** Figure 4 interpolates between two beaver photos for $\gamma$ = 15, 2 and ${10^{-2}}$, showing 11 of the 71 frames.

![Figure 4 from Moreau et al. (2026): effect of the score weight at zero temperature. Top row, large weight: the string passes through an almost single-colour image. Middle, moderate weight: cartoon-like frames. Bottom, small weight: realistic frames throughout. Right, log-likelihood along each string over the heatmap of ImageNet validation likelihoods.](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-fig4.webp)

At $\gamma = 15$ the maximum-likelihood frame is a nearly uniform brown field. At $\gamma = 2$ the frames are recognizably beaver-ish but smoothed into cartoons. At $\gamma = 10^{-2}$ the morph looks like photos throughout. The likelihood panel says the same thing in numbers: the large-$\gamma$ string climbs to around 15 dB per dimension, far above the band where validation images sit.

**Dial two: temperature at $\gamma = 7$.** Figure 5 repeats the experiment with the finite-temperature method at $T$ = 0.1, 0.5 and 0.9.

![Figure 5 from Moreau et al. (2026): effect of temperature at score weight 7. At low temperature the string looks like an MEP with cartoon frames; at temperature 0.9 the principal curve passes through realistic beavers, and the likelihood trace falls back toward typical values.](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-fig5.webp)

At $T = 0.1$ the result is close to the MEP. At $T = 0.5$ frames gain some detail but remain cartoonish. At $T$ near 1 the intermediates look real.

**Aggregated over many strings.** Figure 6 is the cleanest piece of evidence in the paper.

![Figure 6 from Moreau et al. (2026): histograms of log-likelihood for ImageNet validation images (blue) and for images along MEPs (orange) and finite-temperature strings at T = 0.1 (green), 0.5 (red) and 0.9 (purple). Inset: the same data on a log scale.](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-fig6.webp)

MEP frames cluster around 10 to 15 dB per dimension, a region that real images essentially never reach. As temperature rises, the string histograms slide left toward the validation distribution. One detail the text does not discuss: by my reading of the plot, the $T = 0.9$ histogram peaks slightly *below* the validation peak.

## Results on proteins: transition paths from static snapshots

Crystallography captures proteins as still frames, and molecular dynamics often cannot reach the timescales of their shape changes. A generative model trained on static structures implicitly holds a free-energy landscape, and the string method can read transition paths off it.

For adenylate kinase, using DiG (an SE(3) model trained on structures up to December 2020), the authors compute a path from the open (PDB 4AKE) to the closed (PDB 1AKE) conformation. They report that intermediates keep their secondary structure and avoid steric clashes.

For the fast-folding domains BBA and Chignolin, they use ScoreMD, which adds a Fokker-Planck regularizer so its score stays accurate near $t = 1$. That allows the classical string method at a fixed time. The landscape is rough enough that initialization matters, so they start from a pure-transport string and relax it to an MEP.

![Figure 9 from Moreau et al. (2026): BBA folding pathway. Top, structures along the two strings. Left, initial string and converged MEP projected onto the first two TICA components over a free-energy map estimated from ScoreMD samples. Right, energy profile along each path in units of kT.](/imgs/blogs/probing-the-geometry-of-diffusion-models-with-the-string-method-fig9.webp)

The energy panel is the most quantitative protein result. The pure-transport string has barriers of tens of kT above the start, while the relaxed MEP runs well below the start for most of its length, by roughly 50 to 200 kT. Here MEPs are fine: in a landscape of a few hundred coordinates the entropy effect is mild, and the paper notes that these MEPs stay physically realistic rather than cartoonish.

## What is load-bearing

Three things carry the results: a score that is good at intermediate times (quenching hides the bad end), large $\gamma_t$ with its tiny steps (the paper reports no wall-clock numbers), and the spherical-arc initialization that keeps early strings typical. Likelihoods come from the probability-flow divergence integral (Appendix A.3), so trust the *ordering* (MEP above data above high-$T$ strings) more than the absolute dB values.

## Critique

**What is strong.** The conceptual contribution is clean and, I think, correct. It reframes "why are maximum-likelihood diffusion samples cartoons" as a typical-set statement, ties it to a tool with a theory behind it, and gives a single dial ($T$) that moves between the two answers. Figure 6 backs the framing with an aggregate measurement, not just picked examples. The method needs only $b_t$ and $s_t$, so it works on any pretrained diffusion or flow model.

**What is weak.**
- *No baselines.* The related work cites linear latent interpolation, DiffMorpher and optimized latent trajectories, yet none appears in any experiment. Without them we cannot tell whether principal curves beat a well-tuned slerp in realism or smoothness.
- *No realism metric.* "Realistic" and "cartoonish" are judged by eye in every image figure.
- *Protein evidence is mostly MEPs.* The protein motivation paragraph promises principal curves that balance likelihood and entropy. BBA and Chignolin are explicitly MEPs at a fixed time, and the regime used for AdK is not stated.
- *No convergence or approximation analysis*, which the authors list as future work.

**Inconsistencies I found in v1.**
- The setup says the score weight is on "for ${0.1 \ge t \ge 0.95}$", an impossible range; it must mean ${0.1 \le t \le 0.95}$.
- Figure 4's caption says $\gamma$ moves from 15 to 2 to ${10^{-2}}$ in steps of a factor $\sqrt{10}$; those three values are not on one such grid (15 divided by $\sqrt{10}$ is about 4.7). The text also calls the likelihood plot "the left panel" when it is on the right.
- Figure 9's caption says the top row is the initial string and the MEP is drawn in green, while the legend colours the initial string purple and the converged string green, and the top row of structures is drawn in green. The body text calls the MEP yellow. At least one of these is wrong.
- The TIC projection cites reference [33], a protein-folding thermodynamics paper rather than the original TICA method.

**What would change my mind.** If a perceptual metric (say, LPIPS step smoothness plus a realism classifier) showed principal curves no better than a spherical latent interpolation, the practical case for the method would collapse to its geometric interpretation alone. Conversely, if a transition-path benchmark for a protein with known intermediates showed principal curves matching molecular dynamics better than MEPs, the protein story would become strong evidence rather than a demo.

## How this fits the geometry thread

Most posts in this geometry series study activations: subspaces, manifolds, the curvature of decision boundaries, as in [Curvature Tuning](/blog/paper-reading/ai-interpretability/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter). This paper studies the geometry of the learned output distribution, and its lesson generalizes: in high dimensions, where the score points and where samples live are different places. For diffusion internals over time, see [diffusion-time concept manifolds](/blog/paper-reading/ai-interpretability/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno); for the velocity fields this method consumes, see [flow matching and rectified flow](/blog/machine-learning/image-generation/flow-matching-and-rectified-flow) and [diffusion transformers](/blog/machine-learning/image-generation/diffusion-transformers-dit).

## References

- Elio Moreau, Florentin Coeurdoux, Grégoire Ferre, Eric Vanden-Eijnden. *Probing the Geometry of Diffusion Models with the String Method.* ICML 2026. arXiv: [https://arxiv.org/abs/2602.22122](https://arxiv.org/abs/2602.22122) (v1 read for this post). Venue page: [https://icml.cc/virtual/2026/poster/61603](https://icml.cc/virtual/2026/poster/61603)
- Weinan E, Weiqing Ren, Eric Vanden-Eijnden. *String method for the study of rare events.* Physical Review B, 2002.
- Weinan E, Weiqing Ren, Eric Vanden-Eijnden. *Finite temperature string method for the study of rare events.* Journal of Physical Chemistry B, 2005.
- Trevor Hastie, Werner Stuetzle. *Principal curves.* Journal of the American Statistical Association, 1989.
- Rafal Karczewski, Markus Heinonen, Vikas Garg. *Diffusion models as cartoonists: The curious case of high density regions.* ICLR 2025.
- Nanye Ma et al. *SiT: Exploring flow and diffusion-based generative models with scalable interpolant transformers.* 2024.
- Related posts: [Curvature Tuning](/blog/paper-reading/ai-interpretability/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter), [Diffusion-time concept manifolds](/blog/paper-reading/ai-interpretability/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno), [Flow matching and rectified flow](/blog/machine-learning/image-generation/flow-matching-and-rectified-flow)
