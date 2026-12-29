---
title: "How a Vanilla RNN Fakes a Hidden Markov Model: Noise, Orbits and Kick Neurons"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a small ReLU network learns discrete, random-looking state switching from continuous dynamics, what its kick-neuron circuit does, and why one scaling claim does not survive the released code."
tags: ["paper-reading", "mechanistic-interpretability", "rnn", "hidden-markov-models", "dynamical-systems", "computational-neuroscience", "stochastic-resonance", "causal-intervention", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Mechanistic Interpretability of RNNs emulating Hidden Markov Models"
  authors: "Elia Torre, Michele Viscione, Lucas Pompe, Benjamin F. Grewe, Valerio Mante"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2510.25674"
---

> [!tldr]
> - Small vanilla ReLU networks, fed only random Gaussian noise, learn to produce symbol streams with the statistics of a hidden Markov model (HMM).
> - They do **not** build one attractor per hidden state. With the input off, activity falls to a single fixed point. With noise on, it circles a closed orbit with slow "clusters" and fast "transitions".
> - The authors trace the switching to two small groups of **kick neurons** plus two larger noise-integrating groups, and test this with ablations and boosting.
> - The most surprising part is that a discrete, random-looking latent variable comes out of smooth, deterministic recurrence plus input noise.
> - Where to be careful: the claim that orbit radius grows linearly with input *variance* appears to be a standard-deviation sweep in the released code, and a network with no bias terms cannot behave otherwise.

*The version analysed here is the NeurIPS 2025 proceedings PDF, with appendices. The arXiv listing is 2510.25674. I also read, but did not run, the authors' repository at commit 6c07489.*

## The puzzle: discrete states, continuous neurons

Neuroscientists often describe free behavior (grooming, turning, running) with an HMM. The animal is in one of a few hidden states, each state emits observable actions with some probability, and now and then the state flips at random.

Recurrent neural networks (RNNs) are the other standard tool. An RNN keeps a vector of numbers, the hidden state, that moves smoothly through a high-dimensional space. Nothing in it says "you are in state 2".

So can a continuous system produce discrete, random switching? And if it can, what does it build inside to do it? The paper answers the first question by training, and the second by reverse-engineering.

The obvious guess is a landscape with one valley per hidden state, where noise occasionally kicks the ball over a ridge. That is not what the trained networks do.

## The setup: fit a network to an HMM

### The target processes

The targets are three families of HMMs, all emitting symbols from an alphabet of three. The **linear chain** has ${2}$ to ${5}$ hidden states in a row, and the chain can only stay or step to a neighbor. The **fully connected** model has three states that can all reach each other. The **cyclic** model has four states in a two-way ring.

The linear chain is the clever design choice. Adding states cuts the same range of emission behavior into finer slices, so you can watch the network cope as a discrete problem becomes almost continuous. For state $i$ out of $M$, with position $\alpha_i = (i-1)/(M-1)$, the emission vector and the neighbor-step probability are

$$
e_i = \big((1-\varepsilon)(1-\alpha_i),\ \varepsilon,\ (1-\varepsilon)\,\alpha_i\big), \qquad q_M = \rho^{1/(M-1)}, \qquad \rho = 0.05, \ \varepsilon = 0.01 .
$$

Here $e_i$ lists the probabilities of the three symbols, $q_M$ is the probability of moving to each neighbor, and $\rho$ is the probability of crossing the whole chain in $M-1$ consecutive steps. End states stay put with probability $1-q_M$ and interior states with $1-2q_M$.

One small inconsistency: the text says $P(o_t=1)=\varepsilon$, but in the vector above the constant entry is the middle one. It reads like a zero-indexed alphabet in a one-indexed sentence, and it changes nothing about the experiments.

Holding $\rho$ fixed has a side effect that the paper does not stress. Plugging $M$ into the formulas (my computation) gives interior states that barely persist in the long chains.

![Heatmaps of the transition matrices of the two to five state linear chain HMMs, showing that interior states stay put less often as the chain gets longer](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-2.webp)

*Author-computed from the paper's formulas. At five states an interior state stays with probability of about 0.05 and moves otherwise.*

So "more states" here means both finer emissions and a faster-moving latent variable. That matters later, when the paper reports that the network adds no new slow regions for longer chains.

### The network and the loss

The network is a plain Elman RNN. At each step it reads fresh Gaussian noise $x_t \sim \mathcal N(0, I_d)$, updates its state $h_t$ and reads out three logits $y_t$:

$$
h_t = \mathrm{ReLU}\!\left(h_{t-1}W_{hh}^{\top} + x_t W_{ih}^{\top}\right), \qquad y_t = h_t A^{\top}.
$$

$W_{hh}$ is the recurrent weight matrix (hidden to hidden), $W_{ih}$ maps the noise in, and $A$ is the readout. Hidden sizes are 50, 150 or 200, and noise dimension $d$ is 1, 10, 100 or 200. The released configuration switches off every bias term, both in the recurrence and in the readout. Remember that, because it matters a great deal further down.

To emit a symbol, the network adds Gumbel noise to the logits and takes a soft-max, the standard [Gumbel-Softmax](https://arxiv.org/abs/1611.01144) trick. The point is that sampling a category is not differentiable, while this relaxation lets gradients through. The code uses the hard, straight-through variant, so the forward pass emits a one-hot vector.

Note where the randomness enters. The input noise is **not** aligned to any target sequence. No step of the noise is supposed to produce any particular symbol. The network has to treat it as fuel.

That rules out an ordinary per-step loss. Instead, the training compares two *sets* of sequences: a batch from the network and a batch from the HMM. The tool is the Sinkhorn divergence, a smoothed optimal-transport distance:

$$
S_\varepsilon(P,Q) = \mathrm{OT}_\varepsilon(P,Q) - \tfrac12\,\mathrm{OT}_\varepsilon(P,P) - \tfrac12\,\mathrm{OT}_\varepsilon(Q,Q).
$$

$P$ and $Q$ are the network's and the HMM's sequence distributions, and $\mathrm{OT}_\varepsilon$ is the cost of the cheapest soft matching between samples, with smoothing strength $\varepsilon$ (a different $\varepsilon$ from the emission constant). The two self-terms remove the bias the smoothing would otherwise add, so identical distributions score zero.

**Tiny example.** Suppose each batch holds two length-three sequences. The network outputs `1 1 3` and `3 3 3`, the HMM gives `3 3 3` and `1 1 1`. The cheapest pairing matches the two `3 3 3` sequences at zero cost and pairs `1 1 3` with `1 1 1`, which differ in one position. The loss is small although no sequence was asked to match "its own" partner.

In the released code each sequence is flattened into one long vector and passed to the `geomloss` library with blur 0.3. So the loss can only see differences that survive flattening and matching across 4096 sequences.

### Does it work?

The appendix sweeps 48 configurations for the linear chains, three seeds each (144 models), plus six models for the other two families. Only seeds that converged were kept for analysis, and the paper does not say how many were dropped. Sequence lengths differ by target: 100 steps for the two-state chain, 30 to 40 for the rest.

Four statistics are compared: distance between matched sequences, the ${3}\times{3}$ matrix of symbol-to-symbol transitions, symbol frequencies, and volatility (how often the output changes). The results are shown as heatmaps and curves, not tables of numbers. Larger noise dimension helps, hidden size above 150 barely does, and all later analysis uses hidden size 150 with $d = 100$.

| Question | What the paper reports | How much to trust it |
| --- | --- | --- |
| Do RNNs match HMM emission statistics? | Yes, near the HMM-versus-HMM baseline | Figures only, converged seeds only |
| What helps most? | Noise dimension of 100 or more | Consistent across the sweep |
| Does size matter? | Little beyond 150 units | Consistent |
| Which models are dissected? | Hidden 150, noise 100 | One configuration |

To get a feel for the numbers, take the two-state chain. The hidden state flips with probability 0.05, so it dwells for about 20 steps on average. The observed symbol changes more often, because of the one percent emission of the middle symbol. I compute a change rate of about 0.069 per step.

## Global dynamics: a fixed point that becomes a loop

First the authors project the 150-dimensional state onto its two main directions with principal component analysis (PCA) and watch it move.

![Before and after sketch of the state space: with no input all trajectories fall to one point, with noise the activity circles a closed loop with two slow clusters](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-1.webp)

*Schematic of the two regimes. The paper's own projections follow.*

**With the input switched off**, every random starting state slides to the same single point. There is no second valley for the second hidden state. (With no biases, the zero vector is automatically a fixed point; what training controls is whether it attracts.)

**With noise on**, the state no longer settles. It travels around a closed loop in one direction, lingering in slow patches and crossing the gaps quickly. Each slow patch corresponds to a different favored output.

![Figure 3 from Torre et al. (2025): latent trajectories of networks trained on a two-state and a three-state fully connected HMM, without and with input noise](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-fig1.webp)

*Figure 3 of the paper. Panels B and F show the collapse without input, C and G the orbits under noise, and H to J split the three-state network into pairwise loops.*

Two observations about richer targets are worth keeping. For longer chains, the network does **not** add more slow patches. It instead tilts the readout directions relative to the loop's plane, so the same two-patch loop yields finer emission mixtures (their Figure 25). For the fully connected and cyclic targets, it builds several loops, each joining one pair of slow patches.

That second point is the paper's composition claim: one motif, copied once per pair of states. It is a tidy story, supported by a second PCA restricted to each pair of clusters.

## How the loop appears during training

The authors also track the dynamics across epochs, which is the most convincing evidence that the loop is learned and not an accident of the initial weights.

First the network sits on a single stable fixed point. Then, for a short window, it becomes unstable. Then it settles into the orbit. The loss curve shows a matching second drop (the appendix calls it double descent), and the average switching rate falls from a high value to a steady one near 0.05.

![Figure 4 from Torre et al. (2025): dynamics across training epochs, the switching rate, the fraction of unstable and complex eigenvalues, and the second-order perturbation vector](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-fig2.webp)

*Figure 4 of the paper. In panel B the rate between clusters settles near the hidden-state flip rate of the target.*

That settling value is a nice detail. The network's *dominant logit* switches at about the rate of the HMM's **hidden** state, not the noisier output rate. The extra symbol noise can then come from sampling.

### Reading the eigenvalues

To see why the fixed point gives way, linearize. The Jacobian $J_t$ says how a tiny nudge to $h_{t-1}$ changes $h_t$:

$$
J_t = D_t\,W_{hh}, \qquad D_t = \mathrm{diag}\big(\mathbf 1[z_t > 0]\big),
$$

where $z_t$ is the input to the ReLU and $D_t$ switches each unit's row on or off (written here in column form; the paper uses the transposed convention). A nudge grows if an eigenvalue $\lambda$ of $J_t$ has $|\lambda| > 1$.

The authors apply a Möbius map so the boundary becomes the more familiar vertical axis:

$$
\mu(\lambda) = \frac{1+\lambda}{1-\lambda} \quad \text{(as printed)}, \qquad \text{intended: } |\lambda| > 1 \iff \mathrm{Re}\,\mu > 0 .
$$

**Worked example.** For $\lambda = 0.5$, a contracting mode, the formula gives $\mu = 3$, which is positive. In fact this map sends the inside of the unit circle to $\mathrm{Re}\,\mu > 0$, the reverse of the intended equivalence and of the paper's appendix table.

The released analysis code uses $(\lambda - 1)/(\lambda + 1)$ instead, which does give a positive real part exactly when $|\lambda| > 1$. So the appendix formula is a typo, and the equivalence holds for the code's version. The qualitative pattern (more expanding directions near the kick zones) is what the paper relies on.

## Local dynamics: clusters, kick zones, transitions

The global picture says there is a loop. To understand the switching, the authors run short rollouts from many points on it and measure the **residency time** (RT): the average number of steps before the dominant logit changes.

| Zone | Residency time | Logit gradient flips | Expanding directions | Role |
| --- | --- | --- | --- | --- |
| Cluster | more than 8 steps | about 5 to 20 | essentially none | stable mixture of outputs |
| Kick zone | 2 to 8 steps | about 2 to 4 | a few | pushes the state away |
| Transition | under 2 steps | under 1 | few | nearly deterministic flight |

The "logit gradient flips" column counts how often the leading logit's direction of change reverses before the winner changes. Many reversals means jittering in place, and very few means directed motion.

![Figure 5 from Torre et al. (2025): residency time map, sign-change histogram, unstable directions per zone, and noise resampling tests](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-fig3.webp)

*Figure 5 of the paper. The bar chart shows expanding directions peaking in the kick zone, though clusters and transitions are small but not zero.*

The noise test in panel B is the cleanest part. Start 30 trajectories at one point and vary how much of the future noise is resampled, from none ($\gamma = 0$) to all ($\gamma = 1$).

Started in a cluster, the paths fan out: some cross the kick zone and some fall back. Started mid-transition, they stay bundled whatever the noise does. So noise decides *when* to leave, and the recurrence decides *where* to go.

The paper contradicts itself here: the body text says this sensitivity figure is for the two-state network, while the caption says panels A and B come from the five-state one. The appendix repeats the test for every chain length with the same pattern, so the conclusion holds either way.

## The circuit: kick neurons and integrators

Next the authors look for single units behind the zones. They find two groups of three neurons each with a distinctive profile. Their pre-ReLU value is strongly negative inside one cluster, hovers around zero in the kick zone, and turns positive during the flight and afterwards.

![Schematic time trace of one kick neuron: pre-activation hovers near the ReLU threshold in the kick zone, then fires during the transition](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-4.webp)

*Schematic of the mechanism, not data from the paper. Near the threshold, small noise decides whether the gate opens.*

This is a clear use of the ReLU as a gate. Deep below zero, noise cannot move the unit's output at all. Near zero, the same noise can open it, and once open, the unit's excitatory partners take over.

The weight matrix shows the organization. Within a triplet the weights are positive and across triplets negative. Each of the two larger integrator groups excites itself, inhibits the other group, and drives one triplet while suppressing the other.

![Figure 6 from Torre et al. (2025): recurrent weights among kick neurons, from integrating populations to kick neurons, and within the populations, plus the circuit diagram](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-fig4.webp)

*Figure 6 of the paper. Red is excitation and blue inhibition.*

One caution on the middle panel, which I found by reading the code. The integrator groups are chosen by multiplying each unit's mean weight into the two kick triplets and keeping the 70 units with the most negative product, then sorting them by weight. So "each population excites one triplet and inhibits the other" is true **by construction** for that panel.

The within-group and between-group pattern in the right-hand panel is not forced by the selection, so it is the more informative evidence. The paper describes the two groups as "comprising ∼ 70 neurons", and in the code that is the total kept.

### Causal tests

Correlations in weights are not proof of function, so the authors intervene. A factor $\mu$ scales either the kick neurons' activity or the noise-drive from an integrator group (this $\mu$ is unrelated to the Möbius map above):

- $\mu = 0$ ablates.
- $\mu = 1$ is the untouched network.
- $\mu = 2$ doubles.

![Figure 7 from Torre et al. (2025): trajectories under ablation and boosting of kick neurons and integrator inputs, with counts of critical eigenvalue pairs](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-fig5.webp)

*Figure 7 of the paper. Blue paths (ablated) stay trapped in one cluster. Red paths (boosted) overshoot.*

The trajectory panels are striking. Silencing a kick triplet, or cutting the noise into its integrator group, traps the state where it is. The matching manipulation on units outside those groups leaves switching intact. Doubling makes the state overshoot the far cluster.

The text then says ablation removes the "critical pairs" of eigenvalues (complex pairs near the stability boundary) and returns the network to a single fixed point. In the plot, the count drops from about 7 to 10 down to roughly 3 to 4, with wide error bars, not to zero. These are values read by eye. The trapping is visible, but the eigenvalue claim is stated more strongly than the plot shows.

## Stochastic resonance, and a problem with it

The authors name the mechanism. In **self-induced stochastic resonance** (SISR), a system with a slow and a fast part is driven by weak noise, with no periodic input. The noise pushes the fast part off its slow path, which launches a deterministic excursion, and the excursions come out surprisingly regular. Here the integrators are the slow part and the kick neurons the fast one.

The analogy is reasonable as a description of the zones. A central part of SISR, though, is that the *noise strength* sets the timing. The paper says so for its network: the period is governed by "the interplay between noise variance and slow integration dynamics". It also reports that orbit radius grows linearly with input variance, explained by a second-order perturbation argument.

This is where I disagree, and the argument is short. The network has no bias terms, and ReLU satisfies $\mathrm{ReLU}(cz) = c\,\mathrm{ReLU}(z)$ for any $c > 0$. Start from $h_0 = 0$ and scale every input by $c$. Then

$$
h_1(c) = \mathrm{ReLU}\!\left(c\,x_1 W_{ih}^{\top}\right) = c\,h_1(1), \qquad \text{and by induction} \quad h_t(c) = c\,h_t(1).
$$

Scaling the noise standard deviation by $c$ therefore scales the whole trajectory by exactly $c$. Two things follow, both my own derivation:

1. Orbit radius is proportional to the **standard deviation** $\sigma$, so it grows like the square root of the variance $\sigma^2$.
2. The argmax of the logits does not change at all under positive scaling. So the sequence of dominant-logit clusters, and its switching rate, is **independent of the input noise level** for the same noise draws.

The sampled symbols do change, because Gumbel noise is added at a fixed scale and larger logits sample more sharply. But the loop's timing does not.

So how did the paper find linear growth? In the released variance-sweep script, the list `[0.1, 1.0, 2.0, 3.0, 4.0]` is called `variances` and then passed to `torch.normal` as `std=var`. If the figures were made that way, the values labelled as variances are standard deviations, and linear growth is just what the scaling rule requires.

![Line chart comparing two readings of the orbit radius sweep: linear growth if the values are standard deviations, square-root growth if they are variances](/imgs/blogs/mechanistic-interpretability-of-rnns-emulating-hidden-markov-models-3.webp)

*Author-computed from the scaling rule. The paper's labelled values behave like the straight line.*

The caveat: I read one commit and did not run it or load their trained weights, so the figures could come from a different script. The scaling argument itself does not depend on the code beyond the missing biases.

If it holds, the orbit-versus-variance result carries no information about training, since any untrained network of this form obeys it too. The second-order perturbation story also loses its motivation, because ReLU scaling is exactly first order in $\sigma$. And the network cannot be using noise amplitude to set its switching period, although it certainly uses noise *draws* to decide when to switch.

## What is load-bearing, and what might not transfer

The mechanism rests on a few choices that are easy to miss:

- **Continuous noise input.** The randomness is external and fresh each step. A biological or modeling system with a different noise source may not behave the same way.
- **No biases.** This makes the zero state a fixed point and makes the dynamics scale-free. Adding biases could create real extra attractors, or noise-level-dependent timing.
- **Symmetric targets.** All HMMs studied have symmetric transitions and emissions, which the authors themselves list as a limitation.
- **Distribution-level loss.** The network only has to match sequence statistics, so any mechanism with the right statistics is acceptable.

The paper mentions preliminary analyses on animal behavior suggesting the motif generalizes. No results are shown, so I would treat that as a hypothesis.

## Critique: what would change my mind

**What is strong.** The pipeline is a neat way to study stochastic computation in an RNN with known ground truth. The progression from global loop to zones to units to intervention is a model of how to reverse-engineer a small network, and the trapping under ablation is a real causal effect.

**What is weaker.**

- The mechanistic sections lean on one configuration, mostly the two-state chain, with "results for the others in the appendix" mostly as matching pictures. There is no count of how often the kick-triplet structure appears across seeds.
- The integrator definition builds in part of the pattern it is used to show.
- There is no quantitative fit of the HMM's dwell-time distribution. A two-state HMM has geometric dwell times (memoryless), while a loop with an integrator tends to produce more regular periods. Matching a switching *rate* is not matching a distribution. I would expect the biggest mismatch here, and the reported statistics would be fairly blind to it.
- No baseline: an untrained or partially trained network should be run through the same zone analysis.

**What would change my mind.** I would drop my scaling objection if a sweep with inputs drawn at true variance ${4}$ (standard deviation ${2}$) showed an orbit about four times wider than at variance ${1}$. I would be convinced about the composition claim if the dwell times of the emitted states matched the geometric law of the HMM, and if the kick-circuit were recovered automatically in most seeds by a criterion that does not use the kick weights to pick the integrators.

## Where this sits

Other work has studied how networks carry an HMM's state. A transformer trained on HMM data can lay out its belief over hidden states geometrically, as covered in [constrained belief updates](/blog/paper-reading/ai-interpretability/constrained-belief-updates-explain-geometric-structures-in-transformer-represent) and [belief-state geometry](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream). Those models are *predictors*: they read the observations and infer the state.

The network here is a *generator*. It gets no observations at all and has to make the state flips itself. That explains why it needs noise as raw material, and why its solution looks like an oscillator and not a belief simplex.

The practical lesson for interpretability is modest and useful. Discrete-looking behavior does not imply discrete attractors. Check the autonomous dynamics and the driven dynamics separately, and check any scaling claim against symmetries the architecture already has.

## References

- Torre, Viscione, Pompe, Grewe, Mante. *Mechanistic Interpretability of RNNs emulating Hidden Markov Models.* NeurIPS 2025. [arXiv 2510.25674](https://arxiv.org/abs/2510.25674), [proceedings PDF](https://papers.neurips.cc/paper_files/paper/2025/file/df4ecbfc2630d753bec032f9680c76f2-Paper-Conference.pdf).
- Code: [github.com/EliaTorre/hmmrnn](https://github.com/EliaTorre/hmmrnn) (read at commit 6c07489).
- Jang, Gu, Poole. [Categorical reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144).
- On this site: [constrained belief updates](/blog/paper-reading/ai-interpretability/constrained-belief-updates-explain-geometric-structures-in-transformer-represent), [belief-state geometry in the residual stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream).
