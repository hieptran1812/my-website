---
title: "Representational Curvature Modulates Behavioral Uncertainty: When a Bent Trajectory Means a Hesitant LLM"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How King, Fedorenko and Hosseini turn the angle between consecutive token steps in the residual stream into a predictor of next-token entropy, then push on it with trajectory-aligned perturbations and a curvature penalty during training."
tags: ["paper-reading", "interpretability", "representation-geometry", "temporal-straightening", "curvature", "uncertainty", "entropy", "gpt-2", "pythia", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Representational Curvature Modulates Behavioral Uncertainty in Large Language Models"
  authors: "Jack King, Evelina Fedorenko, Eghbal A. Hosseini"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2604.23985"
---

> [!tldr]
> - **Claim.** Feed a sentence through an LLM and the residual-stream states of consecutive tokens trace a path. Where that path bends sharply over the last few tokens, the model is less sure about the next token. Where it runs straight, the model is confident.
> - **Why it matters.** It gives the "temporal straightening" story (models straighten trajectories so they can extrapolate) its first link to token-level behavior, and it identifies a geometric handle on uncertainty that you can measure, perturb, and train against.
> - **Most surprising result.** Nudging an activation by the same amount changes entropy in a consistent direction only when the nudge lies in the plane of the token's own recent path. Random directions, random planes, and even the top principal components of all activations produce no reliable effect.
> - **Where it is thin.** The headline correlation peaks around r = 0.15, so curvature explains roughly 2% of entropy variance. The training intervention moves entropy by hundredths of a bit in a 100M-token GPT-2 Small, on a subset of sentences chosen because the penalty moved their curvature in the expected direction.

![Figure 1 from King, Fedorenko and Hosseini (2026): the residual stream as a token trajectory, the hypothesis that predictable sentences trace straighter paths with lower next-token entropy, the contextual curvature window, and the expected link between average curvature and predictivity across layers](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-fig1.webp)

Panel B is the whole thesis in one sketch. Sentence 1 is easy to predict and its internal path is nearly straight; Sentence 2 is hard and its path zigzags. The rest of the paper tests whether that cartoon survives contact with GPT-2 XL and Pythia-2.8B.

## The question: does a straight path make an easy prediction?

Predicting raw sensory input is hard because consecutive states relate nonlinearly. Pixel values across two video frames do not move along a line. Hénaff and colleagues showed in 2019 that the human visual system re-encodes natural videos so that their neural trajectories become straighter, and a straight trajectory is easy to extrapolate: you take the last step and repeat it.

Hosseini and Fedorenko carried this idea to language models in 2023. They found that curvature of token trajectories is high, near chance, in early layers, drops to a minimum in the middle layers, and drops more for predictable sentences. That is a statement about representations.

It did not show that the output depends on straightness. This paper supplies that link. The authors relate a local curvature measure to next-token entropy, which is the model's own uncertainty over its vocabulary. 

The analogy I keep in mind is a driver on a highway at night. On a straight road you can predict where the car will be in two seconds; on a mountain road you cannot.

## Technique 1: curvature as the angle between consecutive steps

**The problem.** We need a scalar that says how sharply a high-dimensional path turns at a given token. Length and speed should not matter; only direction changes should.

**The mechanism.** Take the hidden state after each transformer block. For a sequence of tokens $w_1, \dots, w_n$, write $x_k^p \in \mathbb{R}^d$ for the residual-stream activation at position $k$ in layer $p$, with $d = 1600$ for GPT-2 XL and $d = 2560$ for Pythia-2.8B. The step from token $k$ to token $k+1$ is the difference vector:

$$
v_k^p = x_{k+1}^p - x_k^p
$$

Curvature at position $k$ is the angle between two consecutive steps:

$$
c_k^p = \arccos\left( \frac{v_{k+1}^p \cdot v_k^p}{\lVert v_{k+1}^p \rVert \, \lVert v_k^p \rVert} \right)
$$

Here $\cdot$ is the dot product and $\lVert \cdot \rVert$ the Euclidean norm. Dividing by the norms removes step length, so $c_k^p$ lives in $[0^\circ, 180^\circ]$. Zero means the path continues in exactly the same direction; $180^\circ$ means it reverses.

**Worked example in 2D.** Take four points on a straight-ish path: $x_1 = (0,0)$, $x_2 = (2,0)$, $x_3 = (4, 0.5)$, $x_4 = (6, 1.5)$. The steps are $v_1 = (2,0)$, $v_2 = (2, 0.5)$, $v_3 = (2,1)$. For the first angle, $v_1 \cdot v_2 = 4$, $\lVert v_1 \rVert = 2$, $\lVert v_2 \rVert \approx 2.062$, so the cosine is ${0.970}$ and $c = 14.0^\circ$. The second angle comes out at $12.5^\circ$. Now bend the path: $x_3 = (2,2)$, $x_4 = (0, 2.5)$. The steps become $(2,0)$, $(0,2)$, $(-2, 0.5)$, and the angles jump to $90.0^\circ$ and $76.0^\circ$.

![Two trajectories drawn at the same scale: a nearly straight path with turning angles of 14.0 and 12.5 degrees and a narrow fan of plausible next states, and a bent path with angles of 90.0 and 76.0 degrees and a wide fan](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-1.webp)

The fan at the end of each path is the hypothesis, not a measurement. If the model extrapolates by repeating its last step, a straight history pins down the next state, while a zigzag history leaves many continuations equally plausible.

**What "chance level" means here (my derivation, not the paper's).** The paper says early-layer curvature sits near chance, and the plotted values hover near $120^\circ$. That number is not arbitrary. If the points $x_k$ were independent random vectors with the same isotropic spread $\sigma^2$ per coordinate, then $v_k$ and $v_{k+1}$ share the point $x_{k+1}$ with opposite signs. Their expected dot product is $-d\sigma^2$, each squared norm is about $2d\sigma^2$, so the cosine concentrates at $-1/2$ and the angle at $120^\circ$. Every degree below $120^\circ$ is structure.

**When it fails.** The angle ignores step length, so a path that stalls with tiny noisy steps can show huge curvature that means nothing. It also collapses a direction change in thousands of dimensions to one number, discarding which way the path turned.

## Technique 2: contextual curvature and next-token entropy

**The problem.** A single angle is noisy. The authors want a short, backward-looking summary of how the path has been turning just before the token whose next-token distribution we care about.

**The mechanism.** Average three consecutive angles:

$$
C_k^p = \frac{1}{3} \sum_{i=k-4}^{k-2} c_i^p
$$

Since $c_i$ uses the points $x_i, x_{i+1}, x_{i+2}$, the three angles $c_{k-4}, c_{k-3}, c_{k-2}$ touch exactly the points $x_{k-4}$ through $x_k$. The window never sees $x_{k+1}$, which is what makes it a fair predictor of what comes next. The authors chose three angles because wider windows added no predictive power (their Figure A5), and predictivity actually falls at window sizes of five and above.

![An annotated grid for the prompt When I got home, the: token cells with their points, the difference vectors between them, and the three angles that are averaged into contextual curvature, all lying at or before the current token](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-2.webp)

The behavioral target is the entropy of the model's predictive distribution at position $n$:

$$
H(w_n) = -\sum_i P(w_i \mid w_{1:n-1}) \log_2 P(w_i \mid w_{1:n-1})
$$

$P(w_i \mid w_{1:n-1})$ is the softmax probability of vocabulary item $w_i$ given the preceding tokens, and the sum runs over the whole vocabulary. Entropy is computed only for positions $n > 6$, so every token has enough history for the window.

**Worked example of entropy.** A model that splits its mass as ${0.5, 0.25, 0.125, 0.125}$ over four tokens has $H = 0.5 \cdot 1 + 0.25 \cdot 2 + 2 \cdot 0.125 \cdot 3 = 1.75$ bits. Spread the same mass uniformly over eight tokens and $H = 3$ bits. Entropy counts, roughly, how many tokens the model is torn between: $2^H$ effective choices.

**How the link is scored.** For each layer, the authors run 10-fold cross-validated ordinary least squares, $\hat{H} = a + b \, C_k^p$, fit on nine folds and scored on the held-out fold by the Pearson correlation $r$ between predicted and observed entropy. The ten fold-wise correlations are pooled with the Fisher transform:

$$
\bar{r} = \tanh\left( \frac{1}{10} \sum_{f=1}^{10} \operatorname{artanh}(r_f) \right)
$$

With three folds at $r = 0.10, 0.15, 0.20$ the transformed values are ${0.1003, 0.1511, 0.2027}$, their mean is ${0.1514}$, and the pooled estimate is ${0.150}$.

**When it fails.** Entropy measures how spread the distribution is, not what it is spread over. The authors note that a model torn between "happy" and "glad" and a model torn between "happy" and "expired" can have the same entropy. Curvature, at best, tracks the first kind of fact.

## Result 1: the straightest layers are the most predictive

The core empirical finding is a matched pair of layer profiles. In GPT-2 XL on LAMBADA (the long-context set, where the last word is only predictable from the whole passage), average curvature falls steadily from the embedding layer to a minimum around layer 23 of 48. Predictivity rises in the opposite direction and peaks near that same layer. Pythia-2.8B shows the same shape over its 32 layers.

![Figure 2 from King, Fedorenko and Hosseini (2026): average contextual curvature per layer (top) and Pearson correlation between curvature-based predictions and next-token entropy (bottom) for GPT-2 XL and Pythia-2.8B](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-fig2.webp)

Two details in this figure deserve attention. The curvature axis runs from about $112^\circ$ to $120^\circ$, so the straightening is a few degrees below the chance level derived above, not a collapse to a line. And the predictivity peak is around $r \approx 0.15$, which the authors themselves call modest.

How modest is modest? Squaring gives $r^2 \approx 0.02$: curvature at the best layer accounts for about 2% of the variance in next-token entropy. The scatter below is synthetic data generated at that correlation, so you can see what the number looks like.

![A synthetic scatter of contextual curvature against next-token entropy at a Pearson correlation of 0.15, with the fitted regression line rising gently through a nearly round cloud](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-4.webp)

The authors' defense is reasonable. One scalar, measured over a three-angle window, compresses a representation with thousands of dimensions, while entropy depends on many other things. The point is consistency: the peak lands at the straightest layers in two models with different positional encodings, data, and scale.

They also run two controls. Contextual magnitude (the mean norm of the last three hidden states) and contextual distance (the mean step length) produce weaker or later-emerging relationships with entropy. And because token frequency predicts entropy on its own, they compare a regression on unigram probability alone with one that adds curvature; curvature still adds a small, reliable increase in $r$ in the middle layers (Figure A2), on the order of a few hundredths.

## Result 2: the coupling is learned, not built in

Pythia releases checkpoints throughout training, which lets the authors ask when the link appears. They look at 0%, 0.007%, 0.07%, 0.7%, 7%, and 70% of the 300B-token run.

![Figure 3 from King, Fedorenko and Hosseini (2026): layer-wise curvature and its predictivity of entropy at six Pythia-2.8B checkpoints, plus summary curves of minimum curvature, average entropy, and peak predictivity over training](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-fig3.webp)

At initialization and in the first two checkpoints, every layer sits at high curvature, about as bent as the embedding layer, and curvature barely predicts entropy. Around 0.7% of training (roughly 2.1B tokens, my arithmetic) a distinct transition happens: early-to-middle layers straighten sharply and predictivity jumps at the same time. By 70% the curvature profile looks like the finished model's, and the middle layers are the most predictive.



## Technique 3: perturbing curvature inside and outside the trajectory

**The problem.** Correlation across tokens confounds everything. Hard tokens might both bend the path and raise entropy without one causing the other. To isolate curvature, hold the input fixed and change the geometry directly.

**The mechanism.** At an intermediate layer (21 of 48 in GPT-2 XL, 11 of 32 in Pythia-2.8B) add a small vector to one activation and let the forward pass continue from there:

$$
\tilde{x}_k^p = x_k^p + \delta, \qquad \lVert \delta \rVert = 0.2 \, \lVert v_k^p \rVert
$$

The size is tied to the local step length, so a perturbation is always 20% of the distance to the next token's state. After the perturbation they recompute $\tilde{C}_k^p$ and the next-token entropy, and record

$$
\Delta C = \tilde{C}_k^p - C_k^p, \qquad \Delta H = \tilde{H}(w_{k+1}) - H(w_{k+1})
$$

For each token they draw $N = 300$ perturbations and compute the Pearson correlation between $\Delta C$ and $\Delta H$ across them, then average over tokens with bootstrap confidence intervals.

A detail I find clarifying (my reading of the definitions): moving $x_k$ alone changes only one of the three angles in the window, $c_{k-2}$, the angle at $x_{k-1}$ between the steps into and out of it. So every $\Delta C$ in these experiments is one third of the change in the most recent turning angle.

The interesting variable is where $\delta$ comes from. The five families form a ladder of alignment with the token's own path, with the subspace dimension fixed at $m = 2$ where relevant (results hold for $m \in \{2, 5, 10\}$):

![A spectrum of the five perturbation families from trajectory-agnostic to tightly aligned: full space, a random plane, the top two principal components of all activations, the top two principal components of this sample's own steps, and the plane of the two most recent steps, with only the last two producing a reliable link between curvature change and entropy change](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-3.webp)

| Family | Where $\delta$ lives | What it controls for |
| --- | --- | --- |
| Full-space | Any direction in $\mathbb{R}^d$ | Nothing; the baseline |
| Random subspace | A random 2D plane | Low dimensionality alone |
| Activation subspace | Top 2 PCs of all activations at layer $p$ | Data-aligned directions that ignore this sample's path |
| Trajectory subspace | Top 2 PCs of this sample's steps $x_{i+1} - x_i$, $i \le k$ | Alignment with the recent path |
| Planar | Span of the two most recent steps | The exact plane in which curvature is defined |

**The scale confound and its fix.** A random direction in 1600 dimensions is nearly orthogonal to the plane of the last two steps, so it barely changes the angle. The planar family changes it a lot. Comparing correlations across families would then mix alignment with effect size. The authors match the distributions of $\lvert \Delta C \rvert$ by importance reweighting: pool full-space $\lvert \Delta C \rvert$ values into a 100-bin reference histogram with proportions $q_b$, compute each family's histogram $p_b$, and weight each sample in bin $b$ by

$$
w_i = \frac{q_{b(i)}}{p_{b(i)} + \epsilon}, \qquad \epsilon = 10^{-12}
$$

clamped to $[1/10, 10]$. If a bin holds 2% of the reference mass but 8% of the planar family's samples, its planar samples get weight ${0.25}$, so the planar correlation is computed as if its $\lvert \Delta C \rvert$ values were distributed like the full-space ones.

**The result.** Full-space, random-subspace, and activation-subspace perturbations fail to produce a reliable $\Delta C$ to $\Delta H$ relationship. Trajectory-subspace perturbations produce a robust one, and planar perturbations produce the largest.

![Figure 4 from King, Fedorenko and Hosseini (2026): the five perturbation types, example next-token distributions after curvature-decreasing and curvature-increasing nudges at the token "the" in "When I got home, the", and the correlation between curvature change and entropy change per family](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-fig4.webp)

Panel B is a concrete case. At the token "the" in "When I got home, the", the baseline entropy is 5.614 bits. A perturbation that lowers curvature drops it to 5.543; one that raises curvature lifts it to 5.725. In panel C, reading the bars by eye, planar perturbations reach a correlation near 0.3 in GPT-2 XL and above 0.2 in Pythia, while the three trajectory-agnostic families hover near zero. In GPT-2 XL the trajectory-subspace bar is much smaller than the planar one, so the "robust" effect there is mostly carried by the tightest alignment.

**When it fails.** The appendix (Figure A4) shows the limits honestly. At early layers every family gives negligible effects. At late layers in Pythia, planar perturbations give significant negative correlations, the opposite sign. The authors check the Spearman rank correlation between perturbed and unperturbed output distributions and find that late-layer trajectory-aligned nudges scramble the token ranking. They are no longer modulating uncertainty; they are breaking the prediction. Middle layers are where the effect is clean, and the paper restricts its claim to them.

## Technique 4: training with a curvature penalty

**The problem.** If straighter paths cause lower entropy, then pushing a model to straighten during training should lower its entropy. That is a stronger test than any post hoc perturbation, because the model gets to adapt.

**The mechanism.** Train a 12-layer GPT-2 Small with a 512-token context from scratch on 100M tokens (BookCorpus and English Wikipedia in a 1:3 ratio), batch size 128, AdamW at learning rate $3 \times 10^{-4}$, gradient clipping at norm 1.0, stopping at best validation loss. At layers 7 and 8 add

$$
\mathcal{L}_{\text{curv}}^p = \lambda \, \frac{1}{n} \sum_{k=0}^{n} c_k^p
$$

where $c_k^p$ is the angle-based curvature at position $k$ of layer $p$, $n$ is the number of angles, and $\lambda$ is linearly annealed from 0 to $10^{-2}$. Adding the penalty gives an "untangled" model; adding its negative gives a "tangled" one. Three seeds per condition.

Layers 7 and 8 were chosen because they are where trajectories are straightest and coupling is strongest. The authors also report that regularizing other layers consistently raised validation loss, which suggests the middle layers have geometric freedom the others lack.

![Figure 5 from King, Fedorenko and Hosseini (2026): the tangled and untangled regularization design, matched validation loss curves, layer-wise curvature by condition, and the change in token-level entropy relative to baseline on three datasets](/imgs/blogs/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo-fig5.webp)

**The result.** The penalty does what it should to geometry: untangled models are straighter in the middle layers, tangled ones more curved. Validation loss is essentially identical across conditions. Untangled models have lower token-level entropy on all three evaluation sets; tangled models have higher entropy on two of three. The bars sit on axes that span only about one or two hundredths of a bit.

**Why loss does not move but entropy does.** The authors' explanation is that cross-entropy constrains only the probability of the correct token. How the leftover mass is spread over the other tokens is a degree of freedom, and the curvature penalty spends it. A model can keep the target at 0.4 and either spread the remaining 0.6 thinly over hundreds of tokens (high entropy) or concentrate it on a few (lower entropy) without changing the loss.

**When it fails.** The evaluation keeps only sentences whose curvature went up in tangled models and down in untangled ones. That makes the regularizer's effect on geometry clean, but it also conditions on the outcome of the intervention, which can inflate the entropy difference. And lower entropy is not automatically better: nothing here shows improved calibration.

## Results at a glance

| Experiment | Models / data | Headline number | Load-bearing detail |
| --- | --- | --- | --- |
| Curvature predicts entropy | GPT-2 XL (48 layers), Pythia-2.8B (32 layers); LAMBADA and 5,815 UD sentences | Peak $r \approx 0.15$ at the minimum-curvature layer (about 23/48 in GPT-2 XL) | 10-fold CV, Fisher-pooled; beats magnitude and distance controls |
| Training dynamics | Pythia-2.8B, 6 checkpoints over 300B tokens | Coupling and straightening jump together near 0.7% of training | Flat, high curvature at initialization |
| Perturbations | Layer 21/48 (GPT-2 XL), 11/32 (Pythia), $\lvert \delta \rvert = 0.2 \lvert v_k \rvert$, 300 draws per token | Only trajectory and planar families give reliable $\Delta C$ to $\Delta H$ correlation | Importance reweighting matches $\lvert \Delta C \rvert$ across families |
| Regularization | GPT-2 Small, 100M tokens, 3 seeds | Untangled lowers entropy on 3/3 sets, tangled raises it on 2/3; loss unchanged | Subset of sentences with consistent curvature shifts |

**What might not transfer.** Every experiment here is at 3B parameters or below, and the training experiment is GPT-2 Small on 100M tokens. The layer choice for the perturbations was picked from the same correlational analysis it is meant to test. The trajectory-aligned families are also more "on-manifold" than random directions, and on-manifold nudges may simply be the only ones a robust network does not ignore.

## Critique

**What is strong.** The perturbation ladder is a well-designed control. The activation-subspace rung rules out the cheap explanation that any low-dimensional, data-relevant direction would do, and the importance reweighting removes the most obvious confound in comparing families. The training-dynamics result is the kind of evidence correlational interpretability rarely has: the coupling is absent at initialization and appears at a specific point in training.

**What is weak.** The effect sizes are small everywhere. An $r$ of 0.15 makes curvature a consistent signal, not a usable uncertainty estimator. The regularization effect is hundredths of a bit, from three seeds, on a filtered subset. The perturbation analysis shows that entropy responds to in-plane changes in the most recent turning angle, but in-plane nudges also change where the state sits relative to the path the model expects, so "curvature" and "on-trajectory displacement" are not fully separated.

**The missing ablation.** I would want a control that is trajectory-shaped but not this sample's trajectory: the plane of two recent steps borrowed from a different sentence at the same position. If that gave the same effect as the planar family, the story would be about perturbing along typical motion directions rather than about this path's curvature. A multiple regression with curvature, distance, magnitude, unigram probability, and position together would also show how much of the 0.15 is unique.

**What would change my mind.** If borrowed-trajectory planes matched the planar effect, I would read the perturbation result as "the model is sensitive to on-manifold directions" and drop the specific curvature claim. If the curvature penalty at 1B parameters and billions of tokens still moved entropy by only hundredths of a bit, I would treat the training result as a curiosity rather than a knob. Conversely, a demonstration that untangled models are better calibrated would turn this from a geometric observation into a tool.

## How it fits with the rest of the geometry thread

This paper is a close cousin of [the geometry of reasoning](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), which treats a chain of thought as a curve and finds that its curvature tracks logic. It also sits next to [belief-state geometry in the residual stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream), where the residual stream carries a predictive belief that evolves token by token. The shared lesson: probes and sparse autoencoders read one position at a time, and a dictionary of single-token features cannot see a bend.

## References

- King, J., Fedorenko, E., and Hosseini, E. A. (2026). *Representational Curvature Modulates Behavioral Uncertainty in Large Language Models.* ICML 2026. [arXiv:2604.23985](https://arxiv.org/abs/2604.23985). Conference page: [icml.cc/virtual/2026/poster/62515](https://icml.cc/virtual/2026/poster/62515).
- Hosseini, E. and Fedorenko, E. (2023). *Large language models implicitly learn to straighten neural sentence trajectories to construct a predictive representation of natural language.* NeurIPS 2023.
- Hénaff, O. J., Goris, R. L. T., and Simoncelli, E. P. (2019). *Perceptual straightening of natural videos.* Nature Neuroscience 22(6).
- Lubana, E. S. et al. (2025). *Priors in time: Missing inductive biases for language model interpretability.* [arXiv:2511.01836](https://arxiv.org/abs/2511.01836).
- Related on this site: [The geometry of reasoning: flowing logics in representation space](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space) and [Transformers represent belief state geometry in their residual stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream).
