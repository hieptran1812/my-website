---
title: "What Arranges Features in Activation Space? Belief Geometry That Is Not Classical"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How small transformers and RNNs trained on next-token prediction lay out their activations as a simplex, a Bloch disk or a curved post-quantum set, depending only on which class of generator could produce the training data, and what the 'quantum' label does and does not mean."
tags: ["paper-reading", "interpretability", "belief-state-geometry", "computational-mechanics", "generalized-hidden-markov-models", "linear-probing", "feature-geometry", "quantum-representations", "transformers", "rnn", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "What Arranges Features in Activation Space? Non-Classical Predictive Geometry in Next-Token Predictors"
  authors: "Adam Shai, Thomas J. Elliott, Paul Riechers"
  venue: "NeurIPS 2026 (preprint: arXiv 2507.07432)"
  url: "https://arxiv.org/abs/2507.07432"
---

> [!tldr]
> - **Claim.** When a network is trained to predict the next token, the shape its activations take is fixed by the data's generator class. If the data comes from a classical hidden Markov model, activations sit in a simplex. If the cheapest generator is one qubit, they sit in a slice of the Bloch ball. If it is a post-quantum model, they sit on a curved convex set that neither of the others can produce.
> - **Evidence.** Transformers, LSTMs, GRUs and vanilla RNNs (4 layers, 64 dims) are trained on four synthetic processes. In every case one affine map from activations recovers the exact Bayesian belief geometry, with RMSE between 0.000 and 0.005. A 64-state classical Markov approximation fits at least 10 times worse.
> - **The surprise.** The Bloch Walk process has no finite classical HMM at all, yet a 3-dimensional linear state describes it, and every architecture finds that 3-dimensional state.
> - **Where to be careful.** Every process is a toy with a context of 8 tokens and one training seed. "Quantum" here means "the minimal linear model needs non-orthogonal states", not that anything quantum is happening inside the network.

Interpretability has spent years learning to find features: SAE latents, probe directions, circular days-of-the-week. A quieter question sits underneath: **what decides how features are arranged relative to each other?**

This paper, by Adam Shai, Thomas Elliott and Paul Riechers, gives a sharp answer for one setting. The data decides *which* features a network needs. The **class of machine that could have generated the data** decides the geometry those features take: a simplex, a disk, or something curved and strange.

A note on versions: I read the arXiv preprint (2507.07432 v2, "Neural networks leverage nominally quantum and post-quantum representations"), same authors and experiments as the NeurIPS title. If the camera-ready revised a figure, my numbers may lag it.

This builds directly on [Transformers Represent Belief State Geometry in Their Residual Stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream), which showed the simplex case. The new step is to leave the simplex.

## Three kinds of memory, three kinds of shape

A belief is everything you know about what a hidden token-producing machine will do next, given what you have seen. The paper compares three kinds of hidden machine:

| Generator class | Pure states (certainty) | Shape of all beliefs | Finite example in the paper |
| --- | --- | --- | --- |
| Classical HMM | finitely many, mutually exclusive | a simplex (triangle, tetrahedron, ...) | Mess3, 3 hidden states |
| Quantum (QHMM) | a continuum, e.g. the surface of the Bloch sphere | a ball or a slice of one | Bloch Walk, 1 qubit |
| Post-quantum (GPT) | extreme points of a general convex set | any bounded convex set | Moon, 3 dimensions |

A classical bit is 0 or 1, and uncertainty about it is a point on the segment between them. A qubit has a sphere of pure states, with mixed states filling the ball. A generalized probabilistic theory (GPT, an acronym collision the authors enjoy) allows any bounded convex set, whose extreme points are the pure states.

The known ordering is strict. Writing C, Q and G for the processes that classical, quantum and generalized finite models can produce, prior work (Fanizza et al. 2024; Monràs and Winter 2016) established that C is a proper subset of Q, which is a proper subset of G. Some classical-looking token streams need infinitely many classical states but only a qubit. Some need neither a finite classical nor a finite quantum model, but a small GPT.

![Figure 1 from Riechers, Elliott and Shai (2025): classical, quantum and post-quantum belief spaces, and the affine map from activations](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-fig1.webp)

Panel (d) is the key observation. A network's activations live in a real vector space, so nothing stops it from placing states at arbitrary, non-orthogonal angles. The question becomes empirical: given that freedom, which geometry does it pick?

## Technique 1: one language for all three, the generalized HMM

### The problem

To compare classical, quantum and post-quantum beliefs, you need them in one format. Density matrices and probability vectors look different on paper. The paper's move is to write all three as a **generalized hidden Markov model** (GHMM), which is just a set of matrices that multiply.

### The mechanism

A GHMM is a triple: a token alphabet $\mathcal X$, an initial row vector $\boldsymbol\eta^{(\varnothing)}$, and one matrix $T^{(x)}$ per token $x$. The probability of any word $w = x_1 x_2 \cdots x_\ell$ is a product:

$$
\Pr(X_{1:\ell} = w) = \boldsymbol\eta^{(\varnothing)}\, T^{(w)}\, \mathbf 1,
\qquad T^{(w)} = T^{(x_1)} T^{(x_2)} \cdots T^{(x_\ell)}
$$

Here $\mathbf 1$ is the right eigenvector of the summed matrix $T = \sum_x T^{(x)}$ with eigenvalue 1, and $\boldsymbol\eta^{(\varnothing)}\mathbf 1 = 1$. For a classical HMM, each $T^{(x)}$ is a non-negative matrix whose entry $(s, s')$ is the probability of moving from hidden state $s$ to $s'$ while emitting $x$, and $\mathbf 1$ is the all-ones column. For a quantum model, the matrices come from vectorizing the Kraus operators, and a $d$-dimensional Hilbert space needs at most $d^2$ real dimensions. For a GPT, the entries can be negative, as long as every word still gets a non-negative probability.

After seeing a history $w$, the belief is the **predictive vector**:

$$
\boldsymbol\eta^{(w)} = \frac{\boldsymbol\eta^{(\varnothing)}\, T^{(w)}}{\boldsymbol\eta^{(\varnothing)}\, T^{(w)}\, \mathbf 1}
$$

The numerator pushes the starting belief through the observed tokens. The denominator is the probability of the history, which renormalizes. Seeing one more token $x$ updates it by the same rule: $\boldsymbol\eta^{(wx)} = \boldsymbol\eta^{(w)} T^{(x)} / (\boldsymbol\eta^{(w)} T^{(x)} \mathbf 1)$. That is Bayes' rule, written in linear algebra.

### Worked example: Mess3 on a triangle

The classical test process, Mess3, has three hidden states, three tokens $a, b, c$, and two parameters. The paper uses $x = 0.05$ and $\alpha = 0.85$, which give $\beta = (1-\alpha)/2 = 0.075$ and $y = 1 - 2x = 0.9$. The matrix for token $a$ is

$$
T^{(a)} = \begin{pmatrix} \alpha y & \beta x & \beta x \\ \alpha x & \beta y & \beta x \\ \alpha x & \beta x & \beta y \end{pmatrix}
= \begin{pmatrix} 0.765 & 0.00375 & 0.00375 \\ 0.0425 & 0.0675 & 0.00375 \\ 0.0425 & 0.00375 & 0.0675 \end{pmatrix}
$$

and $T^{(b)}, T^{(c)}$ are the same pattern with the large entry moved to column 2 or 3. Start from the uniform belief (1/3, 1/3, 1/3). Multiplying by $T^{(a)}$ gives the column sums divided by 3, which are (0.85, 0.075, 0.075)/3. Their total is 1/3, so the probability of seeing $a$ first is 1/3, and the normalized belief is **(0.85, 0.075, 0.075)**. A second $a$ pushes it to (0.975, 0.013, 0.013), almost certain of state A. Seeing $b$ instead gives (0.355, 0.593, 0.052), and then $c$ gives (0.178, 0.280, 0.542).

![Mess3 belief updates moving a point inside the triangle of distributions over three hidden states](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-1.webp)

Every reachable point is a probability vector inside the triangle. Over all histories they form a fractal, because each token contracts toward one corner and contractions in all orders build a self-similar set. This is the geometry the earlier paper found in a transformer's residual stream.

### When it fails

The predictive vector is a "belief over hidden states" only in the classical case. For quantum and GPT models its entries can be negative. What always holds is that it fixes the full distribution over futures, so the axes of a Bloch disk are not probabilities of anything.

## Technique 2: why the geometry belongs to the data, not the model

### The problem

Many different machines produce exactly the same token stream. If the network only ever sees data, how could its geometry match "the" generator?

### The mechanism

The answer is that the useful geometry is not the generator's. It is the geometry of the **conditional distributions over futures**, which only depends on the data. From the GHMM, the distribution over any future block $\overrightarrow X$ given history $w$ is

$$
\Pr(\overrightarrow X \mid w) = \boldsymbol\eta^{(w)}\, T^{(\overrightarrow X)}\, \mathbf 1
$$

This is linear in $\boldsymbol\eta^{(w)}$. So if one predictive vector is a linear combination of two others, the future distributions combine in exactly the same way:

$$
\boldsymbol\eta^{(w'')} = c\,\boldsymbol\eta^{(w)} + c'\,\boldsymbol\eta^{(w')}
\;\Longrightarrow\;
\Pr(\overrightarrow X \mid w'') = c\,\Pr(\overrightarrow X \mid w) + c'\,\Pr(\overrightarrow X \mid w')
$$

Distances and angles among predictive vectors are distances and angles among "what this past implies about the future". If you remove redundant directions (the ones no future can detect), you get the **minimal** set of predictive features, and Appendix C shows that any two minimal representations agree up to an invertible linear map.

That makes the test well posed. If a network has learned the minimal predictive geometry, some linear map takes its activations to the paper's coordinates, and a different minimal generator differs only by another linear map the probe absorbs. An affine probe is exactly the right tool.

The paper's hypothesis follows: the network picks whichever representation is smallest, regardless of which physical theory it comes from.

## The three test processes

### Bloch Walk: one qubit, no finite HMM

The Bloch Walk emits four tokens 0, 1, 2 and 3 from one qubit. Each token has a Kraus operator, a ${2} \times 2$ matrix that updates the quantum state when that token is observed:

$$
K_0 = \gamma \begin{pmatrix} \alpha + \beta & 0 \\ 0 & \alpha - \beta \end{pmatrix}, \quad
K_2 = \gamma \begin{pmatrix} \alpha & \beta \\ \beta & \alpha \end{pmatrix}, \quad
\gamma = \frac{1}{2\sqrt{\alpha^2 + \beta^2}}
$$

with $K_1$ and $K_3$ the same as $K_0$ and $K_2$ with $\beta$ negated. The paper uses $\alpha = 1$ and $\beta = \sqrt{51}$, so $\alpha^2 + \beta^2 = 52$. The density matrix $\rho$ updates by $\rho \mapsto K\rho K^\dagger / \mathrm{tr}(K\rho K^\dagger)$, and it is easiest to track through its Bloch vector $\mathbf b = (b_x, b_y, b_z)$, defined by $\rho = I/2 + \mathbf b \cdot \boldsymbol\sigma / 2$. The length $|\mathbf b|$ is 1 for a pure state and 0 for total ignorance.

Here is the walk on real numbers (my calculation from the paper's operators). Start at the fully mixed state, $\mathbf b = 0$. Token 0 has $K_0$ diagonal, so it only changes $b_z$:

$$
b_z = \frac{(\alpha+\beta)^2 - (\alpha-\beta)^2}{(\alpha+\beta)^2 + (\alpha-\beta)^2} = \frac{2\alpha\beta}{\alpha^2+\beta^2} = \frac{2\sqrt{51}}{52} \approx 0.275
$$

A second 0 gives $b_z \approx 0.511$, a third 0.689: each repeat makes the belief purer. Token 2 from the center moves you to $b_x \approx 0.275$ instead. Now the interesting part: seeing 0 then 2 lands at $(b_x, b_z) \approx (0.275, -0.264)$, while 2 then 0 lands at $(-0.264, 0.275)$. **Order matters.** And 0 followed by 1 returns exactly to the center, since $K_0$ and $K_1$ commute and undo each other.

![Bloch Walk beliefs in the x-z disk, where the order of tokens changes the landing point](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-2.webp)

That non-commutation is why no finite HMM can produce this process: new orderings keep producing new beliefs. Yet $b_y$ starts at zero and stays zero, so the whole belief set lives in a 2-dimensional disk, and the minimal GHMM has 3 dimensions: $[c, b_x, b_z]$, with $c = 1$ for every normalized state.

### Moon: no finite quantum model either

The post-quantum Moon process (from Fanizza et al., who did not name it) has three tokens and a 3-dimensional GHMM:

$$
T^{(b)} = \nu \begin{pmatrix} \alpha & 0 & 0 \\ 0 & 1 & 0 \\ 0 & \ln \alpha & 1 \end{pmatrix},
\qquad
T^{(c)} = \nu \begin{pmatrix} \beta & 0 & 0 \\ 0 & 1 & 0 \\ 0 & \ln \beta & 1 \end{pmatrix}
$$

and $T^{(a)} = \nu\, \mathbf m_0 \boldsymbol\mu_0$ is a rank-one reset. The paper uses $\alpha = e$, $\beta = 1/2$, $\mathbf m_0 = (1, 1, 0)^\top$, $\boldsymbol\mu_0 = (1, -1, -1)$, with $\nu$ scaled so the top eigenvalue of $T$ is 1. Note the negative entries in $\boldsymbol\mu_0$: this is not a probability vector. The lower-right block is a shear, so repeated $b$ or $c$ tokens trace curves rather than rays, and because $\ln\alpha / \ln\beta$ is irrational the curve never repeats. The result is the crescent shape in the bottom row of Figure 2.

A fourth process, FRDN (one qutrit, 4-dimensional GHMM), appears only in the appendix.

## Technique 3: the probe

### The problem

Does a trained network's activations contain this geometry? You cannot just look: they live in hundreds of dimensions with arbitrary coordinates.

### The mechanism

The probe is a weighted affine regression. For each context $w$, take the activation vector $\mathbf a_w$ at the last token position. The main analysis concatenates all 4 layers of 64 dimensions, so $\mathbf a_w \in \mathbb R^{256}$. Prepend a 1 for the bias and fit one matrix $\mathbf L$:

$$
\hat{\boldsymbol\eta}^{(w)} = [\,1,\ \mathbf a_w\,]\,\mathbf L,
\qquad
\mathbf L^{*} = \big(P^{1/2} A\big)^{+} P^{1/2}\, \Gamma
$$

$A$ stacks the augmented activations as rows, one row per context. $\Gamma$ stacks the true predictive vectors. $P$ is diagonal with each context's probability under the true process, so frequent contexts count more. The $+$ is a pseudoinverse that zeros singular values below $r$ times the largest one, with $r$ chosen by 10-fold cross-validation from 53 candidates between ${10}^{-15}$ and ${10}^{-3}$. The anchor set is every sequence the process can produce up to the context length, deduplicated.

The score is a weighted root mean square error:

$$
\mathrm{RMSE} = \sqrt{\textstyle\sum_i p_i \,\big\lVert \boldsymbol\eta^{(w_i)} - \hat{\boldsymbol\eta}^{(w_i)} \big\rVert_2^2 }
$$

![The probe as matrices: weighted augmented activations times one map give the true beliefs](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-3.webp)

### Why affine is strong evidence

An affine map can rotate, scale, shear and shift. It cannot bend. If the probe's output traces a circle with the right points in the right places, the activations themselves are arranged on an ellipse-shaped image of that circle, up to the directions the probe discards. A fractal or a crescent cannot be manufactured from a cloud that does not already have it.

Two controls guard the other side: the same probe on a **randomly initialized** network, and the same probe aimed at a **Markov-order-3 classical approximation** of each process. For the Bloch Walk that approximation has ${4}^3 = 64$ states, chosen so its belief vectors match the 64-dimensional hidden state. If the network were learning "some good classical model", this target should fit at least as well.

### When it fails

With 257 parameters per output and tens of thousands of contexts (my count: ${4}^8 \approx 65{,}000$ at length 8 alone), overfitting is not the worry. The real limit is the reverse: a linear probe is blind to geometry stored nonlinearly, and would score a curved embedding as a failure.

## Results: the geometry shows up, in every architecture

The models are deliberately small. The transformer has 4 layers, 4 heads of 16 dimensions, $d_\text{model} = 64$, a 256-wide feed-forward block and a context of 8 tokens. The LSTM, GRU and vanilla RNN each have 4 layers of 64 units. All are trained for 20,000 epochs with Adam at learning rate ${10}^{-4}$, no weight decay, no dropout, seed 42.

![Figure 2 from Riechers, Elliott and Shai (2025): true belief geometry versus affine-mapped transformer and LSTM activations, with RMSE bars](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-fig2.webp)

The transformer and LSTM columns reproduce the Mess3 fractal, the Bloch disk and the Moon crescent, with colors (ground-truth position) in the right places. Here are the RMSE bars from the appendix figures, read off the plotted labels. Each cell gives minimal generator / Markov-3 approximation / random network.

| Process (class) | Transformer | LSTM | GRU | Vanilla RNN |
| --- | --- | --- | --- | --- |
| Mess3 (classical) | 0.002 / n.a. / 0.050 | 0.001 / n.a. / 0.027 | 0.002 / n.a. / 0.026 | 0.002 / n.a. / 0.036 |
| Bloch Walk (quantum) | 0.003 / 0.066 / 0.066 | 0.001 / 0.052 / 0.057 | 0.001 / 0.053 / 0.060 | 0.002 / 0.055 / 0.056 |
| FRDN (quantum) | 0.000 / 0.162 / 0.057 | 0.000 / 0.026 / 0.059 | 0.000 / 0.020 / 0.054 | 0.002 / 0.026 / 0.054 |
| Moon (post-quantum) | 0.005 / 0.053 / 0.080 | 0.001 / 0.038 / 0.058 | 0.001 / 0.039 / 0.040 | 0.001 / 0.041 / 0.097 |

For Mess3 the minimal generator is itself classical, so there is no separate classical bar. Across the 12 non-classical cells, the minimal generator wins by a factor of at least 10. One oddity: for the transformer on FRDN, the classical target fits worse than a random network (0.162 against 0.057). The paper does not comment on it.

### When does the geometry appear?

![Figure 3 from Riechers, Elliott and Shai (2025): the Bloch disk emerging during training, and RMSE by epoch, loss and layer](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-fig3.webp)

Three curves tell the story for the Bloch Walk. Against training epoch, RMSE to the quantum geometry drops by more than 80% within the first 20 to 40 epochs, while RMSE to the classical approximation barely moves. Against validation loss, the two track each other: lower loss, better geometry. Against depth, the embedding and first layer fit worst, later layers better, and the concatenation of all layers best.

The loss axis is normalized so 1.0 is the best achievable loss, and the plotted range is 1.001 to 1.004. The geometry forms in the last fraction of a percent, consistent with belief geometry being what closes the final gap.

### Do the angles survive, or only the positions?

RMSE checks positions. The paper adds a second test: the cosine similarity between every pair of belief vectors, computed in the true geometry and again after mapping activations through the probe. If the network has the real geometry, the two should agree pair by pair.

![Figure 4 from Riechers, Elliott and Shai (2025): pairwise cosine similarity, true versus probed, minimal versus Markov-3](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-fig4.webp)

For the minimal generator, the points lie on the diagonal with $R^2$ between 0.99 and 1.00 for both transformer and LSTM on all three processes. For the Markov-3 target, $R^2$ falls to 0.5 to 0.88 on Mess3, 0.42 to 0.56 on the Bloch Walk, and 0.36 on Moon. The classical target shows vertical bands at cosine 0 and 1 because many finite-order Markov beliefs are identical or orthogonal. A continuous disk cannot be expressed in a vocabulary of "same" and "perpendicular".

## Why the network prefers the small, strange model

Read the result as dimension counting. The Bloch Walk has an exact description in 3 dimensions and none in any finite classical number. The network has 64 dimensions per layer and could store a 64-state classical approximation. It does not.

![Dimensions needed for the Bloch Walk on a log scale, from a 2-dimensional disk to an infinite classical HMM](/imgs/blogs/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in-4.webp)

My reading (not the paper's wording) is that this is what a predictor under pressure to be exact should do. The Markov-3 model is an approximation, so its predictions are slightly wrong, and next-token loss punishes slightly wrong. The 3-dimensional GHMM is exact. A real vector space lets the network implement it, because non-orthogonal states cost nothing extra when your memory is a float vector rather than a register of bits.

### What the "quantum" label does not mean

The authors refuse the obvious overreach: neural networks are not replacements for quantum computers. A model with $N$ qubits has Hilbert dimension ${2}^N$ and may need up to ${2}^{2N}$ GHMM dimensions. A pure-state circuit is cheaper: ${2}^{N+1} - 2$ real numbers. For the roughly 4,000 logical qubits estimated for breaking RSA, that is about ${2}^{4001}$ neurons, more than the atoms in the observable universe.

The advantage is real only in the regime the paper studies: **small** quantum or post-quantum models of **classical** data, where the minimal model has a handful of dimensions. In that regime, "quantum" is a statement about which linear model is smallest, not about physics. The authors' closing joke, that "GPTs learn GPTs" (generative pretrained transformers learn generalized probabilistic theories), is the honest summary.

## What is load-bearing, and what might not transfer

| Ingredient | Transfers to LLMs? |
| --- | --- |
| Known generator, exact beliefs to regress onto | No: language has no known generator |
| Stationary, ergodic process | Partly: text is neither, though the theory allows both |
| 8-token context, enumerable belief set | No |
| Affine probe on concatenated layers | Yes, as a method |

The method transfers; the strong claim cannot yet be tested on a language model, because nobody knows the minimal generator of English. What could transfer is the prediction: LLM features should be arranged by the linear relationships among their implied futures, and that need not be a simplex. That links naturally to [features that are not one-dimensionally linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), where circles for days and months turned up in real models, and to the [Platonic representation hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis), which the authors cite as the framework their universality result refines.

## Critique

**What is strong.**

- The framework makes "what geometry should features have?" computable before training, then checks it.
- The invariance argument justifies an affine probe rather than assuming one.
- Four architecture families, including an ungated RNN, land on the same geometry, and random-initialization controls rule out "everything is linearly decodable in high dimensions".

**What is weak or under-tested.**

- **The classical baseline is narrow.** Markov-3 beliefs are often identical or orthogonal by construction, which nearly guarantees a poor cosine fit. A large HMM fitted by EM would be a stronger rival. Without it, "prefers quantum over classical" is really "prefers exact over a coarse truncation".
- **RMSE is compared across targets of different dimension** (2 to 4 versus 64). The transformer FRDN cell, where the classical target loses to a random network, hints at scale effects. A variance-normalized RMSE would help.
- **One seed, no error bars.** Every number in the table comes from one run per cell.
- **"Quantum" carries more rhetorical than technical weight.** The core finding is that networks linearly encode the minimal linear predictive state, a concept predictive-state and weighted-automata work has had for decades.

**Missing ablation.** Shrink the network width toward the minimal dimension. If 3 or 4 dimensions per layer still find the Bloch disk, the "smallest exact model" story gets much stronger.

**What would change my mind.** If a matched-dimension classical HMM fitted by EM matched the network's activations as well as the quantum geometry does, I would read the result as "exact versus approximate", not "quantum versus classical". If networks given a process with two competing exact generators of similar size picked the larger one, the minimality claim would fail. And if the same probe on a mid-sized language model trained on a hidden-GHMM corpus found no recoverable belief geometry, the result would look like a property of tiny models.

## References

- Riechers, P. M., Elliott, T. J., and Shai, A. S. (2025). *Neural networks leverage nominally quantum and post-quantum representations.* arXiv:2507.07432. [https://arxiv.org/abs/2507.07432](https://arxiv.org/abs/2507.07432). Published as *What Arranges Features in Activation Space? Non-Classical Predictive Geometry in Next-Token Predictors*, NeurIPS 2026: [https://neurips.cc/virtual/2026/poster/148855](https://neurips.cc/virtual/2026/poster/148855).
- Code: [github.com/adamimos/epsilon-transformers](https://github.com/adamimos/epsilon-transformers/tree/quantum-public); checkpoints on Hugging Face as `SimplexAI/quantum-representations`.
- Fanizza, M., Lumbreras, J., and Winter, A. (2024). Quantum theory in finite dimension cannot explain every general process with finite memory. *Communications in Mathematical Physics* 405(2):50.
- Shai, A. S., et al. (2024). Transformers represent belief state geometry in their residual stream. NeurIPS 2024. Site analysis: [Transformers Represent Belief State Geometry in Their Residual Stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream).
- Related on this site: [Not All Language Model Features Are One-Dimensionally Linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear) and [The Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis).
