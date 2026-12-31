---
title: "Transferring Linear Features Across Language Models With Model Stitching"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How two affine maps let you move a sparse autoencoder, a probe or a steering vector from a small language model to a bigger sibling, what that saves in training compute, and which features get left behind."
tags: ["paper-reading", "linear-features", "model-stitching", "sparse-autoencoders", "transfer-learning", "steering-vectors", "mechanistic-interpretability", "neurips-2025-spotlight"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Transferring Linear Features Across Language Models With Model Stitching"
  authors: "Alan Chen, Jack Merullo, Alessandro Stolfo, Ellie Pavlick"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2506.06609"
---

Suppose you have trained a good sparse autoencoder (SAE) on a 2-billion-parameter model. You know which of its features fire on list commas, which fire on geometry, and which can be pushed to change the output. Then the team moves to the 9-billion-parameter sibling, which has a wider hidden state and its own coordinate system. You start again.

This paper asks whether you really have to. If the two models learned similar features and store them as directions, a simple matrix might translate one coordinate system into the other. Chen, Merullo, Stolfo and Pavlick train that matrix, push SAEs, probes and steering vectors through it, and measure what arrives intact.

> [!tldr]
> - **Claim.** A pair of affine maps between the residual streams of two same-family models is enough to move learned features between them. An SAE trained on the small model becomes an SAE of the big model by plain matrix multiplication.
> - **Why it matters.** The moved SAE is a better starting point than random weights. On Pythia-160M it reaches around 90% explained variance with roughly 30 to 50% fewer FLOPs, with the cost of the stitch included.
> - **Most surprising result.** A French steering vector borrowed from Gemma-2-2B produces 69% French responses in Gemma-2-9B. The vector computed natively in the 9B model produces 9%.
> - **Where it fails.** Without further training, the moved SAEs are clearly worse than the originals. Steering transfer is close to zero for rarer languages, and instruction steering transfers weakly. All tests stay inside one model family.

## What the paper does, in one picture

![Figure 1 from Chen et al. (2025): two affine stitches connect model A and model B, and are then used to move SAEs, initialize SAE training, and transfer single vectors](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-fig1.webp)

Panel (a) trains two maps between a small model A and a large model B. Panel (b) uses them to move a whole SAE, (c) uses that SAE to start training, and (d) moves single vectors.

Two background ideas carry the argument:

- **Features as directions.** The linear representation hypothesis says a concept corresponds to a direction in the hidden state. An SAE is a tool for finding many such directions at once.
- **Weak universality.** Good models trained on the same data should learn overlapping features. Not identical ones, but enough for a simple map to line them up.

Earlier stitching work used the map as a *measurement* of similarity. This paper also uses it as a *tool*.

## Technique 1: Training the stitch

**The problem.** Model A's hidden state has $d_A$ numbers and model B's has $d_B$, with $d_B \ge d_A$. Even if both encode "this token is a plural noun", they do so along unrelated axes. No vector from A means anything in B until someone supplies a dictionary.

**The analogy.** Think of two maps of the same city, drawn by different people. One is small and simplified, the other large and detailed, and they use different grid systems. If you mark enough shared landmarks on both, you can fit one rule that rotates, stretches and shifts any point on the small map onto the large one.

The landmarks here are tokens. Run the same text through both models and every token gives you a matched pair of hidden states. A side street missing from the small map cannot be recovered by any rule.

**The mechanism.** Fit one map up (A to B) and one down (B to A) together. Penalize each for missing its target, and penalize round trips that fail to come home.

**The math.** Treat hidden states as row vectors. Let $h_A \in \mathbb{R}^{d_A}$ and $h_B \in \mathbb{R}^{d_B}$ be the residual streams of the two models at chosen layers, for the same token. The two stitches are:

$$
T_\uparrow(h_A) = h_A P_\uparrow + b_\uparrow, \qquad T_\downarrow(h_B) = h_B P_\downarrow + b_\downarrow
$$

Here $P_\uparrow$ is a $d_A \times d_B$ matrix, $P_\downarrow$ is $d_B \times d_A$, and $b_\uparrow, b_\downarrow$ are bias vectors of length $d_B$ and $d_A$. The loss starts with two matching terms:

$$
L_{\text{match}} = \text{MSE}\big(T_\uparrow(h_A),\, h_B\big) + \text{MSE}\big(T_\downarrow(h_B),\, h_A\big)
$$

Then come two round-trip terms, weighted by $\alpha$:

$$
L = L_{\text{match}} + \alpha\,\text{MSE}\big(T_\downarrow(T_\uparrow(h_A)),\, h_A\big) + \alpha\,\text{MSE}\big(T_\uparrow(T_\downarrow(h_B)),\, h_B\big)
$$

The authors tested $\alpha$ at 0, 0.1, 1 and 10 on the Pythia pair and settled on $\alpha = 1$ for everything.

Two practical choices keep this cheap:

- **No language-modeling loss.** Training on next-token prediction would mean backpropagating through the back half of both models. Plain MSE on stored activations turned out to be good enough.
- **Layer matching by correlation.** They fix a layer in A, then pick the layer in B with the highest SVCCA score on a small token sample. SVCCA measures how linearly related two sets of activations are, after dropping low-variance noise.

### Does the stitched model still work?

To test a stitch, run the first layers of one model, apply the map, and finish in the other model. If the map loses important information, next-token cross-entropy (CE) goes up.

![Table 1 from Chen et al. (2025): next-token cross-entropy after stitching between model pairs in each direction and after round trips](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-fig2.webp)

Three things to read off this table:

1. **Going up costs a lot relative to B.** Pythia-70M into Pythia-160M lands at 3.99, against 3.14 for 160M alone, a 27% increase. For Gemma the gap is 39%. The small model computed the first half, and a matrix cannot add knowledge it never had.
2. **Going down is not free either.** Loss rises by 8.3 to 17% over the small model. A better first half does not help if the second half cannot read it.
3. **Round trips are uneven.** Up then down (A→B→A) costs under 1% in all three pairs. Down then up (B→A→B) costs 1.4 to 13%.

The third point is geometry, not bad training. Going from A into the wider B leaves plenty of room, so the trip can be undone. Going from B into the narrower A squashes some dimensions, and they do not come back. The same limit returns for SAEs.

**When it fails.** MSE rewards directions with high variance on the training text. Something rare or quiet contributes little to the loss, so the stitch has little reason to carry it. Much of what fails later in the paper looks like this.

## Technique 2: Folding two stitches into one SAE

**The problem.** An SAE of model A expects a vector of length $d_A$. Model B produces vectors of length $d_B$. You could retrain from scratch, but you would mostly be paying to rediscover features you already have.

**The analogy.** You have a specialist who reads only French and a report in English. Translate the report into French, let the specialist annotate it, and translate the annotations back. If the translation is regular enough, you can rewrite the specialist's rulebook in English once and send both translators home.

**The mechanism.** Take an activation from B. Stitch it down, run A's SAE, stitch the result back up. The stitches are affine, and so are the SAE's encoder and decoder on either side of the nonlinearity. Neighboring affine steps merge, and three stages collapse into a single SAE that lives in B.

**The math.** An SAE with parameters $\theta = (W_e, b_e, W_d, b_d)$ computes sparse activations $f$ and then a reconstruction:

$$
f(x;\theta) = \sigma(x W_e + b_e), \qquad \text{SAE}(x;\theta) = f(x;\theta)\, W_d + b_d
$$

With $M$ features, $W_e$ is $d_A \times M$ and each column is a *detection* direction. $W_d$ is $M \times d_A$ and each row is the direction a feature *writes*. $b_e$ and $b_d$ are biases, and $\sigma$ is the sparsifying activation (TopK for Pythia and GPT-2, JumpReLU for Gemma).

Substitute the two stitches and collect terms:

$$
\theta' = \big(P_\downarrow W_e,\;\; b_\downarrow W_e + b_e,\;\; W_d P_\uparrow,\;\; b_d P_\uparrow + b_\uparrow\big)
$$

The **down** map rewrites what each feature *listens to*. The **up** map rewrites what each feature *writes*. The biases only shift the origin. The number of features $M$ never changes, so feature 4,469 in A is still feature 4,469 in B.

### A tiny example you can check by hand

Take $d_A = 2$, $d_B = 3$ and two features. The numbers are mine, chosen so that a trip from A to B and back is perfect.

![Worked example: the three-step route through both stitches and the single folded SAE give the same features and the same output](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-2.webp)

```python
import numpy as np

# Stitches: A has 2 dims, B has 3 dims (row-vector convention)
P_up,   b_up   = np.array([[1., 0., 1.], [0., 1., 0.]]), np.array([0., 1., 0.])
P_down, b_down = np.array([[.5, 0.], [0., 1.], [.5, 0.]]), np.array([0., -1.])

# A small SAE that belongs to model A
We, be = np.eye(2), np.array([-1., -1.])
Wd, bd = np.eye(2), np.array([1., 1.])
relu = lambda z: np.maximum(z, 0)

h_B = np.array([2., 3., 4.])

# Route 1: stitch down, run A's SAE, stitch up
f1   = relu((h_B @ P_down + b_down) @ We + be)
out1 = (f1 @ Wd + bd) @ P_up + b_up

# Route 2: fold the stitches into the SAE weights once
We2, be2 = P_down @ We, b_down @ We + be
Wd2, bd2 = Wd @ P_up,   bd @ P_up + b_up
f2   = relu(h_B @ We2 + be2)
out2 = f2 @ Wd2 + bd2

print(f1, f2)        # [2. 1.] [2. 1.]
print(out1, out2)    # [3. 3. 3.] [3. 3. 3.]
print(h_B - out2)    # [-1.  0.  1.]
```

Both routes give features $[2, 1]$ and output $[3, 3, 3]$. The activation was $[2, 3, 4]$, so the reconstruction misses by $[-1, 0, 1]$. That error is not random. In this toy setup, $P_\downarrow$ averages the first and third coordinates of B, so any *difference* between them is invisible to the SAE.

### Why the transferred SAE is worse

![Sketch: features of a two-dimensional model land on a tilted plane inside the three-dimensional model, and the part of an activation that sticks out of the plane is lost](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-1.webp)

The same thing happens at full scale. The new weight matrices have rank at most $d_A$, so every feature reads and writes inside a $d_A$-dimensional slice of B. Whatever B stores off that slice cannot be detected or rebuilt.

For Pythia the public model configs list hidden sizes of 512 and 768, so the moved SAE can use at most two thirds of the dimensions. The paper reports the damage before any extra training:

| Metric | Pythia 70M → 160M | GPT-2 small → medium | Gemma-2 2B → 9B |
| --- | --- | --- | --- |
| Unexplained variance, original | 0.17 | 0.11 | 0.21 |
| Unexplained variance, moved | 0.52 | 0.39 | 0.42 |
| Added loss, original | 0.36 | 0.08 | 0.50 |
| Added loss, moved | 2.16 | 0.96 | 0.85 |

*Added loss* (the paper's "delta loss") is how much next-token loss rises when the SAE's reconstruction replaces the real activation. A rise of 2.16 on Pythia is severe. The authors say plainly that these SAEs beat random but fall well short of fully trained ones.

So the moved SAE is a head start, not a finished product.

## Technique 3: Using the moved SAE as a starting point

**The problem.** SAE training is expensive, and each run normally starts from random directions, even when a sibling model has already been decomposed.

**The mechanism.** Initialize B's SAE with $\theta'$ instead of random weights, then train as usual. Training is now free to push features off the $d_A$-dimensional slice and claim the variance the stitch missed.

![Figure 2 from Chen et al. (2025): relative FLOPs to reach each explained-variance threshold, and cosine similarity of trained features to their initialization](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-fig3.webp)

Panel (a) shows relative FLOPs to hit a quality threshold, stitch cost included. Values below zero mean the stitched start was cheaper. Around 90% explained variance, the savings reach 30 to 50%.

Panel (b) is a sanity check on *why*. Decoder directions that began from the stitch end up much closer to where they started than random ones do.

### A cost ledger

The appendix gives FLOP estimates for one full configuration: 32k features and $k = 64$, with activations already cached.

| Step | FLOPs |
| --- | --- |
| Pythia-70M SAE from scratch | ${8.2 \times 10^{16}}$ |
| Pythia-160M SAE, full run | ${1.2 \times 10^{17}}$ |
| Training the stitch | ${1.4 \times 10^{15}}$ |

The stitch costs about 1.2% of one large SAE run, which is why it pays for itself so easily.

The headline saving has a condition attached: it assumes you **already own the small SAE**. Here is my arithmetic for the case where you do not. Training both SAEs from scratch costs ${20.2 \times 10^{16}}$ FLOPs. A 50% saving on the large one brings the pair to ${14.2 \times 10^{16}}$, about 30% off in total. A 30% saving brings it to ${16.6 \times 10^{16}}$, about 18% off.

That is useful if you plan to cover both sizes anyway. These counts also leave out the cost of running the language models to cache activations.

### The savings, and where they may run out

The paper also fits a simple power law to the SAE's loss as a function of compute $C$:

$$
L(C) \approx A\, C^{-\beta}
$$

For Pythia-160M, training from scratch gives $A = 41.2$ and $\beta = 0.16$. Starting from the stitch gives $A = 18.5$ and $\beta = 0.14$. The stitched line starts lower, but it is also *flatter*.

![Line chart: the two fitted power laws for scratch and stitched training converge as FLOPs grow and cross near 2.4e17](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-3.webp)

Set the two laws equal and they cross near ${2.4 \times 10^{17}}$ FLOPs. That is my extrapolation, made from coefficients rounded to two decimals, so treat it as a rough order of magnitude. The authors warn that the fit is for visualization only and leaves out the irreducible loss.

The direction does make sense, though. With enough compute, random initialization should find the shared features too. GPT-2 medium shows the same flattening, with $\beta$ falling from 0.15 to 0.10.

**When it fails.** Two cases stand out:

- **Small SAEs.** The authors note that at small latent sizes the fixed cost of the stitch can outweigh the benefit.
- **Inherited dead features.** Features that never fire in A tend to stay dead in B, so stitched runs end with more of them. The authors turned off the auxiliary loss that normally revives dead features, to keep FLOP counting simple. They suggest restoring it would help, but did not test that.

## Technique 4: Moving probes and steering vectors

The SAE formula already tells you how to move a single vector. *Reading* directions go through the down map, and *writing* directions go through the up map. Biases are dropped, because a direction has no position.

### Probes

A probe is a small classifier on hidden states. If its normal vector in A is $w$ (a column vector of length $d_A$), then stitching B's activation down and probing it gives:

$$
(h_B P_\downarrow + b_\downarrow)\, w = h_B\,(P_\downarrow w) + b_\downarrow w
$$

So $P_\downarrow w$ is the same probe, now living in B. No labeled activations from B are needed.

The authors also test *sparse* probes, built on only $k$ SAE features. They choose the $k$ features whose average activation differs most between positive and negative examples, for $k$ from 1 to 50.

![Figure 3 from Chen et al. (2025): sparse and dense probing accuracy, language steering success, and the transfer gap distribution](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-fig4.webp)

Panel (a) averages eight binary classification datasets for Pythia:

- **Dense probe, moved with no retraining:** close to a probe trained directly on the 160M model.
- **Sparse features moved, probe retrained:** almost recovers the performance of a native SAE.
- **Sparse features moved, probe reused as is:** clearly better than random on average, but the appendix shows it struggles on code and language identification.

After retraining, the right information is present in the moved features. What shifted is their *scale or offset*, and refitting a small classifier repairs that.

### Steering

A steering vector is a direction you add to the hidden state to change behavior. Here the behavior is the response language. The vector is the normalized difference between mean activations on target-language text and on English text.

Rather than adding a fixed amount, the authors set the component along unit vector $v$ to a target value $\bar z$, the average projection seen on target-language tokens:

$$
c = \bar z - \langle h, v \rangle, \qquad h' = h + c\,v
$$

If the typical projection for French is $\bar z = 5$ and the current token sits at 2, then $c = 3$ and the token is pushed up by exactly that much.

To transfer, compute $v P_\uparrow$ (or $v P_\downarrow$ in the other direction), renormalize it, and **re-measure $\bar z$ in the new model**. So this transfer is not entirely free of target-model data. The direction is borrowed, but the dose is measured locally.

![Grouped bars: share of responses in the target language for native and transferred steering vectors in Gemma-2-9B across seven languages](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-4.webp)

They steer on 163 IFEval prompts that never ask for the target language. The result splits sharply by language when going from Gemma-2-2B to 9B:

- **Transfers well.** German reaches 83% with the borrowed vector against 85% native. Spanish reaches 69% against 80%.
- **Mostly lost.** Greek falls from 87% to 4%, Czech from 55% to 0%, and Swedish from 79% to 31%.
- **Native vector is the weak one.** French is 9% native and 69% borrowed. Italian is 7% against 56%, and Dutch and Portuguese look similar.

The authors find that more frequent languages in web text tend to transfer better. That fits the MSE story: a stitch trained on mostly English text sees few examples of Czech, so it has little reason to carry the Czech direction.

I would be careful with the third group. A borrowed vector beating the native one by 60 points suggests that something went wrong with the *native* baseline at that layer.

The paper's transfer-gap metric divides transferred performance by native performance and clips at 1. French, Italian, Dutch and Portuguese therefore all count as perfect transfers. By my tally of Table 6, the average success over 20 languages is 22% borrowed against 32% native. Without those four languages it is 13% against 37%.

**When it fails.** Instruction steering, such as "respond in JSON", transfers weakly. The authors suspect the chat-template tokens: those vectors are read from the last prompt token, and the stitch never saw such tokens in its web-text training data.

## Which features survive the trip?

The authors also score each feature. Comparing activations alone is not enough, because a feature can fire at the right moments and still push the wrong words.

Their *attribution correlation* handles both. For each token position, multiply how strongly the feature fired by how much it promotes the token that actually came next. Do this for the original feature in A and the moved feature in B, then correlate the two series:

$$
r_i = \text{Corr}_\tau\big(f_i(h_A^{\tau};\theta)\, v_{i,\,t_{\tau+1}},\;\; f_i(h_B^{\tau};\theta')\, v'_{i,\,t_{\tau+1}}\big)
$$

Here $\tau$ indexes token positions, $t_{\tau+1}$ is the next token, and $v_i$ and $v'_i$ are the feature's logit weights: its decoder vector passed through each model's unembedding.

As a small example, let the products be $[4, 0, -1]$ in A and $[2.1, 0, -0.4]$ in B. The correlation is above 0.99, even though B's numbers are about half the size. The score ignores volume.

### Structural versus semantic

Next they split features into two groups with a neat trick. Ask another LLM to rewrite a sentence so the grammar stays and the meaning changes. "I bought apples, bananas, and pears" becomes "John fostered cats, dogs, and fish".

- A feature that fires in **every** version is **structural**, such as one that detects the last comma in a list.
- A feature that fires in only **some** versions is **semantic**, such as one about food.

![Figure 4 from Chen et al. (2025): the rewrite-and-intersect classification method, and transfer scores for structural and semantic features in GPT-2](/imgs/blogs/transferring-linear-features-across-language-models-with-model-stitching-fig5.webp)

In GPT-2, structural features transfer fairly consistently. Semantic features are polarized: many transfer very well, and another group barely transfers. Pythia and Gemma show similar patterns.

The authors read this as a hint about scale. Larger models may spend their extra dimensions on more specific meanings, while the grammatical core stays much the same.

There is a simpler explanation, and the paper raises it in an appendix caption. Structural features fire more often, so they carry more variance, and an MSE-trained stitch is pushed to preserve them. I would want this controlled for first.

### Features with a job

Two special feature types from earlier universality work keep their function after the move:

- **Entropy features** adjust the model's confidence, not a specific word. They write into directions the unembedding matrix almost ignores. Two of these found in GPT-2 small still have large activations and still write there after transfer.
- **Attention deactivation features** change how much a downstream head attends to the beginning-of-sequence token. One found in GPT-2 small plays the same role for a head in GPT-2 medium.

The second case has a twist. For a *different* head in GPT-2 medium, the same moved feature does the opposite. The authors do not have an explanation. It is a useful warning that a feature's role depends on who reads it, and the stitch only controls what gets written.

## Critique

**What is strong.** The folding identity is exact, cheap and easy to check. The FLOP comparison includes the stitch cost, and the negative results are reported rather than hidden.

**What is weak or missing.**

- **One family at a time.** Every pair shares training data and a tokenizer, which is the friendliest setting for universality.
- **Few examples of functional features.** Two entropy features and one attention feature, all from GPT-2 small, show that preservation *can* happen. They do not show how often.
- **Savings shown at small scale.** The compute result covers Pythia-160M and GPT-2 medium. Gemma SAEs are moved and evaluated, but no stitched training run is reported for them.
- **No interpretability check after training.** The efficiency claim rests on reconstruction. Whether a stitched and fine-tuned SAE has features as interpretable as one trained from scratch is not measured. Starting inside A's subspace could bias it toward A's features and away from what is new in B.

**What is load-bearing and may not transfer.** The stitch is trained on OpenWebText, so anything rare there is at risk: uncommon languages, code, chat tokens. If your target behavior lives in such data, the first thing to try is adding that data to the stitch's training mix. That is my suggestion, not a result from the paper.

**What would change my mind.** I would trust the 50% figure at scale if a Gemma-2-9B SAE started from the 2B stitch beat a scratch run at *matched final quality*, with dead features and interpretability scores reported. I would drop the "semantic features are left behind" reading if the gap vanished once structural and semantic features were matched on firing frequency.

## When to use this

| Situation | Worth trying? |
| --- | --- |
| You own a good SAE on a small model and need one on its larger sibling | Yes, as initialization |
| You want the large model's SAE with no training at all | No, unexplained variance rises 2 to 3.5 times |
| You have labeled probe data for the small model only | Yes, and refit the probe if you can |
| You want to steer a common, well-represented behavior | Yes, but re-measure the steering strength |
| You want to steer something rare, or something tied to chat tokens | Not without retraining the stitch on such data |
| The two models have different tokenizers or training data | Untested here |

On that last row, two related posts are useful. [Plato's Key](/blog/paper-reading/ai-interpretability/platos-key-shared-geometry-language-models) uses an even more restricted map, a rotation with scale and shift, to move hidden states between frozen LLMs. [Thinking in Different Spaces](/blog/paper-reading/ai-interpretability/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch) shows a linear map that works in one domain and collapses in another, which echoes the language results here.

For why a moved dictionary should not be read as *the* feature list of either model, see [Sparse Autoencoders Do Not Find Canonical Units of Analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis).

## References

1. Alan Chen, Jack Merullo, Alessandro Stolfo, Ellie Pavlick. *Transferring Linear Features Across Language Models With Model Stitching.* NeurIPS 2025. [arXiv:2506.06609](https://arxiv.org/abs/2506.06609)
2. [Plato's Key: One Rotation Lets a Frozen LLM Use Another LLM's Hidden State](/blog/paper-reading/ai-interpretability/platos-key-shared-geometry-language-models)
3. [Thinking in Different Spaces: Translating One LLM's Hidden State Into Another's](/blog/paper-reading/ai-interpretability/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch)
4. [Sparse Autoencoders Do Not Find Canonical Units of Analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis)
