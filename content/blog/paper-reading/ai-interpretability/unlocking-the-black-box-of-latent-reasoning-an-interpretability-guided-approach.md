---
title: "Unlocking the Black Box of Latent Reasoning: Probing Continuous Thoughts, Then Steering Them"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Chang, Bai and colleagues probe CoConut and CODI continuous thoughts with CKA, a linear mapper, causal edits and a learned energy, then turn each finding into a training-free, norm-preserving decode-time intervention, and why the reported one-point gains need a careful read."
tags: ["paper-reading", "interpretability", "latent-reasoning", "coconut", "codi", "continuous-thought", "slerp", "activation-steering", "cka", "representation-geometry", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Unlocking the Black Box of Latent Reasoning: An Interpretability-Guided Approach to Intervention"
  authors: "Shuochen Chang, Tong Bai, Xiaofeng Zhang, Qianli Ma, Qingyang Liu, Zhaohe Liao, Yibo Miao, Li Niu"
  venue: "ACL 2026 (long)"
  url: "https://aclanthology.org/2026.acl-long.1568/"
---

> [!tldr]
> - **Claim.** The continuous thoughts in CoConut and CODI style latent reasoners are not opaque noise. They line up geometrically with explicit chain-of-thought states, they can be mapped to those states with one linear layer, the early ones act as causal hubs, and a learned energy falls monotonically along the chain.
> - **Why it matters.** Each finding becomes a training-free edit applied to the cached thought vectors at decode time: transport toward the mapped CoT state, rotate an early thought toward an anchor, project toward the embedding codebook, or step downhill on the energy. No weights change.
> - **Most surprising result.** Transplanting a whole latent sequence from one problem into another moves the answer toward the donor's answer in 48.3% of measured cases, versus 30.0% for transplanting explicit CoT text.
> - **Where it is thin.** Every accuracy gain is between +0.4 and +1.8 points, reported on single runs with no variance, with hyperparameters picked on one model and dataset. Several definitions (the accuracy ratio, the directional percentage, the loss in the gradient edit) are never spelled out.

Latent reasoning is the bet that a model can think without talking. Instead of writing "Janet has 16 eggs, she eats 3, so 13 remain" as tokens, the model writes six vectors into a reserved span of its own context and then emits the answer. It is faster and the bandwidth per step is a whole hidden state instead of one token. The price is that nobody can read the scratchpad.

This ACL 2026 paper asks two questions in sequence. First, is there anything in those vectors we can recognise as reasoning? Second, if there is, can we use that knowledge to push the vectors in a better direction at inference time? The second is the interesting one: an explanation that predicts which edit helps beats a pretty PCA plot.

I read the ACL Anthology version (pages 34019 to 34032 of the proceedings). All numbers below come from it unless marked author-computed.

## 1. What a continuous thought is

![Figure 1 from Chang et al. (2026): explicit chain-of-thought decodes a token at every step, while CoConut-style latent reasoning feeds the last hidden state back in as the next input embedding](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-fig1.webp)

Start with an ordinary causal language model with parameters $\theta$. Explicit CoT trains on visible reasoning tokens. Latent reasoning instead reserves $K$ positions inside the prompt that correspond to no vocabulary item, and fills them one at a time.

The filling rule is the whole idea. At latent position $\ell_k$, the input embedding is simply the last-layer hidden state from the previous position:

$$
z_k \triangleq h^{(L)}_{\ell_k - 1}, \qquad \tilde{E}_{\ell_k} \leftarrow z_k .
$$

Here $h^{(L)}_t \in \mathbb{R}^d$ is the final-layer hidden state at position $t$, $d$ is the model width, $L$ is the number of layers, $z_k$ is the $k$-th continuous thought, and $\tilde{E}$ is the prompt's embedding matrix after the latent slots have been written. The answer $y$ is then decoded normally, conditioned on $\tilde{E}$.

Think of a calculator that keeps its intermediate result on the display. Explicit CoT prints each intermediate number, rounds it to something writable, then types it back in. The latent loop never rounds. Nothing supervises the $z_k$ directly: the training loss only scores the visible answer tokens, so whatever the thoughts encode, they learned it because it helped the answer.

The paper studies two recipes in this family. **CoConut** fills the placeholders through a curriculum of latent-span optimisation. **CODI** distils a long explicit CoT into a short continuous sequence through self-distillation. Both use a latent span of $K = 6$ in every experiment here, on Qwen3-8B, Llama-3.1-8B and Llama-3.2-3B, trained on 8 A100 GPUs for about 24 hours per model.

## 2. Probe one: do the thoughts look like CoT?

The first hypothesis is that the six thoughts are a compressed version of a textual chain. To test it you need something to compare against. The authors run the same model with explicit CoT under teacher forcing, find the boundary of each textual step $t$, and take the final hidden state at that boundary as the step's representation $c_t(x)$ for input $x$.

The latent side has no step boundaries, so they average a small block of consecutive thoughts heuristically assigned to step $t$:

$$
\bar{z}_t(x) \triangleq \frac{1}{|K(t)|} \sum_{k \in K(t)} z_k(x),
$$

where $K(t)$ is the set of latent indices aligned with step $t$.

Three probes then compare $\bar{z}_t$ with $c_t$ over 1,000 GSM8K training problems.

| Probe | What it asks | Result |
| --- | --- | --- |
| Linear CKA | Is the arrangement of problems the same in both spaces? | 0.72 |
| Linear mapper, cosine | Can one linear layer turn a thought into its CoT state? | 0.75 (identity map scores 0.61 lower) |
| Lexical probe | Does the LM head read the step's top tokens off the thought? | top-1 token accuracy 0.38 |

### CKA, the shape test

Centered Kernel Alignment ignores where the points sit and asks whether the *pattern of similarities* between problems matches. If problem A and problem B are close in latent space, are they also close in CoT space? With $\tilde{Z}_t$ and $\tilde{C}_t$ as matrices whose rows are the centred latent surrogates and CoT states for a batch of problems:

$$
\mathrm{CKA}(\tilde{Z}_t, \tilde{C}_t) = \frac{\lVert \tilde{Z}_t^{\top} \tilde{C}_t \rVert_F^{2}}{\lVert \tilde{Z}_t^{\top} \tilde{Z}_t \rVert_F \, \lVert \tilde{C}_t^{\top} \tilde{C}_t \rVert_F}.
$$

$\lVert \cdot \rVert_F$ is the Frobenius norm. The score is 1 when the two point clouds are related by a rotation and uniform scaling, and near 0 when their similarity structures are unrelated. The paper computes it on batches of 64 steps.

A tiny example: take three problems whose latent surrogates sit at distances 1, 1 and 2 from each other, and whose CoT states sit at 2, 2 and 4. Positions differ completely, but every distance is doubled, so the similarity pattern is identical and linear CKA is 1. That is what "shared scaffold" means here.

### The mapper, the content test

CKA can be high even if no simple function connects the two spaces. So the second probe trains a linear map $f_\phi : \mathbb{R}^d \to \mathbb{R}^d$ to send each $\bar{z}_t$ to its $c_t$, minimising cosine distance:

$$
\mathcal{L}_{\cos}(\phi) = \mathbb{E}_{t,x}\big[\, 1 - \cos\big(f_\phi(\bar{z}_t(x)),\, c_t(x)\big) \big].
$$

A mean cosine of 0.75 after mapping, against a baseline 0.61 lower with no mapping, says the step information is mostly linearly decodable. The third probe skips training altogether: push $\bar{z}_t$ through the model's own final layer norm and unembedding, $p_{\text{vocab}}(\cdot \mid z) = \mathrm{softmax}(W\,\mathrm{LN}(z) + b)$, and check whether the top token matches the step's top token. It does 38% of the time.

![Figure 2 from Chang et al. (2026): in PCA space, latent points and CoT points start apart, the linear mapper moves latents onto CoT clusters, and the overlay arrows show a systematic displacement](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-fig2.webp)

Two cautions. The paper reports CKA only as "greater than random" without giving the random value, and CKA on 64 points in a space of several thousand dimensions can be inflated by a few dominant directions. And 38% top-1 is far above chance over a vocabulary of over 100,000 tokens, but it also means the thought decodes to the wrong word most of the time. "Compressed" is doing real work in "compressed, faithful encoding".

## 3. Probe two: which thoughts actually matter

Correlation is not use: a thought can resemble a CoT step and still be ignored. So the second probe edits the cached thoughts and measures what happens to the log-probability of the target answer $y^{\star}$:

$$
\Delta \log p_{\text{tgt}} \triangleq \log p\big(y^{\star} \mid I(Z)\big) - \log p\big(y^{\star} \mid Z\big),
$$

where $Z = z_{1:K}$ is the latent sequence and $I$ is the intervention. Three families of $I$ are used.

- **Ablation (drop@k).** Truncate the sequence after the $k$-th thought. This locates where the information lives.
- **Targeted edits.** A small, norm-preserving change to an early thought, either a rotation toward an answer-supporting direction or a single normalised gradient step. This tests steerability.
- **Transplant.** Copy the entire latent sequence from a donor problem into a recipient. This tests whether the sequence carries a reusable plan.

![Table 2 from Chang et al. (2026): ablation of early thoughts flips answers, small norm-preserving edits raise the target log-probability, and latent transplants move answers toward the donor more often than explicit CoT transplants](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-fig4.webp)

The ablation curve is the cleanest result. Removing every thought flips 10.7% of answers. Keeping only the first one already brings that down to 8.7%, and the paper's Figure 3 shows the flip rate dropping to 2.9%, then 2.4%, and finally 1.4% as more early thoughts are kept. Most of the causal weight sits in the first two or three slots. That is where the phrase "causal hub" comes from, and the interventions that follow target $z_2$ specifically.

The edits are the strongest evidence of controllability: the rotation flips 21.5% of answers with $\Delta \log p = +0.85$, and the gradient step flips 24.1% with $+1.02$. Positive $\Delta \log p$ means the edit made the target answer more likely on average, so the edits push in the intended direction.

The transplant row needs a slower read. A latent transplant flips only 2.5% of answers, while an explicit CoT transplant flips 95.0%. The paper's headline is the third column: among outcomes, latent transplants move toward the donor's answer 48.3% of the time against 30.0% for text. The definition of that "Directional %" is not given. If it is computed over the flipped cases only, then roughly 48.3% of 2.5%, about 1.2% of all recipients (author-computed), adopted the donor's answer. A real signal, but a very thin slice.

## 4. Probe three: the geometry that makes the loop stable

Why does feeding a raw hidden state back in work at all, when the transformer was trained on token embeddings? The paper offers two answers.

### Weight tying turns decoding into a nearest-neighbour snap

In a model with tied embeddings, the output projection is the transpose of the input embedding matrix, $W_o = E^{\top}$. At low temperature, picking the next token is

$$
\hat{\imath} = \arg\max_i \, \langle h, e_i \rangle ,
$$

where $e_i$ is the embedding row of token $i$. So "decode a token, then embed it" is the map $T(h) = e_{\hat{\imath}}$: snap $h$ to the nearest point of the embedding codebook (nearest by inner product, which matches cosine when norms are similar). The latent loop simply skips the snap and feeds $h$ itself. That is a good continuous approximation of the discrete cycle exactly when $\lVert h - T(h) \rVert_2$ is small, when the hidden state already sits near some token. The paper calls the distance the **tying gap**, and argues that untied embeddings widen it.

![Redrawn: decoding then re-embedding snaps the hidden state onto the nearest token in the codebook, while the latent loop feeds the hidden state forward unchanged; the tying gap is the distance it skips](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-1.webp)

The supporting number is an "accuracy ratio" $r_{\text{Acc}}$ of 2.97 for tied models versus 1.15 for untied ones. The ratio is never defined, and the paper does not say which models were tied. That matters, because according to their public configurations Qwen3-8B and Llama-3.1-8B ship with untied embeddings while Llama-3.2-3B ties them (this is my reading of the released model configs, not something the paper states). The geometric argument is elegant; the evidence for it is one undefined number.

### A monotone energy along the chain

The second hypothesis is that the chain moves from an "unresolved" state to a "resolved" one. To test it, the authors train a scalar energy $H : \mathbb{R}^d \to \mathbb{R}$ (a two-layer MLP with hidden width equal to $d$) with a margin ranking loss along the chain, from the last question token through the thoughts to the first answer token:

$$
\mathcal{L}_{\text{rank}} = \mathbb{E}\Big[\max\big(0,\; \gamma - (H(x_t) - H(x_{t+1}))\big)\Big],
$$

where $x_t$ and $x_{t+1}$ are consecutive states and $\gamma$ is the margin. The loss is zero only when each step lowers the energy by at least $\gamma$. The result: 99.0% of chains are strictly monotone and the Spearman rank correlation exceeds 0.99.

![Redrawn: an illustrative learned energy falling across the last question token, the six thoughts and the first answer token, with one small downhill step drawn inside its trust region](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-3.webp)

The catch: $H$ was *trained* to decrease along these chains. A flexible MLP that achieves its training objective will look monotone on the data it was fit to. The paper does not say whether the 99.0% is measured on held-out chains, or compare against a control such as the same loss trained on shuffled or random-walk trajectories. Without that, the monotonicity shows that a decreasing function *exists*, which is close to guaranteed for any sequence of distinct points, not that the model's computation is a contractive descent.

## 5. From findings to five decode-time edits

Section 4 of the paper turns each probe into an intervention on the cached latents. Algorithm 1 unifies them: compute a guidance target $v^{\star} = \Phi(z_k)$, take a unit step toward it scaled by the thought's own norm, then blend with a manifold projection $\Omega$:

$$
z_{\text{steer}} = z_k + \alpha \, \frac{v^{\star} - z_k}{\lVert v^{\star} - z_k \rVert}\, \lVert z_k \rVert, \qquad z'_k = (1-\lambda)\, z_{\text{steer}} + \lambda\, \Omega(z_{\text{steer}}).
$$

$\alpha$ is the step size relative to the thought's length, and $\lambda$ the strength of the projection. The principle running through all five is **preserve the norm**: change the direction gently, never the magnitude the next layer expects.

| Intervention | From which probe | What it does |
| --- | --- | --- |
| A. Mapper-guided transport | CKA and mapper | Rotate the mean of the final two thoughts toward its mapped CoT state, re-add residuals, project onto top principal components of the embedding matrix |
| B.1 Answer-anchored slerp | Causal hubs | Rotate $z_2$ toward the final thought of the nearest training exemplar |
| B.2 Gradient edit | Causal hubs | One normalised gradient step on $z_2$, scaled by its norm |
| C.1 Weight-tying projection | Tying gap | Pull the hidden state toward its expected token embedding |
| C.2 Energy descent | Monotone energy | One trust-region step downhill on $H$ |

### Slerp, the workhorse

Spherical linear interpolation appears in both A and B.1, so it is worth building properly. For two unit vectors $a$ and $b$ separated by angle $\Omega_{ab}$, slerp walks along the great circle between them:

$$
\mathrm{slerp}(a, b; \alpha) = \frac{\sin\big((1-\alpha)\,\Omega_{ab}\big)}{\sin \Omega_{ab}}\, a + \frac{\sin\big(\alpha\, \Omega_{ab}\big)}{\sin \Omega_{ab}}\, b .
$$

At $\alpha = 0$ you get $a$, at $\alpha = 1$ you get $b$, and every intermediate point has unit length. The B.1 edit normalises both vectors, slerps, then restores the original length:

$$
z'_2 = \lVert z_2 \rVert \; \mathrm{slerp}\!\left(\frac{z_2}{\lVert z_2 \rVert}, \frac{t}{\lVert t \rVert}; \alpha\right).
$$

The anchor $t$ comes from retrieval: encode the test prompt with the latent model, find the training exemplar with the most similar final prompt state by cosine, and use that exemplar's final thought.

![Redrawn: slerp rotates thought 2 a small way along the arc toward the anchor direction while keeping its length, whereas a straight-line mix lands inside the circle and shortens the vector](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-2.webp)

A worked number shows why this beats a straight average. Let the thought and the anchor be unit vectors 60 degrees apart. Their midpoint by linear mixing has length $\cos 30^{\circ} \approx 0.87$ (author-computed), so a plain average silently shrinks the thought by 13%. Slerp at $\alpha = 0.5$ lands on the same direction at length exactly 1. The tuned value for B.1 is $\alpha = 0.10$, a turn of about 6 degrees in this example: a nudge, not a replacement.

### The gradient edit and the energy step

B.2 takes one step against the gradient of a loss $L$, with the step normalised and rescaled by the thought's length:

$$
z'_2 = z_2 - \eta \, \lVert z_2 \rVert \, \frac{\nabla_{z_2} L}{\lVert \nabla_{z_2} L \rVert + \varepsilon}.
$$

$\eta$ is the relative step size (tuned to 0.20) and $\varepsilon$ prevents division by zero. The paper describes $L$ as increasing "the likelihood of the correct answer". Fine for the causal probe, where the target is known. For the accuracy results the paper never says which answer counts as "correct" at test time. If the gold label enters $L$, B.2 is an oracle-assisted upper bound, not a deployable method. If it is a self-consistency or confidence objective, the paper should say so.

C.2 is the same idea on the learned energy, with a trust region of radius $\rho \lVert h_\ell \rVert$ around the state:

$$
h'_\ell = h_\ell - \mathrm{Proj}_{B(0,\, \rho \lVert h_\ell \rVert)}\big(\eta\, \nabla H(h_\ell)\big),
$$

with $\rho = 0.25$, so no step can move the state by more than a quarter of its length. C.1 is simpler still: compute the expected embedding under the previous output distribution, $\tilde{e}_\ell = E^{\top} \mathrm{softmax}(o_{\ell-1}/\tau)$, and mix $h'_\ell = (1-\alpha) h_\ell + \alpha \tilde{e}_\ell$ with $\alpha = 0.20$ and $\tau = 1$. It is the tying-gap argument made operational: shrink the gap by pulling the state toward the codebook.

## 6. Results

The evaluation covers GSM8K (in-domain), GSM-Hard and SVAMP (out of domain), and StrategyQA (commonsense), across the three models and two paradigms.

![Table 4 from Chang et al. (2026): GSM8K, GSM-Hard and SVAMP accuracy for CoConut and CODI on Qwen3-8B, Llama-3.1-8B and Llama-3.2-3B, with every intervention family improving on the no-intervention baseline](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-fig5.webp)

A compressed view of the Qwen3-8B rows:

| Setting | No intervention | Best edit | Gain |
| --- | --- | --- | --- |
| CoConut, GSM8K | 50.4 | 52.2 (B.2 gradient) | +1.8 |
| CODI, GSM8K | 62.1 | 63.5 (A mapper) | +1.4 |
| CoConut, GSM-Hard | 14.1 | 15.5 (B.1 slerp) | +1.4 |
| CODI, GSM-Hard | 17.9 | 19.3 (C.2 energy) | +1.4 |
| CODI, StrategyQA | 80.9 | 82.4 (B.1 slerp) | +1.5 |

Across all 120 intervention cells in Tables 4 and 5, every single one is positive, ranging from +0.4 to +1.8. The paper's reading is that the latent structures exploited are fundamental to the paradigm. Note also what the baselines say on their own: CODI beats CoConut by roughly 12 to 17 points on GSM8K at every scale, a far larger effect than any intervention.

![Redrawn: the five GSM8K gains for Qwen3-8B CoConut plotted against a 1.4-point reference line, one standard error of a single GSM8K score near 50%](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-4.webp)

How big is a point on GSM8K? The test set has 1,319 problems, so +1.8 points is about 24 problems and +0.4 is about 5 (author-computed). The binomial standard error of a single accuracy near 50% on 1,319 items is $\sqrt{0.25/1319} \approx 0.014$, about 1.4 points (author-computed). That is not the right test for a paired comparison on the same questions, which could be tighter if an edit changes only a handful of answers. But the paper reports neither seeds nor paired statistics, so the reader cannot tell. What *is* informative is the consistency: 120 positive cells out of 120 would be unlikely if every effect were pure noise, though the cells share models, datasets and a single tuning run, so they are far from independent.

![Figure 4 from Chang et al. (2026): accuracy as each intervention's main hyperparameter varies on Qwen3-8B CoConut GSM8K, with the chosen settings starred against the no-intervention baseline](/imgs/blogs/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach-fig6.webp)

The sensitivity curves show smooth peaks, and every y-axis spans only about two points, which is the whole size of the effect being tuned. They are worrying in another way. Table 6 says the grid search ran on "the GSM8K validation set", but its "Acc." column (51.9, 51.6, 52.2, 51.0, 51.4) is identical to the Qwen3-8B CoConut GSM8K test numbers in Table 4, and the text says the optimal column "corresponds to the results reported in the main paper". Either the validation and test numbers coincide exactly, or the headline cell was tuned on test. The other eleven model and dataset combinations reuse those settings unchanged, which is the honest part.

**What is load-bearing and may not transfer.** All gains are on models the authors trained themselves at $K = 6$; the edits assume a short latent span with a few early hubs. The retrieval anchor for B.1 needs a cache of training-set latents. And C.2 needs a separately trained energy MLP per model. The paper's only stated cost is "a marginal computational overhead".

## 7. Critique

**What is strong.** The paper does the thing interpretability papers rarely do: it closes the loop. Each probe yields a prediction about which edit should help, the edit is applied without retraining, and the prediction holds in direction everywhere. The norm-preserving design is principled and the slerp construction is a clean, reusable tool.

**What is weak.**

- **Effect sizes against noise.** One-to-two-point gains, single runs, no confidence intervals, no paired tests.
- **Undefined metrics.** $r_{\text{Acc}}$, "Directional %", and the specific loss $L$ in B.2 are not defined. The last one decides whether B.2 is deployable.
- **Monotonicity by construction.** The energy is trained to decrease; showing it decreases needs held-out chains and a control trajectory.
- **Label inconsistency in the ablation.** Table 2 lists drop@0 (remove all) at 10.7% and drop@1 at 8.7%, while Figure 3 labels its first two bars drop@1 and drop@2 with the same values. The two cannot both be right about where the information sits.
- **Notation reuse.** $\eta$ and $\alpha$ each mean two or three different things across the interventions, which makes reimplementation guesswork.
- **Tuning on the headline cell,** as discussed above.

**The counter-reading.** A sibling paper on this site, [Observable Patterns Are Not Explanations](/blog/paper-reading/ai-interpretability/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r), runs matched controls on the same CoConut and CODI family and finds that the patterns people read out of latent thoughts also appear in models that lack the supposed mechanism. That is exactly the control this paper is missing for CKA and the energy probe. The two papers agree on one thing: intervening on a small slice of the thoughts moves the answer. They disagree on whether the readable structure is the reason.

**Missing ablations.** A random-direction edit with the same norm as each intervention, to separate "this direction helps" from "any small perturbation helps". The interventions on an untrained-latent baseline. And combinations: does A plus B.2 stack, or do they push the same few answers?

**What would change my mind.** If a same-norm random rotation of $z_2$ produced gains of similar size, I would read the results as regularisation rather than interpretability-guided steering. Conversely, if the authors released per-question paired results showing that B.2 with a label-free objective fixes a consistent set of problems across seeds, I would accept the "interpretability unlocks capability" claim at face value.

## References

- Chang, S., Bai, T., Zhang, X., Ma, Q., Liu, Q., Liao, Z., Miao, Y., Niu, L. (2026). *Unlocking the Black Box of Latent Reasoning: An Interpretability-Guided Approach to Intervention.* ACL 2026, Long Papers, pp. 34019–34032. [https://aclanthology.org/2026.acl-long.1568/](https://aclanthology.org/2026.acl-long.1568/) (PDF: [https://aclanthology.org/2026.acl-long.1568.pdf](https://aclanthology.org/2026.acl-long.1568.pdf))
- Hao, S. et al. (2024). *Training Large Language Models to Reason in a Continuous Latent Space* (CoConut). arXiv:2412.06769.
- Shen, Z. et al. (2025). *CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation.* arXiv:2502.21074.
- Kornblith, S. et al. (2019). *Similarity of Neural Network Representations Revisited* (CKA). arXiv:1905.00414.
- On this site: [Observable Patterns Are Not Explanations](/blog/paper-reading/ai-interpretability/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r), and [Looped Transformers](/blog/machine-learning/large-language-model/looped-transformers-depth-without-parameters) for the architectural cousin of hidden-space reasoning.
