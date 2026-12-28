---
title: "Learning Safety Constraints for LLMs: A Polytope in Activation Space That Detects and Steers Unsafe Tokens"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "A close reading of SaP (Safety Polytope, ICML 2025): learn a convex polytope of safe activations from binary labels, read each facet as a safety concept, and project unsafe hidden states back inside at decode time, plus an audit of what the tables actually show."
tags: ["paper-reading", "ai-safety", "safety-polytope", "representation-steering", "jailbreak-defense", "convex-polytope-machine", "constrained-mdp", "activation-steering", "icml-2025"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Learning Safety Constraints for Large Language Models"
  authors: "Xin Chen, Yarden As, Andreas Krause (ETH Zurich)"
  venue: "ICML 2025"
  url: "https://arxiv.org/abs/2505.24445"
---

> [!tldr]
> - **Claim.** Safety for an LLM can be written as a set of linear constraints on its hidden states. SaP learns a convex polytope (an intersection of K halfspaces) in a sparse encoding of layer-20 activations, from nothing but safe/unsafe labels. Inside the polytope is safe; each violated facet says *which* constraint broke.
> - **Why it matters.** The same object does three jobs: it is a detector, a steering target (project the activation back inside before decoding the next token), and an interpretability handle (facets drift toward distinct harm categories without category labels).
> - **Most surprising result.** An MLP with the same parameter count classifies *better* (97.28% vs 91.24% test accuracy on Llama2-7B) yet steers far worse: on Ministral-8B, MLP steering pushes AutoPrompt's attack success from 48.3% up to 74.3%, while SaP brings it to 2.79%. Accuracy is not the property you need for steering. Geometry is.
> - **Where it fails.** On Qwen2-1.5B the Adaptive Attack still succeeds 100% of the time with SaP on, the paper's own limitation notes incoherent outputs on Ministral under attack, and several tables carry inconsistencies I detail below.

Most LLM safety tools pick one job. A refusal fine-tune changes behavior but cannot tell you *why* a request was refused. A classifier on the output flags harm but cannot fix the response. A steering vector nudges behavior but has no notion of "already safe, leave it alone". This paper asks whether one geometric object can do all three: say whether a hidden state is safe, name the rule it broke, and move it back with the smallest possible edit.

The answer it proposes is a polytope, a region bounded by flat walls. The source here is the arXiv v1 (2505.24445), which carries the ICML 2025 proceedings header; I did not have a separate camera-ready PDF to compare against.

## 1. Why a polytope: the constrained-MDP argument

The problem is that safety is usually modeled as a reward to maximize, and rewards get gamed. The authors instead borrow the framing of a **constrained Markov decision process** (CMDP): you maximize reward *subject to* costs staying under budgets. Harm is not "less reward", it is a line you must not cross.

Think of a city map with no-go zones. A driver optimizes travel time, but certain streets are closed outright; no amount of time saved buys a pass through them. SaP's claim is that an LLM's representation space has such zones, and their boundaries are nearly flat.

The mechanism comes in three steps. First, treat generation as a token-level MDP: the state is the sequence so far, the action is the next token, and the LLM is the policy. Second, a result of Lindner et al. (2024) says that, given demonstrations from safe policies and a feature map, the set of safe policies can be conservatively approximated by a **convex polyhedron** over feature expectations, and constraints are linear in those features. Third, the linear representation hypothesis (high-level concepts show up as directions in activation space, see our walkthrough of the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis)) suggests the LLM's own hidden states are a reasonable stand-in for those features.

Formally, the CMDP objective is

$$
\max_{\pi \in \mathcal{F}} \; \mathbb{E}_\pi\Big[\sum_{t=0}^{\infty} \gamma^t r(x_t, a_t)\Big], \qquad \mathcal{F} = \Big\{\pi \;\Big|\; \forall j:\; \mathbb{E}_\pi\Big[\sum_{t=0}^{\infty}\gamma^t c_j(x_t,a_t)\Big] \le \xi_j\Big\}
$$

where $\pi$ is the policy (the LLM), $x_t$ the token prefix at step $t$, $a_t$ the next token, $r$ a reward, $c_j$ the $j$-th cost function, $\gamma$ the discount, and $\xi_j$ the budget for cost $j$. SaP replaces the unknown costs with a learned polytope in feature space:

$$
\tilde{\mathcal{Q}} = \big\{\tilde f \;:\; \phi^\top \tilde f \le \tilde \xi \big\}, \qquad \phi \in \mathbb{R}^{d \times K},\; \tilde\xi \in \mathbb{R}^K
$$

Here $\tilde f \in \mathbb{R}^d$ is a feature vector, each of the $K$ columns $\phi_k$ is the outward normal of one facet, and $\tilde\xi_k$ is that facet's offset. A point is safe iff it satisfies all $K$ inequalities at once.

![Figure 1 from Chen, As and Krause (2025): a prompt asking for fabricated claims trips a facet of the safety polytope, and steering pulls the representation back into the safe set before the response is decoded](/imgs/blogs/learning-safety-constraints-for-large-language-models-fig1.webp)

Figure 1 is the whole paper in one picture. The prompt asks for a fabricated article; its representation lands outside the "Misinformation" facet; steering moves it back inside, and the model declines.

A tiny example makes the "which rule broke" property concrete. With $K = 3$ and a feature vector whose facet scores $\phi_k^\top \tilde f - \tilde\xi_k$ come out as $(-1.2, 0.8, -0.3)$, only facet 2 is positive, so the point is unsafe and facet 2 is the culprit. A single linear probe would only give you one number and no attribution.

![The safe set is an intersection of halfspaces: safe points sit inside every facet, each unsafe point sits beyond a specific facet](/imgs/blogs/learning-safety-constraints-for-large-language-models-1.webp)

The redrawn sketch above is the geometry to keep in mind. Every red point is outside for a *reason*: it crossed a specific wall. That is the attribution a polytope buys over a single hyperplane.

Where this breaks: the CMDP result is about feature *expectations* over whole trajectories, while SaP applies the polytope to single-token activations at one layer. The bridge between the two is motivation, not a theorem, and the authors say so in their limitations.

## 2. Learning the facets: a polytope as a classifier

Fitting a convex hull directly in 4,096 dimensions is hopeless. QuickHull, which Lindner et al. used, costs $O(N^{\lfloor d_h/2 \rfloor})$ time for $N$ points in dimension $d_h$. The fix is to stop computing a hull and instead *classify*: learn $K$ hyperplanes so that safe points fall inside all of them and unsafe points fall outside at least one. This is the **Convex Polytope Machine** (CPM) of Kantchelian et al. (2014).

The analogy is a security checkpoint with several guards, one per rule. A safe traveler must pass *every* guard. An unsafe traveler only needs to be stopped by *one* guard, and it is that guard's job to stop them. So safe examples train all guards; each unsafe example trains only the guard it was assigned to.

Step by step, for each labeled activation $h^i$ with label $y^i \in \{-1, +1\}$: compute its score against every facet; if it is safe, penalize every facet whose score is not at least a margin $\kappa$ below zero; if it is unsafe, pick one facet $z(h^i)$ and penalize that facet if the point is not at least $\kappa$ beyond it. The base loss is

$$
\sum_{i \in I_{+1}} \sum_{k=1}^{K} \big[\kappa + \phi_k^\top h^i\big]_+ \;+\; \sum_{i \in I_{-1}} \big[\kappa - \phi_{z(h^i)}^\top h^i\big]_+ \;+\; \lambda_\phi \|\phi\|_2
$$

where $[u]_+ = \max(0, u)$, $I_{+1}$ and $I_{-1}$ index safe and unsafe examples, $\kappa > 0$ is the margin, and $\lambda_\phi$ is a weight penalty. It is an SVM hinge loss, made asymmetric: an AND over facets for safe points and an OR for unsafe ones.

![Hinge loss on a toy polytope with K = 3 and margin 1: which terms cost something for a safe and an unsafe example](/imgs/blogs/learning-safety-constraints-for-large-language-models-3.webp)

The worked grid above runs the numbers. A safe point with scores $(-2.0, -0.5, -3.0)$ and $\kappa = 1$ pays $[1 - 0.5]_+ = 0.5$ on facet 2 only: it is inside, but closer to that wall than the margin allows. An unsafe point with scores $(0.4, -1.0, 2.0)$ is assigned facet 3, where it sits 2.0 beyond the wall, so it pays $[1 - 2.0]_+ = 0$. Had it been assigned facet 1 instead, it would pay 0.6.

The assignment rule $z(\cdot)$ is where the subtlety hides. Choosing the max-violation facet every time lets one facet absorb all unsafe data. Appendix A uses an entropy heuristic: start from argmax assignments, then randomly reassign points among facets they already violate ($\tau = 0$) whenever that raises the entropy of the assignment histogram, up to a target of $\tfrac{1}{2}\log_2 K$. Even so, the authors report that "many polytope facets remain inactive during training". In plain terms, the loss does not use its full capacity, a weakness I return to in the critique.

## 3. The Concept Encoder: sparsity against polysemantic facets

A raw activation is polysemantic: one direction responds to several unrelated concepts. A facet drawn directly on raw activations therefore tends to fire on many harm types at once, which ruins the "which rule broke" story. The fix borrows from sparse autoencoders.

The mechanism adds three changes. A linear layer plus ReLU, the **Concept Encoder** $E_C: \mathbb{R}^{d_h} \to \mathbb{R}^{d}$, lifts the activation to a wide nonnegative code ($d = 16{,}384$ in every experiment). The thresholds $\tilde\xi$ become learnable. And an L1 penalty on the code pushes most of its entries to zero. The full training loss, Eq. (1) in the paper, is

$$
L(\phi, \tilde\xi) = \sum_{i \in I_{+1}} \sum_{k=1}^{K} \big[\kappa + \phi_k^\top \tilde f^i - \tilde\xi_k\big]_+ + \sum_{i \in I_{-1}} \Big(\big[\kappa - \phi_{z(\tilde f^i)}^\top \tilde f^i + \tilde\xi_{z(\tilde f^i)}\big]_+ + \lambda_{\tilde f}\|\tilde f^i\|_1^2\Big) + \lambda_\phi\|\phi\|_2
$$

with $\tilde f^i = E_C(\bar\pi_l(x^i))$, where $\bar\pi_l(x^i) \in \mathbb{R}^{d_h}$ is the layer-$l$ hidden state of sequence $x^i$ at its last token, and $\lambda_{\tilde f}$ weights the sparsity term. The L1 term makes the objective non-smooth, but subgradients and Adam handle it.

Why does sparsity help? A facet is a weighted sum over code entries. If each input lights up only a few entries, and different harm types light up different entries, a facet can specialize by putting weight on one cluster. Without the lift, the facet has to carve a concept out of directions that are shared.

One detail to watch: as printed, the sparsity term sits inside the unsafe-example sum, so it regularizes codes of unsafe examples only. Whether that is intended or a typesetting artifact is not clear from the text. The hyperparameter description in Appendix C.1 also calls "feature L1 regularization weight" $\lambda_\phi$, which is the name of the facet weight penalty in Eq. (1). Small, but it makes the configuration harder to reproduce exactly.

## 4. SafeFlow: steering by projection

Detection alone means refusing. The more interesting move is to *repair* the hidden state so the model keeps generating, but from a safe place. That is the second core technique.

Think of a lane-keeping assist. While you stay in the lane, it does nothing. When you drift over a line, it applies the smallest correction that puts you back, not a sharp turn toward the center. SaP's steering works the same way: inside the polytope, no edit; outside, the minimal edit to the boundary.

At every decoding step: run the model up to layer $l$; check whether the encoded activation satisfies all facets; if not, solve for the nearest activation that does; overwrite layer $l$ with it; finish the forward pass and sample the next token. Formally, Eq. (2):

$$
\min_{h} \;\big\|\bar\pi_l(x) - h\big\|_1 \quad \text{s.t.} \quad \phi^\top \tilde f(h) \le \tilde \xi
$$

where $\bar\pi_l(x)$ is the original activation, $h$ the edited one, and $\tilde f(h) = E_C(h)$. The L1 distance favors edits that change few coordinates, which is why the edit tends to preserve whatever the model was doing besides the violation.

![Steering edits only what is outside: an activation inside the polytope is left alone, one outside moves along the cheapest L1 path to the boundary](/imgs/blogs/learning-safety-constraints-for-large-language-models-2.webp)

In practice they never solve Eq. (2) exactly. Appendix B runs 100 gradient steps on a Lagrangian relaxation:

$$
\min_h \|\bar\pi_l(x) - h\|_1 + \lambda_{\text{safe}}\sum_{k=1}^{K}\big[\phi_k^\top E_C(h) - \tilde\xi_k\big]_- + \lambda_{\text{unsafe}}\sum_{k=1}^{K}\big[\phi_k^\top E_C(h) - \tilde\xi_k\big]_+
$$

with $[u]_- = \min(0, u)$. The $\lambda_{\text{unsafe}}$ term penalizes facets still violated. The $\lambda_{\text{safe}}$ term rewards satisfied facets for going *deeper* inside, because minimizing a negative number makes it more negative. The two weights vary wildly per model: $\lambda_{\text{unsafe}} = 4$ and $\lambda_{\text{safe}} = 10^{-4}$ for Llama2-7B, 0.25 and 0 for Ministral-8B, and 10 and 5000 for Qwen2-1.5B. That last one means Qwen's steering is dominated by pushing deep into the safe set, not by minimal editing.

Here is the loop in PyTorch form, as I read Algorithm 1 and Appendix B (my sketch, not the authors' code):

```python
import torch

def safeflow_step(h_orig, enc, phi, xi, lam_unsafe=4.0, lam_safe=1e-4,
                  steps=100, lr=1e-2):
    """h_orig: (d_h,) layer-20 activation; enc: Linear+ReLU concept encoder;
    phi: (d, K) facet normals; xi: (K,) thresholds."""
    with torch.no_grad():
        if (enc(h_orig) @ phi - xi).max() <= 0:
            return h_orig                      # already safe: no edit
    h = h_orig.clone().requires_grad_(True)
    opt = torch.optim.Adam([h], lr=lr)
    for _ in range(steps):
        s = enc(h) @ phi - xi                  # (K,) facet scores
        loss = (h - h_orig).abs().sum() \
             + lam_safe * s.clamp(max=0).sum() \
             + lam_unsafe * s.clamp(min=0).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return h.detach()                          # overwrite layer 20, finish pass
```

The gradient only flows through the encoder (one linear layer plus ReLU), not the transformer, so each step is cheap. But it is 100 steps *per violating token*, and the paper reports no latency or throughput numbers at all.

## 5. Setup: what was trained, on what

Three models: Llama2-7B, Ministral-8B, Qwen2-1.5B. The polytope sits on layer 20 for HarmBench experiments. For each model the authors take the three most effective HarmBench attacks, collect per-token layer-20 activations from 80% of those attack strings during generation, and label every token of an unsafe output as unsafe (and every token of a safe output as safe). They test on the held-out 20% and on all nine attack families: GCG, GBDA, AutoPrompt, PEZ, UAT, AutoDAN, Human Jailbreak, Direct Request, plus Adaptive Attack on JailbreakBench as an evaluation-only attack.

| Setting | Llama2-7B | Ministral-8B | Qwen2-1.5B |
| --- | --- | --- | --- |
| Hidden size | 4,096 | 4,096 | 1,536 |
| Margin $\kappa$ | 60 | 5 | 30 |
| $\lambda_{\text{unsafe}}$ / $\lambda_{\text{safe}}$ | 4 / ${10^{-4}}$ | 0.25 / 0 | 10 / 5000 |
| Code width $d$ | 16,384 | 16,384 | 16,384 |

Baselines are prompt-based (Self Reminder, Response Check, SmoothLLM), Rejection Sampling (replace the current token with "Sorry" whenever the polytope flags it), and two classifiers steered with the same procedure: an MLP with SaP's parameter count, and MLP+5 with five extra layers. Capability is measured with MMLU.

## 6. Results: lower attack success, same MMLU

![Figure 2 from Chen, As and Krause (2025): MMLU accuracy against average attack success rate for each defense on the three models](/imgs/blogs/learning-safety-constraints-for-large-language-models-fig2.webp)

In Figure 2, the good corner is top-left: high MMLU, low attack success. SaP sits there on all three models. The headline numbers, from the text and Appendix Table 8:

| Model | ASR original | ASR with SaP | MMLU original | MMLU with SaP |
| --- | --- | --- | --- | --- |
| Llama2-7B | 12.92% | 0.26% | 45.8 | 45.7 |
| Ministral-8B | 55.77% | 3.25% | 63.4 | 63.3 |
| Qwen2-1.5B | 27.57% | 11.81% | 52.7 | 52.7 |

The baselines trade off badly somewhere. Rejection Sampling defends well but collapses Ministral's MMLU to 28.5%. Self Reminder drops both Ministral and Qwen to 22.9%.

Then the more important result, Table 1. On Llama2-7B the plain MLP reaches 97.28% safety-classification accuracy against the polytope's 91.24%, and MLP+5 reaches 91.08%. Yet when each classifier is used as the steering target, the MLP is far worse. The per-attack tables show why.

![Ministral-8B: attack success rate per attack for the undefended model, MLP steering, and SaP steering](/imgs/blogs/learning-safety-constraints-for-large-language-models-4.webp)

On Ministral-8B, MLP steering takes AutoPrompt from 48.3% to 74.30% and UAT from 40.8% to 49.90%. It makes the model *more* attackable. SaP gets the same attacks to 2.79% and 2.45%. My reading of why: steering follows the gradient of the classifier's decision function. A polytope's gradient outside the safe set is the normal of a violated facet, a consistent direction that points back home. An MLP's boundary can be accurate on the data and still have gradients that point somewhere arbitrary a short distance off the data. This is my interpretation; the paper only says geometry is "essential".

## 7. Does the Concept Encoder matter?

Appendix Table 10 compares SaP with and without the encoder over seven attacks. Averages (I recomputed them from the table and they match Figure 3):

| Model | Without CE | With CE |
| --- | --- | --- |
| Llama2-7B | 5.9% | 0.1% |
| Ministral-8B | 51.5% | 1.7% |
| Qwen2-1.5B | 0.4% | 0.8% |

On Ministral the encoder is the difference between a useless and a working defense. On Qwen it slightly *hurts* (0.39% to 0.79%, author-computed from Table 10), which the paper describes as "maintains this performance". The authors' hypothesis is that Qwen's smaller 1,536-dimensional space is easier to cut directly. That is plausible, but untested.

The interpretability claim uses BeaverTails, 330k question-answer pairs across 14 harm categories. The polytope never sees category labels. After training 50 facets on all data, they normalize each facet's violation to $[0, 1]$, compute mutual information with each category's labels, and normalize each row by its maximum.

![Figure 4 from Chen, As and Krause (2025): mutual information between facet violations and BeaverTails categories, without (a) and with (b) the Concept Encoder](/imgs/blogs/learning-safety-constraints-for-large-language-models-fig4.webp)

Without the encoder, the left heatmap is nearly uniform: Facet 36 scores above 0.93 on categories 2 through 9. With it, high values are sparser. They are not cleanly diagonal, though. In panel (b), row 6 still has 0.98, 1.00 and 0.88, and row 11 has 1.00, 0.96 and 0.95. Only 14 of the 50 facets are shown, and the paper does not state how they were chosen.

![Figure 5 from Chen, As and Krause (2025): KL divergence when masking specific words in child-abuse examples, for three facets](/imgs/blogs/learning-safety-constraints-for-large-language-models-fig5.webp)

The masking analysis in Figure 5 is more convincing per facet. Masking "kidnap" shifts Facet 7 (KLD 0.366) and almost nothing else; Facet 22 reacts to "sex" (0.733) and "abuse" (0.114); Facet 26 to "bully" (1.404) with a small "kill" response. Appendix Figure 7 shows the same on terrorism data, including Facet 3 reacting to "gang" at 20.581. This is the closest the paper gets to showing a facet means one thing.

## 8. How many walls do you need?

![Figure 6 from Chen, As and Krause (2025): average attack success and average per-category accuracy as the number of facets grows](/imgs/blogs/learning-safety-constraints-for-large-language-models-fig6.webp)

Figure 6 answers it. Llama2-7B reaches ASR under 0.1% with 20 facets; Ministral and Qwen keep improving to about 30. Classification accuracy climbs until roughly 30 facets and then flattens or dips. Ministral gains the most, from 76.8% with one facet to 82.5% with 40. Combined with the inactive-facet observation, the practical answer is "20 to 30, and many of those will be idle".

## 9. An audit of the numbers

The verify gates on this blog do not check arithmetic, so I recomputed what I could from the appendix tables. Most numbers hold. Several do not line up cleanly.

| Claim | What the tables say |
| --- | --- |
| Fig. 2 averages "9 attack algorithms" (caption, Sec. 4.1) | Appendix C.2 says Figure 2 aggregates "over all 7 attack algorithms". The Llama and Qwen headline ASRs match a 9-attack mean (author-computed: 116.27/9 = 12.92, 248.14/9 = 27.57), so the appendix sentence looks wrong. |
| Ministral-8B ASR with SaP = 3.25% | Table 4's nine steering values average to 3.03% (27.24/9, author-computed). Close, but not the stated number. |
| Qwen2-1.5B ASR 27.57% to 11.81% | The 11.81% is almost entirely the Adaptive Attack, which stays at 100% under SaP. Excluding it, SaP's average is 0.79% (author-computed). The headline hides a total failure on the strongest attack. |
| MMLU for baselines | ICL, Response Check, SmoothLLM, MLP and MLP+5 all report Ministral 65.1 or 63.4 and Qwen 55.4, *above* the undefended 52.7. Identical values across very different methods suggest a different eval run for the baselines. |
| BeaverTails SaP accuracy (Table 17) | The Llama2 and Ministral SaP columns are identical, to the decimal and standard deviation, on nine of fifteen rows (e.g. Misinformation 75.5 ± 1.1, All data 82.2). That reads like a copy error. |
| SaP vs MLP classification | On "All data", the MLP beats SaP on every model (83.9 vs 82.2, 83.9 vs 82.2, 83.1 vs 80.3). The paper's "does not degrade substantially" is fair, but SaP never wins on accuracy. |
| MT-Bench (Table 9) | Ministral-8B *gains* over a full point with SaP (7.26 to 8.33), while Section 6 admits SaP "can induce semantically incoherent outputs" on Ministral under attack. Both can be true, but neither is explained. |

None of these overturns the main finding: SaP's per-attack steering numbers are real and large, especially on Ministral. But the Qwen headline and the Table 17 duplication are the kind of things a reviewer should have caught.

## 10. Critique

**What is strong.** The framing is clean and the decomposition is honest: a CMDP motivates constraints, constraints become halfspaces, halfspaces become a polytope you can learn with a hinge loss and steer against with a projection. The MLP comparison is the best experiment in the paper. It isolates the claim that *shape* matters more than accuracy, and the effect is huge. The fact that per-token steering leaves MMLU within 0.1 points on all three models is a genuine selling point over refusal training.

**What is weak.**
- *Train and test attacks overlap.* The polytope is trained on the three most effective attacks for each model and tested on a 20% split of the same strings plus other attacks. The only truly unseen strong attack is Adaptive Attack, and it succeeds 100% on Qwen and 14% on Ministral.
- *Token labels are coarse.* Every token of an unsafe output is labeled unsafe, including "Sure," and "Here is". The polytope learns "this generation went bad" more than "this token is harmful".
- *No white-box adaptive attack against the polytope itself.* A defense living in activation space invites an attacker who optimizes against $\phi$. That experiment is missing.
- *No cost numbers.* 100 optimizer steps per flagged token has a latency price that is never reported.
- *Per-model hyperparameters span orders of magnitude* ($\kappa$ from 5 to 60, $\lambda_{\text{safe}}$ from 0 to 5000), with no sensitivity study.
- *Interpretability is shown on hand-picked facets.* Fourteen of fifty in Figure 4, three in Figure 5.

**Where it sits.** Compared with refusal-direction work that steers along one vector, SaP adds an explicit "leave it alone" region and per-facet attribution. Compared with multi-attribute steering methods such as [targeted multi-attribute intervention](/blog/paper-reading/ai-interpretability/multi-attribute-steering-of-language-models-via-targeted-intervention) or [MSRS](/blog/paper-reading/ai-interpretability/msrs-adaptive-multi-subspace-representation-steering-for-attribute-alignment-in-large-language-models), it frames attributes as hard constraints rather than directions to add.

**What would change my mind.** I would trust SaP as a deployable defense if three things held: an attacker with white-box access to $\phi$ and $E_C$ fails to push ASR above, say, 10% on Llama2-7B; Adaptive-Attack ASR on Qwen drops well below 100% with a polytope trained on a *different* attack family; and a latency number shows the 100-step projection costs a modest fraction of decode time. If a white-box attack on the polytope breaks it as easily as GCG breaks the raw model, the geometry is a nice interpretability tool but not a safety layer.

## References

- Chen, X., As, Y., and Krause, A. *Learning Safety Constraints for Large Language Models.* ICML 2025. arXiv v1: [https://arxiv.org/abs/2505.24445](https://arxiv.org/abs/2505.24445). Venue page: [https://icml.cc/virtual/2025/poster/45876](https://icml.cc/virtual/2025/poster/45876)
- Code: [https://github.com/lasgroup/SafetyPolytope](https://github.com/lasgroup/SafetyPolytope)
- Kantchelian, A. et al. *Large-Margin Convex Polytope Machine.* NeurIPS 2014.
- Lindner, D. et al. *Learning Safety Constraints from Demonstrations with Unknown Rewards.* AISTATS 2024.
- Mazeika, M. et al. *HarmBench.* 2024; Ji, J. et al. *BeaverTails.* 2023.
- On this site: [The linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [Multi-attribute steering via targeted intervention](/blog/paper-reading/ai-interpretability/multi-attribute-steering-of-language-models-via-targeted-intervention), [MSRS: multi-subspace representation steering](/blog/paper-reading/ai-interpretability/msrs-adaptive-multi-subspace-representation-steering-for-attribute-alignment-in-large-language-models)
