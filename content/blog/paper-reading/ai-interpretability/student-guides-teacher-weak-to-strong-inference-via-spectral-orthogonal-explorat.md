---
title: "Student Guides Teacher: Using a Weak Model to Push a Strong One Out of Its Own Rut"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Spectral Orthogonal Exploration measures reasoning collapse as falling effective rank, estimates a Teacher model's bias subspace from eight look-ahead samples, and lets a weaker Student pick the 8-token nudge that points out of it."
tags: ["paper-reading", "spectral-orthogonal-exploration", "effective-rank", "reasoning-collapse", "representation-geometry", "test-time-scaling", "interpretability", "weak-to-strong", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-fig1.webp"
excerpt: "When a strong model is stuck on a wrong idea, sampling at higher temperature mostly reshuffles words. This paper treats the rut as a low-rank subspace in hidden-state space and asks a weaker model for a short phrase that points out of it."
paper:
  title: "Student Guides Teacher: Weak-to-Strong Inference via Spectral Orthogonal Exploration"
  authors: "Dayu Wang, Jiaye Yang, Weikang Li, Jiahui Liang, Yang Li, Deguo Xia, Jizhou Huang"
  venue: "ACL 2026 (Long Papers), pages 16716 to 16733; read from the ACL Anthology camera-ready PDF"
  url: "https://aclanthology.org/2026.acl-long.761/"
---

> [!tldr]
> **Claim.** When a strong LLM fails a hard math problem, its hidden states over the failing trace drift into a low-dimensional "bias manifold", and its effective rank keeps falling. Spectral Orthogonal Exploration (SOE) estimates that subspace from eight look-ahead samples, asks a weaker Student model for eight short 8-token probes, and splices in the probe whose Teacher hidden state has the largest share of energy outside the subspace. The Teacher then continues from there.
>
> **Why it matters.** It is a concrete, cheap recipe for turning a geometric diagnosis (low effective rank) into an inference-time intervention, and it uses the weak model for diversity rather than for supervision.
>
> **Most surprising result.** On the AIME 2024 and AIME 2025 problems that Qwen3-4B fails under greedy decoding, Pass@16 roughly doubles, from 38.5% to 76.9% and from 35.3% to 70.6%, using Gemma-3-4B as the Student, a model that solves only 13.3% and 6.7% of those benchmarks on its own.
>
> **Where it is weak.** Interventions are placed on traces already known to be wrong, the subsets are small (my count suggests 13 and 17 problems on AIME), the "orthogonality" scores sit below what a random direction would score, and the random-probe ablation closes much of the gap.

Ask a strong model the same hard question sixteen times at temperature 0.7 and you often get sixteen phrasings of one wrong idea. The authors call this **reasoning collapse**: sampling produces lexical variety, not semantic variety. This post walks through the paper's diagnosis, the three pieces of linear algebra the method leans on, the results, and the places the evidence is thinner than the headline numbers suggest.

It sits in the same cluster as [STARS](/blog/paper-reading/ai-interpretability/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin), which also tries to make parallel generations differ in hidden-state space rather than in tokens.

## The picture the paper starts from

The paper's opening figure is a cartoon. A broad, high-dimensional cloud of "healthy" reasoning states funnels into a narrow ribbon, the **bias manifold**. Everything not on that ribbon is the **orthogonal complement**, where the authors locate the corrective ideas the model never reaches.

![Figure 1 from Wang et al. (2026): reasoning collapse drawn as a transition from a high-dimensional healthy reasoning manifold to a low-rank bias manifold, with corrective directions in the orthogonal complement](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-fig1.webp)

The paper's analogy is Brownian motion on a plane: however much noise you inject, a particle confined to a 2D sheet never moves into the third dimension. Temperature is that noise.

That framing leads to a principle the method is built on, stated in the introduction as basic linear algebra: to escape a subspace you need a vector with a nonzero component in its orthogonal complement. The paper's bet is that a different, weaker model is a good source of it, because it was not trained into the same rut.

## Technique 1: measuring collapse with effective rank

**The problem.** "The model is stuck in a loop" is a judgment about text. The authors want a number computed from hidden states that falls when the model's thinking narrows.

**The analogy.** Picture a choir. If every singer holds a different note, the sound has many independent voices. If almost everyone drifts onto the same note, you still have the same number of singers, but you effectively hear one or two voices. Effective rank counts the voices you actually hear.

**The mechanism.** Take the last-layer hidden states of the most recent $k$ tokens, center them, form their covariance, and look at how its variance is spread across directions. Even spread means high effective rank. Variance concentrated in one or two directions means low effective rank.

**The math.** Stack hidden states $h_i \in \mathbb{R}^{1 \times d}$ (a row vector per token, $d$ the model width) and compute the local covariance over a window of $k$ tokens ending at step $t$:

$$
\Sigma_t = \frac{1}{k-1} \sum_{i=t-k+1}^{t} (h_i - \mu_t)^{\top} (h_i - \mu_t)
$$

Here $\mu_t$ is the mean of those $k$ states, and $\Sigma_t$ is a $d \times d$ matrix. Let $\lambda_1, \dots, \lambda_d$ be its eigenvalues and normalize them into shares $\tilde{\sigma}_j = \lambda_j / \sum_i \lambda_i$, which sum to one like a probability distribution. Effective rank (Roy and Vetterli, 2007) is the exponential of that distribution's Shannon entropy:

$$
\mathrm{EffRank}(\Sigma_t) = \exp\Big( -\sum_{j=1}^{d} \tilde{\sigma}_j \log \tilde{\sigma}_j \Big)
$$

If variance is split evenly over $m$ directions, the entropy is $\log m$ and the effective rank is exactly $m$. If one direction holds everything, it is 1.

**A worked example.** The figure below uses two toy spectra over eight directions (author-computed, not from the paper). The healthy window spreads variance from 0.20 down to 0.06 and gets an effective rank of about 7.5. The collapsed window puts 0.70 on the first direction and scraps on the rest, and its effective rank drops to about 2.9, even though all eight directions are still technically nonzero.

![Two bar charts over eight directions: a healthy window with variance shares from 0.20 to 0.06 and effective rank 7.5, and a collapsed window with 0.70 on the first direction and effective rank 2.9](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-2.webp)

**What they measured.** The pilot study samples Qwen3-4B-Instruct-2507 at temperature 0.7 on AIME 2024, AIME 2025, OlympiadBench and Omni-Math. It keeps only traces that are both wrong and longer than 4,000 tokens, then tracks effective rank with a window of $k = 64$. The model width is $d = 2560$.

![Figure 3 from Wang et al. (2026): effective rank of the hidden-state covariance against token step on four math benchmarks, decaying from around 25 toward the low teens as long wrong traces proceed](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-fig3.webp)

Effective rank falls steadily on all four benchmarks, and Appendix B repeats this for Qwen3-8B and QwQ-32B.

**When it fails.** With a 64-token window the covariance has rank at most 63, so calling the result "$\ll d$" compares a windowed statistic with the full width. And repetitive text alone lowers effective rank, since repeated tokens have nearly identical hidden states.

The authors test that confound on AIME 2025, comparing the rank drop between the first and last 500 tokens across four cohorts.

| Trace cohort | Avg. rank drop |
| --- | --- |
| Short and correct (under 4k tokens) | 4.82% |
| Short and wrong (under 4k tokens) | 19.65% |
| Long and correct (over 5k tokens) | 13.14% |
| Long and wrong (over 5k tokens) | 27.04% |

Short wrong traces already lose about four times as much rank as short correct ones, before any long looping. That is the strongest evidence in the paper that rank decay tracks failure and not only verbosity. It is still a correlation: nothing here shows that low rank causes the wrong answer rather than reflecting it.

## The pipeline at a glance

SOE runs in three phases, and the paper's Figure 4 shows them in order.

![Figure 4 from Wang et al. (2026): the SOE pipeline, with a greedy Teacher trace truncated at a candidate collapse point, Monte Carlo look-ahead paths defining the bias manifold, Student candidate probes, and the chosen orthogonal probe stitched in before the Teacher resumes](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-fig4.webp)

1. **Greedy trace and monitoring.** The Teacher solves the problem greedily. Traces that end in a wrong answer are cut at reasoning milestones (the appendix example uses three, at the starts of successive "Step" headers), giving a set of prefixes.
2. **Micro-SVD and probe selection.** At each cut point, the Teacher samples $N = 8$ look-ahead continuations, and their hidden states define a local bias subspace. The Student (temperature 1.0) proposes $M = 8$ candidate probes of exactly $L = 8$ tokens, and the most orthogonal one wins.
3. **Ejection and resumption.** The winning probe is appended to the prefix and the Teacher continues sampling at temperature 0.7.

Notice that phase 1 needs to know the greedy answer is wrong, which the paper calls a "post-hoc intervention setting".

## Technique 2: estimating the bias subspace cheaply (Micro-SVD)

**The problem.** To know which directions count as "inside the rut", you need the principal directions of the Teacher's likely next states. A full $d \times d$ covariance at $d = 2560$ has about 6.5 million entries, and you would need many samples to estimate it well.

**The analogy.** If you only have eight photos of a crowd, you do not need a city-sized map to describe where those eight people stand. You can describe them relative to each other, with an 8-by-8 table of similarities, and recover the main directions from that.

**The mechanism.** From the truncated context $x_{\lt t}$, sample $N$ short look-ahead trajectories from the Teacher. Turn each into one aggregated hidden state, center them, and do the eigen-decomposition on the small $N \times N$ Gram matrix instead of the big covariance.

**The math.** With aggregated states $h_1, \dots, h_N \in \mathbb{R}^d$ and mean $\hat{\mu} = \frac{1}{N}\sum_i h_i$, stack the centered states as columns:

$$
H = [\, h_1 - \hat{\mu}, \; \dots, \; h_N - \hat{\mu} \,] \in \mathbb{R}^{d \times N}
$$

The sample covariance is $\hat{C} = \frac{1}{N-1} H H^{\top}$, which is $d \times d$. The Gram matrix $G = H^{\top} H$ is only $N \times N$. Both share their nonzero eigenvalues. Solve $G v_k = \lambda_k v_k$ and lift each eigenvector back to the hidden space:

$$
u_k = \frac{1}{\sqrt{\lambda_k}} \, H v_k
$$

Each $u_k$ is a unit-length principal direction in $\mathbb{R}^d$. The bias subspace $\mathcal{M}_t$ is spanned by the top few, collected as columns of $U_{\parallel}$.

![Matrix size comparison: a 2560 by 2560 covariance with about 6.5 million entries next to an 8 by 8 Gram matrix with 64 entries, which shares the same nonzero eigenvalues](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-3.webp)

**A worked check.** Why does $u_k$ have unit length? Its squared norm is $\frac{1}{\lambda_k} v_k^{\top} H^{\top} H v_k = \frac{1}{\lambda_k} v_k^{\top} G v_k = \frac{1}{\lambda_k}\lambda_k = 1$, using $\|v_k\| = 1$. And it is an eigenvector of $H H^{\top}$ because $H H^{\top} (H v_k) = H (G v_k) = \lambda_k (H v_k)$. That is the whole trick: two lines of algebra and an 8-by-8 eigen-solve.

**When it fails.** This is the part of the paper I would push hardest on. Eight centered samples span at most seven directions, so the bias subspace can never be more than 7-dimensional inside a 2560-dimensional space. The paper calls $\hat{C}$ an "unbiased estimator" of the true covariance, which is true entry by entry. It does not make the top eigenvectors of an 8-sample estimate reliable. The paper also never reports how many top directions $k$ it keeps (the same letter is used for the 64-token window), or how a trajectory's states are "aggregated" into one $h_i$ (mean pooling, last token, which layer). Both choices matter for reproduction.

## Technique 3: Orthogonal Latent Stitching

**The problem.** Given the bias subspace, pick which of the Student's short phrases to splice in. You want the one that pulls the Teacher's state furthest out of the rut.

**The analogy.** You are stuck in a north-south valley and friends shout directions. "Keep walking north" keeps you stuck; "climb the east wall" gets you out. You rank suggestions by how much of each points across the valley rather than along it.

**The mechanism.** Feed each candidate probe $s_j$ through the Teacher, conditioned on the same prefix, to get its latent $z_j = \mathrm{Forward}_{\pi_\theta}(s_j \mid x_{\lt t})$. Subtract the look-ahead mean, remove the part that lies in the bias subspace, and measure what is left.

**The math.** The projector onto the bias subspace is $P_{\parallel} = U_{\parallel} U_{\parallel}^{\top}$. The orthogonal residual of candidate $j$ is

$$
r_j = (I - P_{\parallel})(z_j - \hat{\mu})
$$

and the selected probe maximizes the share of the centered latent's energy that lives in that residual, with a small $\epsilon > 0$ to avoid dividing by zero:

$$
s^{*} = \arg\max_{s_j \in C_{\text{Student}}} \frac{\|r_j\|^2}{\|z_j - \hat{\mu}\|^2 + \epsilon}
$$

The score runs from 0 (the probe lies entirely inside the subspace) to 1 (entirely outside). By Pythagoras, $\|z_j - \hat{\mu}\|^2 = \|P_{\parallel}(z_j - \hat{\mu})\|^2 + \|r_j\|^2$, so the score is the squared sine of the angle between the centered probe and the subspace.

**A tiny worked example.** Take 3D space with the bias subspace equal to the floor, spanned by the first two axes. Four centered probes:

| Centered probe | Floor part | Residual | Score |
| --- | --- | --- | --- |
| (3, 4, 0) | (3, 4, 0) | (0, 0, 0) | 0 / 25 = 0 |
| (2, 2, 1) | (2, 2, 0) | (0, 0, 1) | 1 / 9 = 0.11 |
| (3, 0, 4) | (3, 0, 0) | (0, 0, 4) | 16 / 25 = 0.64 |
| (1, 1, 4) | (1, 1, 0) | (0, 0, 4) | 16 / 18 = 0.89 |

The last probe wins. The figure draws the same idea: one probe lies almost flat in the plane, one rises halfway, and the chosen one rises steeply, with its drop line splitting it into the part inside and the residual outside.

![Geometric sketch: three probe arrows from the mean look-ahead state; probe A lies almost in the Teacher's bias subspace with score 0.11, probe B rises with score 0.64, and probe C rises steeply with score 0.89 and is chosen, its dashed drop line separating the part inside the subspace from the residual outside](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-1.webp)

**When it fails.** A high score says the probe's state is unlike the look-ahead samples. It does not say the probe is useful. Gibberish, a language switch, or an irrelevant tangent could all score highly. The method relies on the Student's openings being sensible math, and nothing in the score enforces that.

### What the scores actually look like

Appendix A walks through one AIME 2025 geometry problem (find the area of a heptagon built from point reflections). The eight Teacher look-ahead samples are nearly identical: seven of them start "Understand the configuration. We have triangle". The Student's eight probes and their scores are reproduced on the number line below.

![Number line from 0.70 to 1.00 with the eight Student probe scores from the paper's worked example, from 0.7196 for "First, let's find the" up to 0.9844 for the chosen "Let A(x1", and a separate marker at 0.9973 for a random direction](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-4.webp)

The winner, "Let A(x1", starts a coordinate setup, a genuinely different strategy from the Teacher's vector-area approach. Other coordinate openings score 0.98, while restatements ("First, let's find the") score lowest, so the score does rank strategy shifts above restatements.

Now a calibration point, my own arithmetic and not in the paper. If the bias subspace has 7 dimensions inside 2560, a uniformly random direction keeps on average $(2560 - 7)/2560 \approx 0.997$ of its energy outside it, and every probe scores below that. Hidden states are far from isotropic, so this is not the right null either, but it means "high orthogonality" (Figure 10) carries less information than it sounds. A proper null, such as scores for the Teacher's own sampled 8-token openings, is missing.

## Results

The Teacher is Qwen3-4B-Instruct-2507 and the Student is Gemma-3-4B-IT, chosen because a different architecture and training mix should give it a different bias manifold. Evaluation is on the **difficult subset**: problems the Teacher fails under greedy decoding. Omni-Math is restricted to difficulty 8 or higher. Everything uses temperature 0.7 for the Teacher and an 8,192-token cap.

First, how weak is the Student? Under greedy decoding (Table 2):

| Benchmark | Teacher | Student |
| --- | --- | --- |
| AIME 2024 | 50.0% | 13.3% |
| AIME 2025 | 33.7% | 6.7% |
| MATH-500 | 86.8% | 71.2% |
| OlympiadBench | 45.3% | 27.7% |
| Omni-Math (hard) | 18.3% | 4.2% |

The headline numbers, Pass@16 on the difficult subset (Table 1):

| Method | AIME 24 | AIME 25 | MATH-500 | OlympiadBench | Omni-Math (hard) |
| --- | --- | --- | --- | --- | --- |
| Self-consistency baseline | 38.5% | 35.3% | 33.7% | 11.7% | 14.5% |
| SOE | 76.9% | 70.6% | 45.9% | 15.5% | 20.8% |
| Relative gain | +99.7% | +100.0% | +36.2% | +32.5% | +43.4% |

The abstract's "+62.4% average accuracy" is the mean of the five relative gains. The average absolute accuracy goes from 26.7% to 45.9%, which is +71.8% if you compute it on the averages (author-computed). The jumps on AIME are large; on the harder OlympiadBench and Omni-Math they are a few points.

Beyond self-consistency, three further comparisons:

- **Against a process-reward-model Best-of-N** with sampling positions and trajectory counts matched to SOE (Table 4), SOE leads 76.9% to 69.2% on AIME 2024, 70.6% to 58.8% on AIME 2025, and 45.9% to 41.0% on MATH-500.
- **Across pairs and scales** (Table 3), SOE helps with DeepSeek-R1-Distill-Qwen-7B or Mistral-7B as the Student, and with Qwen3-8B or Qwen3-32B as the Teacher. For Qwen3-32B with Gemma as Student, AIME 2024 goes from 11.1% to 55.6%. Note that in this table the "Student" is sometimes the larger model, so "weak-to-strong" means different more than smaller.
- **Beyond math** (Table 7), ZebraLogic moves from 56.2% to 58.7% and HumanEvalPlus from 10.0% to 16.7%, labelled preliminary.

![Figure 5 from Wang et al. (2026): distinct correct solutions found against compute budget in tokens on five math benchmarks plus their average, with SOE curves rising well above the self-consistency baseline](/imgs/blogs/student-guides-teacher-weak-to-strong-inference-via-spectral-orthogonal-explorat-fig5.webp)

Figure 5 measures exploration efficiency: the number of semantically distinct correct solutions found per token of compute, where two solutions count as the same if their Jina embeddings have cosine similarity of 0.95 or more. SOE's curves keep climbing while the baseline flattens, and the paper reports +113.7% average efficiency. Table 9 shows the ordering holds for thresholds from 0.80 to 1.00.

On cost, one intervention takes about 0.46 seconds on an A800 with vLLM, which the authors put at 12.8% overhead per problem; Table 6 shows SOE still wins after dividing its correct-sample count by 1.128.

### The ablation that matters most

The key question is whether the geometry is doing the work, or whether any outside phrase would knock the Teacher out of its rut. Table 8 answers it on AIME 2025:

| Setting | Pass@16 (AIME 2025) |
| --- | --- |
| Self-consistency baseline | 35.29% |
| Random Student probe (no geometric filter) | 58.82% |
| SOE (most orthogonal probe) | 70.59% |

A random Student probe already captures about two-thirds of SOE's improvement (23.5 of 35.3 points, author-computed). That is an important finding in its own right: most of the gain comes from injecting a short phrase from a different model, and the orthogonality filter adds the rest. The seed study (Table 10) shows SOE at 64.71% to 70.59% across three seeds while the baseline ranges from 29.41% to 41.18%.

## What is load-bearing and might not transfer

Several things in the setup carry more weight than the headline makes obvious.

- **The oracle.** Interventions are applied only to problems where greedy decoding is known to be wrong, and the cut points come from those known-wrong traces. In deployment you do not know which answers are wrong. The paper does not test a detector (for example, an effective-rank threshold) that decides when to intervene without labels, and it does not report SOE on the full benchmark including problems greedy already solves.
- **Small denominators.** The AIME percentages factor cleanly into small fractions. 38.5% and 76.9% equal 5/13 and 10/13; 35.29%, 58.82% and 70.59% equal 6/17, 10/17 and 12/17 (author-computed). If those denominators are right, the AIME 2025 ablation gap between random and orthogonal probes is two problems, and the seed spread is the size of that gap.
- **Pass@16 accounting.** SOE produces three intervened contexts per problem (one per cut point) and also spends eight Teacher look-aheads and eight Student probes at each. How the 16 attempts split across cut points is never stated.
- **White-box access.** The method needs hidden states from the Teacher, so closed API models are out, as the limitations section says.

There are also inconsistencies. With 30 AIME problems, a greedy accuracy of 33.7% (Table 2, AIME 2025) is impossible: 10/30 is 33.3% and 11/30 is 36.7%, and a 17-problem difficult subset would imply 43.3%. For AIME 2024, 50.0% greedy implies 15 failures, yet Table 1 fits 13. Table 6 reports a different AIME 2024 baseline (42.86%) under an undefined "sample accuracy" metric, and the hidden-state matrix is $d \times N$ in Section 4.2 but $N \times d$ in Section 6.1. None of this breaks the idea, but it makes the exact numbers hard to trust to the last point.

## The theory, briefly

Section 6 offers two propositions to explain why collapse happens at all. Proposition 1 argues that if a layer's inputs lie in a subspace $S$, a simplified attention head outputs a convex combination of value vectors in $W_V S$, so it cannot create new directions. Proposition 2 uses the standard inequality

$$
\mathrm{rank}(A H_t) \le \min\big(\mathrm{rank}(A), \, \mathrm{rank}(H_t)\big)
$$

for an attention update $H_{t+1} = A H_t$, and argues that as attention concentrates on a few anchor tokens, the rows of $A$ grow similar and the rank shrinks.

These are illustrations, not proofs about real models. Both bound algebraic rank, while the measurements concern effective rank, which can fall with no change in algebraic rank. Both also ignore the residual stream, multiple heads and the fresh token embedding added at every step, the very mechanisms that keep real transformers from collapsing. Read Section 6 as motivation.

The [spectral-plateau](/blog/paper-reading/ai-interpretability/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms) and [concepts-whisper](/blog/paper-reading/ai-interpretability/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme) posts are good companions here. Both warn that low-variance directions in an LLM's spectrum are not empty, which cuts against treating the orthogonal complement of the top directions as unexplored territory.

## Critique

**What is strong.** The diagnosis is measurable, the matched-control table tests the obvious confound, Micro-SVD is the right engineering choice for eight samples, and the random-probe ablation is reported honestly even though it shrinks the method's margin.

**What is weak.** The headline setting relies on knowing the answer is wrong, the difficult subsets are tiny, and the orthogonality score has no null distribution. The causal story (low rank causes failure, and orthogonality causes the fix) is suggested, not tested. A direct test would compare probes matched on content but different in score, or report the correlation between a probe's score and whether the resumed trace ends up correct.

**Missing ablations.** Filtering the Teacher's own 8-token openings by the same score would separate "a different model's voice" from "any out-of-subspace phrase", and sweeping $N$, $M$, $L$ would show how much depends on the 7-dimensional ceiling.

**What would change my mind.** If SOE, run on the full benchmark with an effective-rank trigger instead of ground truth, still beat matched-compute self-consistency by a clear margin, and if the gain over a random Student probe held up on a few hundred problems rather than seventeen, I would treat the geometric selection as a real ingredient rather than a modest refinement on top of "splice in something from another model".

## References

- Wang, D., Yang, J., Li, W., Liang, J., Li, Y., Xia, D., and Huang, J. (2026). *Student Guides Teacher: Weak-to-Strong Inference via Spectral Orthogonal Exploration.* ACL 2026 (Long Papers), pages 16716 to 16733. [aclanthology.org/2026.acl-long.761](https://aclanthology.org/2026.acl-long.761/), [PDF](https://aclanthology.org/2026.acl-long.761.pdf). This post was written from the ACL Anthology camera-ready PDF.
- Code: [github.com/dayuwang401/spectral-orthogonal-exploration](https://github.com/dayuwang401/spectral-orthogonal-exploration)
- Roy, O. and Vetterli, M. (2007). *The effective rank: A measure of effective dimensionality.* EUSIPCO 2007.
- Dong, Y., Cordonnier, J.-B., and Loukas, A. (2021). *Attention is not all you need: Pure attention loses rank doubly exponentially with depth.* ICML 2021.
- Related on this site: [STARS: steering parallel generations apart](/blog/paper-reading/ai-interpretability/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin), [Capacity without access](/blog/paper-reading/ai-interpretability/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms), [Concepts whisper](/blog/paper-reading/ai-interpretability/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme).
