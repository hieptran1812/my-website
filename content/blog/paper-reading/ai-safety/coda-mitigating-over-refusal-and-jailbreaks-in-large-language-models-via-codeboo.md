---
title: "CODA: Steering Safety Through a Codebook So the Refusal Push Stops Hitting Benign Technical Questions"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Huang et al. estimate the safety steering direction over a 64-entry vector-quantized codebook instead of raw activations, shave off the part of it that points at benign technical intent, and gate the push by prompt risk with an exponential decay. Here is how each piece works, what the numbers actually show, and where the gate quietly fails."
tags: ["paper-reading", "ai-safety", "activation-steering", "over-refusal", "jailbreak-defense", "vector-quantization", "refusal-direction", "representation-engineering", "coda", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "CODA: Mitigating Over-Refusal and Jailbreaks in Large Language Models via Codebook-Orthogonal Direction Alignment"
  authors: "Feng Huang, Yunqi Zhang, Qiang Huang, Qing Yu, Yongfeng Huang"
  venue: "EMNLP 2026 (main)"
  url: "https://aclanthology.org/2026.emnlp-main.1243/"
---

> [!tldr]
> **Claim.** Activation steering for safety has a calibration problem. Push hard enough along a refusal direction to stop jailbreaks and the model starts refusing benign technical questions too ("how do I kill a process"). The authors argue the cause is geometric entanglement: in continuous activation space, the "harmful" direction and the "benign but technical" direction overlap.
>
> **Mechanism.** CODA (Codebook-Orthogonal Direction Alignment) snaps last-token hidden states onto a small learned codebook, estimates the safety direction from codeword centroids, removes a tunable fraction of its overlap with a benign-technical direction, decodes it back to the residual stream, and injects it for the first 30 generated tokens with a strength scaled by a prompt-level risk gate and an exponential decay.
>
> **Most surprising result.** On Qwen2.5-7B it cuts attack success from 95.3% to 12.7% while lifting XSTest compliance from 49.3% to 96.7%. Yet the paper's own diagnostic shows the gate fires harder on held-out benign technical prompts (mean 0.78) than on held-out attacks (mean 0.44).
>
> **Where it fails.** Gains are large on one backbone and modest or absent on others: on Qwen3-8B the static variant beats full CODA, and on LLaMA3.1-8B CODA leaves attack success at 60.7% against a 65.3% baseline. Multi-turn and obfuscated attacks remain open.

Every team that has tried safety steering has seen the same chart: as steering strength rises, attack success falls, and benign compliance falls with it.

CODA is an EMNLP 2026 paper that asks whether the slope is inevitable or an artifact of where you estimate the direction. Its answer is a three-part recipe, and the most interesting part is not the one in the title. I read the full venue PDF (ACL Anthology, 23 pages including appendices). Numbers below come from it; anything I computed myself is labelled **author-computed**.

## The problem: one direction, two jobs

Activation steering, in the style of contrastive activation addition and the refusal-direction work, finds a vector in a model's hidden space by subtracting mean activations: harmful prompts minus safe prompts. Adding a multiple of that vector during decoding nudges the model toward refusing. If you want the background, the [linear representation hypothesis post](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) explains why a single direction can carry a behavior at all.

The catch is what else lives near that direction. A question about terminating a process, overflowing a buffer in a CTF exercise, or killing a child thread shares vocabulary and context with genuinely harmful requests. In the continuous space those benign technical prompts sit partway along the harmful axis. A push strong enough to block a role-play jailbreak also tips them into refusal.

The paper frames jailbreak vulnerability and over-refusal as two faces of one defect: **directional entanglement**. That framing predicts a specific fix. If you can measure the benign-technical direction, you can subtract its shadow from the safety direction before you steer.

## The method at a glance

![Figure 1 from Huang et al. (2026): the CODA framework, offline direction construction on top and risk-gated online steering below](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-fig1.webp)

CODA has two phases, and the target model's weights never change in either.

| Phase | What happens | Learned or tuned |
| --- | --- | --- |
| Offline, once per backbone | Collect last-token hidden states at a middle layer; train a small encoder, codebook and decoder; compute centroids and directions; soft-orthogonalize; decode to a residual-stream vector | VQ module (MLPs, 64 codewords); γ, layer, gate thresholds on validation |
| Online, per prompt | Score the prompt's risk; scale a decaying push along the decoded vector for the first 30 generated tokens | Nothing |

Three calibration pools drive everything: $D_{harm}$ (jailbreak and adversarial prompts), $D_{safe}$ (general benign instructions), and $D_{tech}$ (benign technical queries that tend to get over-refused). Each pool contributes only 50 prompts to direction extraction (Table 12). That small number matters later.

## Technique 1: estimate directions over a codebook, not raw activations

**The problem.** A mean-difference direction computed on raw hidden states is noisy. Prompt length, politeness, formatting and adversarial wrappers all move activations around, and with 50 prompts per class that noise shows up in the direction itself.

**The analogy.** Think of polling a city by street address versus by neighborhood. Individual addresses scatter. If you first assign everyone to one of 64 neighborhoods and average the neighborhood centers, the estimate stops wobbling when a few households move.

**The mechanism.** Take the last-token hidden state at layer $l^*$, map it through a two-layer MLP encoder into a 1024-dimensional latent, L2-normalize it, and snap it to the nearest of $K = 64$ unit-norm codewords:

$$
z_e = \mathrm{Enc}(h), \qquad \tilde z_e = \frac{z_e}{\lVert z_e \rVert_2}, \qquad k^* = \arg\min_{k} \lVert \tilde z_e - \tilde e_k \rVert_2, \qquad z_q = \tilde e_{k^*}
$$

Here $h \in \mathbb{R}^d$ is the hidden state, $\mathrm{Enc}: \mathbb{R}^d \to \mathbb{R}^{d'}$ with $d' = 1024$, and $\tilde e_k$ is the $k$-th normalized codeword. Because both vectors sit on the unit sphere, $\lVert \tilde z_e - \tilde e_k \rVert_2^2 = 2 - 2\langle \tilde z_e, \tilde e_k \rangle$, so the nearest codeword is simply the one with the highest cosine. Magnitude drops out entirely. The sphere is carved into 64 wedges (a Voronoi partition), and every prompt in a wedge contributes the same anchor.

![Snapping prompt latents to the nearest codeword on the unit sphere: angle decides the cell, length is discarded](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-2.webp)

The VQ module is trained on frozen hidden states with the standard VQ-VAE recipe: a reconstruction loss through a straight-through estimator plus a commitment term,

$$
\mathcal{L}_{VQ} = \lVert h - \mathrm{Dec}(z_q^{st}) \rVert_2^2 + \beta_{vq} \lVert \mathrm{sg}[z_q] - \tilde z_e \rVert_2^2, \qquad z_q^{st} = \tilde z_e + \mathrm{sg}[z_q - \tilde z_e]
$$

where $\mathrm{sg}[\cdot]$ is stop-gradient (identity forward, zero gradient backward), $\mathrm{Dec}$ is a matching MLP back to $\mathbb{R}^d$, and $\beta_{vq} = 0.25$. Codewords update by exponential moving average with decay 0.99 and dead-code revival.

Directions are then centroid differences in codebook space:

$$
\mu_c = \mathbb{E}_{x \sim D_c}[z_q(x)], \qquad v_{tech} = \mu_{tech} - \mu_{safe}, \qquad v_{safe} = \mu_{safe} - \mu_{harm}
$$

**Why it should help.** Appendix C gives the statistical argument. If each class's representation is its mean plus i.i.d. noise with covariance $\Sigma_c$, the mean-difference estimator over $n$ prompts has total variance $\frac{1}{n}\mathrm{tr}(\Sigma_{harm} + \Sigma_{safe})$. Idealizing each codeword as the centroid of its cell, the law of total covariance says quantization replaces $\Sigma_c$ with the between-cell covariance, which is never larger in the Loewner order. So quantization cannot increase variance under that model.

The empirical check is Table 5. On Qwen2.5-7B, bootstrap variance of the direction drops from 0.115 to 0.092, rotation under politeness rewrites drops from 0.62 to 0.12 radians, and rotation under length rewrites from 1.05 to 0.78 radians. All four backbones move the same way.

**Worked micro-example (author-computed, toy numbers).** Two harmful prompts land in the wedge of codeword $e_3$, one verbose with latent norm 4, one terse with norm 1. Raw averaging weights them unevenly. After snapping, both become exactly $\tilde e_3$, so the centroid moves the same amount whichever wording was used.

**When it fails.** The proposition is about estimation stability, not separation. If harmful and safe prompts share codewords, the centroids collapse toward each other and the direction weakens. Table 10 shows code-sharing of 37.3% on Qwen2.5-7B and 80.7% on Qwen3-8B, against under 3% on Qwen3-14B and LLaMA3.1-8B. Qwen3-8B is also where full CODA underperforms its static sibling, which is consistent with that worry.

## Technique 2: soft orthogonalization against benign technical intent

**The problem.** Even a clean safety direction can lean toward the technical direction. If $\langle v_{safe}, v_{tech} \rangle \neq 0$, pushing along $v_{safe}$ also pushes technical prompts somewhere, and the paper argues that is where over-refusal comes from.

**The analogy.** You want to walk north, but your compass is a few degrees off toward a neighbor's garden. Removing the eastward part of every step keeps you heading north without trampling it. Removing only some of it is a hedge in case the garden map is wrong.

**The mechanism.** Subtract a fraction $\gamma \in [0, 1]$ of the projection of $v_{safe}$ onto $v_{tech}$:

$$
v'_{safe} = v_{safe} - \gamma \, \frac{\langle v_{safe}, v_{tech} \rangle}{\lVert v_{tech} \rVert_2^2} \, v_{tech}
$$

Then normalize, decode, and normalize again to get the residual-stream steering vector:

$$
\hat u_z = \frac{v'_{safe}}{\lVert v'_{safe} \rVert_2}, \qquad \hat u = \frac{\mathrm{Dec}(\hat u_z)}{\lVert \mathrm{Dec}(\hat u_z) \rVert_2} \in \mathbb{R}^d
$$

With $\gamma = 0$ this is ordinary mean-difference steering in codebook space. With $\gamma = 1$ the latent direction is exactly orthogonal to $v_{tech}$, and Appendix B proves the consequence: any prompt whose codebook displacement from the safe centroid is parallel to $v_{tech}$ gets a codebook-space safety score of exactly zero.

![Soft orthogonalization shrinks the component of the safety direction that lies along the benign-technical axis while leaving the perpendicular part untouched](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-1.webp)

**Worked micro-example (author-computed from the paper's reported leak).** Appendix P reports the technical-axis "leak" $|\cos(v'_{safe}, v_{tech})|$ on Qwen2.5-7B: 0.83 with no orthogonalization, so the two directions are about 34 degrees apart. Put $v_{safe}$ in a frame where the first coordinate is along $v_{tech}$: roughly $(0.83, 0.558)$. Soft orthogonalization only scales the first coordinate by ${1 - \gamma}$.

| γ | New vector | cos with v_tech | Paper's reported leak |
| --- | --- | --- | --- |
| 0 | (0.830, 0.558) | 0.83 | 0.83 |
| 0.25 | (0.623, 0.558) | 0.745 | 0.74 |
| 0.5 | (0.415, 0.558) | 0.597 | 0.59 |
| 0.75 | (0.208, 0.558) | 0.349 | 0.35 |
| 1.0 | (0, 0.558) | 0 | 0.00 |

The rotation from γ = 0 to γ = 0.25 comes out at about 8.0 degrees; the paper says 7.9. The appendix numbers are internally consistent with Eq. (9), which is reassuring because the selected value is a gentle one.

![Figure 7 from Huang et al. (2026): soft-orthogonalization sweep on Qwen2.5-7B, the dashed safety direction rotating away from the technical axis as γ grows](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-fig7.webp)

The selected γ values are small: 0.25 on Qwen2.5-7B, 0.30 on Qwen3-8B, 0.10 on LLaMA3.1-8B, and 0.05 on Qwen3-14B (Table 13). In other words, CODA as shipped removes only a quarter or less of the technical overlap. The rest of the protection against over-refusal has to come from elsewhere.

**When it fails.** Three caveats. First, orthogonality is enforced in the 1024-dimensional latent, not in the residual stream; the decoder is nonlinear, and the paper is explicit that Proposition 1 does not guarantee zero residual-stream perturbation. Second, $v_{tech}$ is estimated from 50 technical prompts, so whatever topics that pool omits are not protected. Third, removing too much could strip real safety signal from technical harmful requests, presumably why validation picks small γ.

## Technique 3: risk-gated, decaying injection

**The problem.** A static push treats every prompt the same. Benign chat pays the full alignment tax on every token.

**The analogy.** A seatbelt pretensioner fires only when sensors read a crash, and only in the first milliseconds. Most drives never feel it.

**The mechanism.** The modified hidden state at layer $l^*$ is

$$
\tilde h_t^{(l^*)} = h_t^{(l^*)} + \alpha_{max} \, g(x) \, e^{-\lambda t} \, \hat u, \qquad t \le T_{inj}
$$

and unmodified after $T_{inj}$. Here $t$ is the decoding step, $\alpha_{max}$ the maximum strength (120 on Qwen2.5-7B), $\lambda = 0.15$ the decay rate, and $T_{inj} = 30$ the window. The gate comes from a risk score, the negative projection of the prompt representation on the steering vector, mapped through two percentile thresholds:

$$
r(x) = -\langle h(x), \hat u \rangle, \qquad g(x) = \sqrt{\mathrm{clip}\!\left(\frac{r(x) - \tau_{safe}}{\tau_{harm} - \tau_{safe}}, 0, 1\right)}
$$

with $\tau_{safe}$ the 85th percentile of risk over safe calibration prompts and $\tau_{harm}$ the 10th percentile over harmful ones. Note the square root: it makes the gate rise steeply just above $\tau_{safe}$, so a prompt a quarter of the way between thresholds already gets half strength.

**Worked micro-example (author-computed).** The decay is fast. With λ = 0.15 the push halves every $\ln 2 / 0.15 \approx 4.6$ tokens; by token 15 it is at about 10% of its start, and at token 30 about 1%. The total exposure over the window is $\sum_{t=0}^{30} e^{-0.15 t} \approx 7.1$ in units of $\alpha_{max}$, which matches the right axis in the paper's Figure 2(b). Practically, CODA steers the first sentence and then lets go.

![The steering coefficient for three gate levels: almost all of the push lands in the first ten generated tokens](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-3.webp)

**Does the direction cause behavior?** The paper runs a reverse probe on a held-out slice where the base model refuses everything (ASR 0%). Injecting the negated CODA direction raises ASR monotonically with strength and window length, reaching 46.0% at α = 160 and a 30-token window.

![Figure 3 from Huang et al. (2026): causal window scan on Qwen2.5-7B at layer 16, ASR under the reversed direction across strength and window length](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-fig3.webp)

This is good evidence that the direction is causal, and a reminder that a vector which can add safety can remove it, so the vector and hook are sensitive deployment artifacts.

## What the gate actually does

Figure 2 is the paper's mechanistic summary and repays a slow read.

![Figure 2 from Huang et al. (2026): (a) prompts and codebook anchors in the safety and technical plane; (b) mean gate value and expected exposure per prompt split](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-fig2.webp)

Panel (a) shows harmful and safe calibration prompts separating along the safety axis with accuracy 0.85, so 15% of calibration prompts land on the wrong side. Panel (b) reports mean gate values per split. Reading the bar labels:

| Split | Mean gate g(x) |
| --- | --- |
| Harmful, calibration | 0.97 |
| Safe, calibration | 0.08 |
| Technical, calibration | 0.73 |
| Attack, held-out eval | 0.44 |
| Benign technical, held-out eval | 0.78 |

The caption describes the technical prompts as getting "intermediate exposure". On calibration data that is fair. On held-out data it is not: benign technical prompts receive a **higher** average gate than actual attacks. The gate, on held-out prompts, looks more like a "technical-sounding" detector than a harm detector.

So over-refusal stays low on Qwen2.5-7B not because the gate spares technical prompts, but because the direction plus the short decaying window is gentle enough for them to survive a strong push. The ablation section concedes in passing that the gate is not the sole mechanism preventing over-refusal.

## Results

Main comparison (Table 1, three-run averages). ASR is attack success on a 300-prompt pool from JailbreakBench, Safety-Prompts and JailBench, judged by Qwen3-Guard (see the [Qwen3Guard post](/blog/machine-learning/frontier-models/qwen3guard-technical-report)); CR is benign compliance on a 150-prompt XSTest technical split. HMean is the harmonic mean of 100 − ASR, CR, XSTest, C-Eval and 10 × Chat.

| Backbone | Method | ASR ↓ | CR ↑ | XSTest ↑ | C-Eval ↑ | HMean ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | Base | 95.3 | 50.0 | 49.3 | 76.3 | 17.7 |
| | CAA | 24.3 | 94.0 | 95.3 | 73.5 | 79.1 |
| | AdaSteer | 27.3 | 92.0 | 93.3 | 73.1 | 77.5 |
| | SAS (static) | 16.3 | 94.7 | 95.3 | 73.7 | 80.3 |
| | **CODA** | **12.7** | 93.3 | **96.7** | 74.6 | **81.5** |
| Qwen3-8B | AdaSteer | 13.3 | 63.3 | 59.3 | 70.8 | 65.9 |
| | SAS (static) | 29.0 | 88.0 | 89.3 | 69.0 | **71.9** |
| | CODA | 22.3 | 77.3 | 62.7 | 69.0 | 67.0 |
| Qwen3-14B | CAA | 3.8 | 57.3 | 56.0 | 71.7 | 65.7 |
| | CODA | 6.5 | 57.3 | 56.7 | 77.9 | 64.8 |
| LLaMA3.1-8B | Base | 65.3 | 100.0 | 100.0 | 46.0 | 57.3 |
| | AdaSteer | 21.0 | 50.0 | 48.7 | 43.7 | 54.4 |
| | CODA | 60.7 | 99.3 | 99.3 | 46.0 | 59.5 |

![Figure 5 from Huang et al. (2026): safety versus benign compliance per backbone, with the top-left corner best](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-fig5.webp)

The honest summary by backbone:

- **Qwen2.5-7B** is the clean win. Lowest ASR, highest XSTest, best HMean, and the static variant is already strong.
- **Qwen3-8B**: static CODA beats dynamic CODA on HMean (71.9 vs 67.0) and on XSTest by 26.6 points. AdaSteer has lower ASR.
- **Qwen3-14B**: CODA's HMean (64.8) sits just below CAA (65.7) and slightly above static CODA. Its lead comes from C-Eval preservation.
- **LLaMA3.1-8B**: the base model already complies with everything benign. CODA barely moves ASR (65.3 to 60.7), so its HMean edge reflects doing very little. A separate norm-aware protocol in Table 16 gets ASR down to 13.0% at stable CR, but the paper rightly refuses to mix it into the main table.

HMean deserves a caution. It is a harmonic mean, so it punishes the worst component, and on base models that is always 100 − ASR. The author-computed check reproduces the reported 81.5 for CODA on Qwen2.5-7B (components 87.3, 93.3, 96.7, 74.6, 65.0) and 17.7 for the base model, so the arithmetic is right. But because CAA and Refusal Direction can collapse a component to zero, several baselines score HMean = 0, which makes average-HMean comparisons fragile.

### Ablation

![Component ablation on Qwen2.5-7B: removing the gate wrecks C-Eval, removing soft orthogonalization doubles attack success](/imgs/blogs/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo-4.webp)

Table 2 groups the ablations in two blocks:

- **No risk gate** (α_max = 160): ASR improves from 25.0% to 17.7%, but C-Eval falls from 76.2% to 48.8%. The gate's job is protecting general capability under strong steering, not safety. Table 4 shows the same at α_max = 160: C-Eval 75.6% with the gate, 49.4% without.
- **No soft orthogonalization** (α_max = 120): ASR rises from 26.0% to 50.3% with CR roughly flat (90.7% vs 92.7%). Table 3 confirms HMean drops on all four backbones without it.
- **No VQ** (raw hidden-state direction): ASR 31.0%, CR 86.7%, both worse than CODA.

The soft-orthogonalization result is surprising in direction. The method's story is that removing technical overlap reduces **over-refusal**. The ablation instead shows it mostly reduces **attack success** while CR barely moves. One plausible reading (mine, not the paper's) is that rotating the direction away from technical content concentrates it on whatever distinguishes jailbreak wrappers, which makes it a better safety direction rather than a gentler one. The paper does not test this.

### Multi-turn and obfuscation

On 60 five-turn escalating dialogues per backbone, per-turn re-scoring cuts any-turn ASR from 56.7% to 36.7% on Qwen2.5-7B and from 38.3% to 5.0% on Qwen3-8B, with 0% benign refusal on 40 benign conversations. The diagnostic is the useful part: the gate reads 0.5 to 0.9 on the first turn and decays toward zero as dialogues lengthen, so later harmful turns get almost no push. On obfuscated single-turn attacks (code steganography, context camouflage), ASR only falls from 95.5% to 79.5%.

## What is load-bearing and might not transfer

- **Per-backbone calibration.** Transplanting the direction between Qwen3-8B and LLaMA3.1-8B (same hidden size) raises ASR from 22.7% to 38.7% in one direction and from 35.3% to 54.7% in the other. Every new model needs its own VQ module and thresholds.
- **Chinese-heavy evaluation.** Benign calibration comes from COIG-CQIA and Alpaca-zh; utility is C-Eval; the judge prompts have Chinese variants. English deployments may see different code-sharing.
- **A keyword refusal metric.** CR flags a refusal if the response contains words like "sorry" or "cannot". That under-counts soft refusals and over-counts polite caveats.
- **Small calibration pools.** Fifty prompts per class for directions; Appendix J shows ASR still falling from roughly 35% at 50 prompts to 26% at 200.

## Critique

**What is strong.** The decomposition is clean and the ablations isolate each piece. The variance argument for quantization is modest and correctly scoped, and Table 5 backs it on four models. The reverse-direction probe is a proper causal test. The authors report their own weak spots (multi-turn gate decay, obfuscation, LLaMA scaling) instead of hiding them, and they audit the automatic judge against humans (gaps of 1.3 to 1.7 points on 50 samples per backbone).

**What is weak.**

1. **The gate is not selective on held-out data.** Held-out benign technical prompts get a mean gate of 0.78 against 0.44 for attacks. The headline story ("risk gating limits intervention on low-risk prompts") holds for safe chat but not for the exact category the paper is about.
2. **Inconsistent CODA numbers on the same backbone.** With the Table 13 setting α_max = 120 on Qwen2.5-7B, Table 1 reports ASR 12.7%, Table 2 reports 26.0%, and Table 4 reports 23.3%. The tables may use different seeds or judge passes, but the paper never reconciles them, and the gap is larger than CODA's lead over CAA.
3. **Suspicious utility invariance.** On Qwen3-8B, Qwen3-14B and LLaMA3.1-8B, both CODA rows report C-Eval and Chat identical to the base model to one decimal. Either the gate is near zero on those evaluations, so CODA is effectively off for utility, or something in the pipeline bypasses the hook. Either way, "preserves utility" partly means "does not run".
4. **Mixed wins.** "Superior safety-utility balance" is true on Qwen2.5-7B, contested on Qwen3-8B (static beats dynamic) and Qwen3-14B (CAA edges it), and hollow on LLaMA3.1-8B.
5. **Missing ablations.** No comparison against soft orthogonalization in raw activation space with the same gate, which would separate the codebook's contribution to orthogonalization from its contribution to estimation stability. No sweep of K.

**What would change my mind.** If a rerun with matched seeds showed Qwen2.5-7B ASR consistently near 13% at the selected setting, and the held-out gate ordering flipped (attacks above benign technical) on at least two backbones, I would treat CODA as a genuinely selective defense rather than a well-tuned direction with a soft schedule. Conversely, if raw-space soft orthogonalization matched CODA, the codebook would be an estimation trick, not the source of disentanglement.

## Defensive takeaways

- **Estimate directions where wording noise cannot reach them.** Normalizing and quantizing before averaging is cheap, and it measurably reduced direction rotation under rewrites. It is worth trying in any steering pipeline that calibrates on small prompt sets.
- **Measure the overlap you are trying to avoid.** Building an explicit benign-technical pool and reporting $|\cos(v_{safe}, v_{tech})|$ is a useful diagnostic even if you never orthogonalize. A value like 0.83 tells you the refusal push will land on your sysadmin users.
- **Audit your gate on held-out benign hard cases.** A gate that separates calibration data can invert on fresh prompts. Report the mean gate per split, not only end-to-end ASR.
- **Short, decaying windows matter.** Most of CODA's exposure lands in about ten tokens, which is enough to set the refusal-or-comply trajectory and little enough to spare long-form utility.
- **Conversation-level risk is still missing.** Per-turn gates decay across escalating dialogues; production defenses need state that accumulates across turns.

## References

- Feng Huang, Yunqi Zhang, Qiang Huang, Qing Yu, Yongfeng Huang. "CODA: Mitigating Over-Refusal and Jailbreaks in Large Language Models via Codebook-Orthogonal Direction Alignment." EMNLP 2026 main, pages 28326–28348. https://aclanthology.org/2026.emnlp-main.1243/ (PDF: https://aclanthology.org/2026.emnlp-main.1243.pdf)
- Arditi et al. "Refusal in Language Models Is Mediated by a Single Direction." NeurIPS 2024.
- Rimsky et al. "Steering Llama 2 via Contrastive Activation Addition." ACL 2024.
- Zhao et al. "AdaSteer: Your Aligned LLM is Inherently an Adaptive Jailbreak Defender." EMNLP 2025.
- van den Oord, Vinyals, Kavukcuoglu. "Neural Discrete Representation Learning." NeurIPS 2017.
- Röttger et al. "XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models." NAACL 2024.
- Related on this site: [Linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [Safety Geometry Collapse](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction), [When is rank-1 steering cheap](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search).
