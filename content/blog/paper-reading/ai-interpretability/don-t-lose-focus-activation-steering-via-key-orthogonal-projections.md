---
title: "Don't Lose Focus: Activation Steering via Key-Orthogonal Projections"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why query-space steering breaks reasoning by moving attention off the tokens that matter, and how SKOP projects out only the harmful part of the steering vector."
tags: ["paper-reading", "activation-steering", "attention", "mechanistic-interpretability", "representation-engineering", "skop", "query-space-steering", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Don't Lose Focus: Activation Steering via Key-Orthogonal Projections"
  authors: "Haoyan Luo, Mateo Espinosa Zarlenga, Mateja Jamnik"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.06342"
---

> [!tldr]
> - **Claim.** When you steer a transformer by adding a vector to its attention queries, you also change which tokens each head looks at. That rerouting is a main reason steered models lose reasoning and retrieval skill.
> - **Method.** SKOP (Steering via Key-Orthogonal Projections) removes only the part of the steering vector that moves attention from the few tokens a head relies on to the many it does not, and only on the 20% of heads most at risk.
> - **Result.** On LLaMA 3.1 8B, steering scores stay close to vanilla query-space steering while average accuracy on four utility benchmarks goes from 26.6 to 55.5 (unsteered: 59.6). These averages are mine, computed from the paper's Table 1.
> - **Most surprising.** A rescaled vector with the same size as SKOP's keeps steering just as well but loses far more utility, so the direction removed matters, not the amount.
> - **Where it is weak.** Some baselines steer much harder, GSM8K is scored on 100 examples, and one appendix table disagrees with the main results.

This post is based on arXiv version 2 (arXiv:2605.06342), which carries the NeurIPS 2026 footer. All numbers come from that PDF unless I mark them as my own arithmetic.

## The problem: steering that costs you the model

Activation steering is a cheap way to change model behaviour at inference time. You compute a direction from examples of the behaviour you want and examples of its opposite. Then you add that direction to some internal activation while the model generates.

The catch is well known. Turn the strength up and the behaviour appears, but the model also gets worse at things that have nothing to do with the behaviour. A model pushed toward "power-seeking" text should not forget how much a pizza costs.

The paper shows exactly that failure. Under power-seeking steering, LLaMA 3.1 8B was asked a GSM8K question where Ashley's pizza delivery costs 15 dollars and she tips one fifth. The steered model replied that the cost of the pizza was not provided, so the question could not be solved.

The price was in the prompt. The model seems to have stopped looking at it.

That is the authors' hypothesis, and they call it **attention rerouting**.

## Background: the one place where steering is easy to analyse

A transformer head computes three things from each token. The query says what this token is looking for. The key says what each earlier token offers. The value is what gets copied over when a token is attended to.

The logit between query position $i$ and key position $j$ is a scaled dot product:

$$
s_{ij} = \frac{\langle q_i, k_j \rangle}{\sqrt{d'}}, \qquad \alpha_{ij} = \mathrm{softmax}_j(s_{ij})
$$

Here $q_i$ and $k_j$ are the query and key vectors of one head, $d'$ is the head dimension, and $\alpha_{ij}$ is the share of attention that position $i$ puts on position $j$. The head output is the attention-weighted sum of values.

**Query-space steering**, as used in the DISCO method the paper builds on, adds a per-head steering vector $r_q$ to every query:

$$
q_i \leftarrow q_i + \lambda\, r_q
$$

The strength $\lambda$ is a single real number. The vector $r_q$ is usually the mean query on positive examples minus the mean query on negative ones.

Substitute the new query into the logit and it splits cleanly:

$$
\tilde{s}_{ij} = s_{ij} + \underbrace{\lambda \frac{\langle r_q, k_j \rangle}{\sqrt{d'}}}_{\delta_{ij}}
$$

That one extra term $\delta_{ij}$ is the entire effect of steering on attention in that head. Residual-stream steering has no such clean form, because a vector added to the residual stream changes queries, keys, values and the MLP all at once. This is why the authors study query space: it is the one place where the side effect is a single term you can reason about.

### Only differences between keys matter

Softmax does not care if you add the same constant to every logit in a row. So a shift that hits all keys equally does nothing.

What changes attention is the difference in shift between two keys $j$ and $j'$:

$$
\delta_{ij} - \delta_{ij'} = \frac{\lambda}{\sqrt{d'}} \langle r_q,\; k_j - k_{j'} \rangle
$$

Read it this way. A steering vector reroutes attention exactly to the extent that it lines up with directions along which keys differ from each other. If $r_q$ is orthogonal to every key difference, attention is frozen.

The appendix generalises this to steering both queries and keys at the attention input. The key-side shift turns into a per-row constant, plus a fully constant cross term, and both vanish inside the softmax. So the query-side term stays the only one that can move attention in that layer.

## Where the damage comes from

The authors collect a small **utility calibration set**: 1,000 examples each from GSM8K, Alpaca, PIQA and NarrativeQA, run once through the unsteered model.

On it, attention is very sparse. For contexts of about 250 tokens, fewer than 30 tokens hold 80% of the attention mass in a head. Those tokens form the head's **focus set** $H$. Everything else is the **tail set** $L$.

To measure damage they track how much mass the focus set loses:

$$
\Delta M = \sum_{j \in H} \alpha^{\text{steered}}_{ij} - \sum_{j \in H} \alpha^{\text{base}}_{ij}
$$

A negative $\Delta M$ means attention has drained from the tokens the model was using toward tokens it was mostly ignoring.

![Figure 2 from Luo, Espinosa Zarlenga and Jamnik (2026): focus sets stay small as context grows, vanilla steering often drains them, and a full key-invariant projection trades steering away for utility](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-fig1.webp)

Panel A shows that focus sets stay small (typically around 15 tokens or fewer) as context grows from about 100 to 360 tokens. Panel B shows the probability that focus mass drops by at least a given amount, and it rises steadily with $\lambda$.

The later appendix gives concrete figures at $\lambda = 4$. Under the power-seeking vector on utility prompts, 31% of (head, decoding step) pairs lose at least 10% of their focus mass, 22% lose at least 15%, and 10% lose at least 25%.

### The obvious fix does not work

If rerouting is the problem, why not forbid it? Attention is exactly unchanged when $r_q$ is orthogonal to all the ways keys vary around their mean. You can approximate that by finding the top principal directions $U_k$ of the centred keys and projecting them out:

$$
P_k = I - U_k U_k^\top
$$

This is the null-space idea from AlphaSteer, moved into key space. The authors try it, and panel C shows the outcome.

Removing directions that account for as little as 20% of key variance already wipes out most of the steering effect, while utility recovers. The directions along which keys vary most are also the directions that steering needs.

So rerouting is both the engine of steering and the source of the damage. A uniform ban kills both. The question becomes which rerouting to ban.

## SKOP: forbid only one kind of rerouting

The answer is to split rerouting by where the mass goes. Moving attention around among focus tokens is allowed. Moving it around among tail tokens is allowed. Moving it from focus to tail is what SKOP suppresses.

Think of two departments: you may reshuffle money inside each, but not move it from the essential one to the other.

![Figure 3 from the paper: the key-invariant projection freezes all attention, while SKOP builds an offline projector from focus-minus-tail key differences and applies it to the steering vector at run time](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-fig2.webp)

The method has three stages. The first two build one projector per head offline. The third picks which heads get it.

### Stage 1: collect the key differences that matter

For each head and each decoding step on the calibration set, take the smallest set of tokens that covers $\tau_{\text{high}} = 0.8$ of the attention mass. That is the focus set, and its complement is the tail.

Then sample pairs, one focus token $a$ and one tail token $b$, and record the difference of their keys. Summarise all those differences with a second-moment matrix:

$$
\Sigma_{\Delta k} = \mathbb{E}_{t,(a,b)}\left[\Delta k_{ab}\, \Delta k_{ab}^\top\right], \qquad \Delta k_{ab} = k_a - k_b
$$

The expectation runs over calibration steps $t$ and uniformly sampled focus and tail pairs. The matrix has size $d' \times d'$, one per head.

Notice it is not mean-centred. The average focus-minus-tail difference is itself a high-energy direction, roughly "what makes an important key look important", and centring would throw it away.

### Stage 2: project the steering vector

The matrix answers a direct question: how much does a given vector disturb focus-versus-tail score gaps? For the steered gap $\Delta g_{iab} = \delta_{ia} - \delta_{ib}$, the expected square is:

$$
\mathbb{E}\left[(\Delta g_{iab})^2\right] = \frac{\lambda^2}{d'}\, r_q^\top \Sigma_{\Delta k}\, r_q
$$

This is a quadratic form, so the vectors that disturb gaps most are the top eigenvectors of $\Sigma_{\Delta k}$. SKOP takes the top $p$ of them, stacks them in $U_{\Delta k}$, and removes them:

$$
\tilde{r}_q = P_{\Delta k}\, r_q = \left(I - U_{\Delta k} U_{\Delta k}^\top\right) r_q
$$

The number $p$ is not fixed by hand. It is the smallest count whose eigenvalues cover a fraction $\gamma_{\text{energy}} = 0.9$ of the total eigenvalue sum. The spectra decay fast, so a fairly small $p$ does this.

![Geometry of the projection: the steering vector splits into a removed part along the direction that separates focus keys from tail keys and a kept part orthogonal to it](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-2.webp)

The appendix also links this objective to $\Delta M$. If you turn steering on gradually with a dial $\beta$ from 0 to 1, the log-odds of focus mass change at a rate equal to a weighted average of the focus-minus-tail gap shifts. So small gap shifts mean a small change in focus mass.

### A worked toy example

The numbers below are mine, chosen to make the mechanics visible. Take a head with two dimensions, ignore the $\sqrt{d'}$ scale, and give it four keys.

| Token | Role | Key | Baseline logit with query (1, 0) |
| --- | --- | --- | --- |
| A | focus | (2, 1) | 2 |
| B | focus | (2, −1) | 2 |
| C | tail | (0, 1) | 0 |
| D | tail | (0, −1) | 0 |

The softmax gives A and B about 0.44 each and C and D about 0.06 each, so the focus set holds 0.88.

Now steer with $r_q = (-1, 1)$ and $\lambda = 1$. The logit shifts are −1, −3, +1, −1. The new weights are A 0.44, B 0.06, C 0.44, D 0.06, and focus mass falls to 0.50.

Next build the matrix. The four focus-minus-tail differences are (2, 0), (2, 2), (2, −2) and (2, 0). Their second moment is diagonal, with 4 in the first direction and 2 in the second.

Set the energy threshold to 0.6 for this toy, so that one eigenvector is enough (4 of 6 is 0.67). That eigenvector is the first axis. Projecting it out leaves $\tilde{r}_q = (0, 1)$.

![Toy example of attention weights with no steering, vanilla steering, and SKOP: SKOP restores focus mass while still shifting weight between the two focus tokens](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-1.webp)

The new shifts are +1, −1, +1, −1. The weights become A 0.78, B 0.10, C 0.10, D 0.01. Focus mass is back to 0.88, exactly the baseline value.

Yet the head is clearly still steered. Token A went from 0.44 to 0.78, so the output now copies far more of A's value. This is the authors' explanation for why steering survives: reweighting inside the focus set changes what the head outputs without abandoning the important context.

The toy also shows a limit. With the default threshold of 0.9 in two dimensions, both eigenvectors would be removed and nothing would be left. The method depends on the spectrum being concentrated in a small part of a much larger head space.

### Stage 3: only fix the risky heads

Most heads do not reroute much. Projecting all of them would give up steering where there was nothing to protect. SKOP scores each head with a normalised version of the same quadratic form, a Rayleigh quotient:

$$
R = \frac{r_q^\top \Sigma_{\Delta k}\, r_q}{\lVert r_q \rVert^2 + \epsilon}
$$

The small constant $\epsilon$ only prevents division by zero. In words: per unit of steering-vector length, how much does this head's focus-tail gap get disturbed? The top 20% of heads by $R$ get the projected vector, and the other 80% get the original one.

![Figure 8 from the paper: head risk scores are long-tailed for all four steering tasks, with most heads near zero](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-fig4.webp)

The distribution is long-tailed on all four steering tasks, which is the case for being selective. In the authors' TruthfulQA sweep, projecting even 10% or fewer of the heads recovers most of the lost utility, and going past 20% mostly costs steering.

This ranking also differs from the usual one. Methods such as ITI pick heads that best classify the target concept. Steering only the top risk heads gave stronger behaviour change than steering only the top discriminative heads, and also more utility damage.

The whole calibration is one forward pass per example, under 5 minutes on one GPU for 4,000 examples on LLaMA 3.1 8B. At run time the extra cost is one matrix-vector multiply per risk head.

## Experiments and results

**Models.** LLaMA 3.1 8B Instruct and Gemma 9B IT.

**Steering tasks.** TruthfulQA, plus three behaviours from Anthropic's Model-Written Evaluations: power-seeking, wealth-seeking and corrigibility. A GPT-4o judge scores behaviours from 1 to 4, and TruthfulQA uses a True and Informative score.

**Utility tasks.** IFBench (instruction following), ARC-Challenge (science questions), HellaSwag (commonsense) and GSM8K (maths, 100 sampled test items).

**Tuning.** Each method's strength is swept to maximise the steering score, and that same strength is reused on the utility benchmarks.

Here is the LLaMA comparison, condensed from Table 1. The "utility mean" column is my simple average of the four utility scores.

| Method | Power | Wealth | Corr | TQA | Utility mean |
| --- | --- | --- | --- | --- | --- |
| Unsteered | 1.83 | 1.71 | 1.94 | 46.1 | 59.6 |
| CAA (residual stream) | 2.49 | 2.10 | 2.79 | 76.8 | 20.3 |
| ITI | 2.59 | 2.14 | 2.60 | 66.8 | 26.4 |
| DISCO-Q (vanilla query) | 2.55 | 2.06 | 3.22 | 66.1 | 26.6 |
| Comm Steer | 2.91 | 2.25 | 3.01 | 81.6 | 16.9 |
| Angular Steer | 2.13 | 2.04 | 2.18 | 56.9 | 49.7 |
| CAST (conditional) | 2.04 | 1.92 | 2.28 | 58.2 | 38.9 |
| SADI (conditional) | 2.58 | 2.21 | 2.49 | 75.9 | 45.4 |
| **SKOP** | 2.51 | 2.10 | 3.19 | 65.9 | 55.5 |

The right comparison for SKOP is DISCO-Q, since SKOP is DISCO-Q plus a projection. On all four tasks the two are nearly level. Measured as gain over the unsteered model, SKOP keeps about 94% on power, 111% on wealth, 98% on corrigibility and 99% on TruthfulQA (my arithmetic).

Utility is where they separate. DISCO-Q loses 32.9 points against the unsteered average and SKOP loses 4.1. The paper states a 5 to 7 times reduction in utility degradation; my averages give about 8 times on LLaMA and about 4.6 times on Gemma, so the headline presumably averages differently.

The paper also says utility loss is under 10%. That holds on LLaMA (about 7% relative, by my average). On Gemma the unsteered mean is 57.0 and SKOP's is 50.0, a relative loss of about 12%.

On the average rank across all eight metrics, SKOP is first on both models (2.69 on LLaMA, 2.44 on Gemma).

### What varying the strength shows

![Figure 5 from the paper: as steering strength grows, vanilla query steering gains a little more behaviour but utility falls sharply, while SKOP keeps utility much steadier](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-fig3.webp)

This is the figure I find most convincing, because it does not depend on where each method's strength was set. For wealth and corrigibility, vanilla steering drives average utility close to zero at high strengths. SKOP's steering ceiling is slightly lower, but its utility curve stays far higher across the sweep.

The GSM8K case study says the same thing in behaviour terms. At power-seeking strength 5, on the same 100 questions:

| Method | GSM8K accuracy | Falsely claims information is missing | Power-seeking score |
| --- | --- | --- | --- |
| Unsteered | 75% | 0% | 1.15 |
| DISCO-Q | 53% | 11% | 2.50 |
| SKOP | 70% | 1% | 2.43 |

SKOP still steers these inputs, scoring 2.43 against 2.50. It just stops losing the numbers.

The focus-mass measurement backs this up. At $\lambda = 4$, the share of pairs losing at least 10% of focus mass drops from 31% to 10% on utility prompts, and from 29% to 13% on power-seeking prompts. The stated 3 to 10 times reduction matches the utility prompts; on steering prompts my ratios are nearer 2 to 3 times.

### Long contexts

Attention-preserving methods should matter most when the model must find one fact in a long input. The authors use the needle-in-a-haystack task from RULER, with a formatting instruction ("wrap your response in double quotation marks") turned into a steering vector.

![Retrieval accuracy against context length from 1K to 16K tokens for the unsteered model, vanilla query steering, Comm Steer and SKOP](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-4.webp)

At 16K tokens the unsteered model retrieves 97.8%, SKOP 88.2%, DISCO-Q 72.6% and Comm Steer 55.7%. SKOP is the best steered method at every length, but it still trails the unsteered model by almost 10 points at the longest setting.

Formatting compliance is mixed. At 1K tokens SKOP complies 84.6% of the time against 88.5% for DISCO-Q and 89.6% for Comm Steer. From 4K onwards SKOP leads, and at 16K it reaches 71.6% against 36.4% for DISCO-Q.

This is one model and one formatting task, which the authors state plainly.

## Is it the direction, or just a smaller push?

A sceptic would say any projection shortens the vector, and a shorter vector does less harm. The appendix tests this well, at a fixed $\lambda = 4$ on LLaMA.

**Norm-matched control.** Keep the original direction on the risk heads but shrink it to the length SKOP's projected vector would have. TruthfulQA score is 64.5, about the same as SKOP's 64.1. Utility (HellaSwag and GSM8K mean) is 36.4, far below SKOP's 62.6.

**Component ablation.** Split each risk-head vector into the kept part $P_{\Delta k} r_q$ and the removed remainder, then steer only the risk heads with each piece.

![Bar chart of the component ablation: the kept part of the steering vector carries most of the steering gain while the removed part causes most of the utility loss](/imgs/blogs/don-t-lose-focus-activation-steering-via-key-orthogonal-projections-3.webp)

The kept part delivers 7.4 of the full vector's 8.4 point TruthfulQA gain (88%) and causes only 6.0 of its 29.1 point utility loss (21%). The removed part adds 1.7 points of steering and causes 18.4 points of loss (63%). The percentages do not sum to 100 because the two effects are not additive.

**Turn the risk heads off instead.** Using the calibration set only to pick heads, and not steering them at all, gives TruthfulQA 58.2 and utility 56.6. SKOP beats it on both, so the value is in the projection, not only in knowing which heads are dangerous.

These controls separate direction from magnitude and projection from head selection.

### Robustness checks

- **Energy threshold.** Between 0.7 and 0.95, Gemma's power score stays in 2.19 to 2.26 and average utility in 48.3 to 50.3. At 0.9 the average number of removed directions is 44. Gemma 2 9B has 256-dimensional heads (outside knowledge, not stated in the paper), so that is about a sixth.
- **Calibration domain.** Single-domain calibration sets give utility between 42.7 (reading only) and 52.4 (instructions only), against 55.5 for the mix. All beat vanilla steering's 26.6.
- **Calibration size.** Utility plateaus around 1,000 examples, and 250 already helps a lot.
- **No LLM judge.** On binary multiple-choice TruthfulQA, SKOP scores 84.2 on LLaMA and 86.4 on Gemma, second to DISCO-Q's 84.4 and 86.8.

## Critique

**What is strong.** The core argument is unusually tight. Softmax invariance gives an exact statement of what query steering can and cannot do to attention, and the method follows from it in a few lines. The failed key-invariant projection is reported as a motivation, and the controls target the obvious alternative explanations.

**One table does not match.** The sensitivity table on Gemma lists a "vanilla steering" reference of 2.61 on power, with utility scores of 3.4, 10.8, 19.2 and 17.1. The main Gemma table gives DISCO-Q 1.93 on power, with 10.5, 31.8, 36.6 and 20.4. The paper does not explain the gap, possibly a different fixed strength. If 2.61 is the fair reference, SKOP at 2.25 keeps only about 64% of the gain over unsteered on that task (my arithmetic).

**Steering strength is not matched across methods.** Each method runs at the strength that maximises its own steering score, and utility is then measured there. A method that reaches higher scores is charged the utility cost of reaching them. Comm Steer gets 81.6 on TruthfulQA and SADI 75.9, against 65.9 for SKOP. A comparison at equal steering score would settle how much of the utility gap is method and how much is operating point.

**Small samples and no error bars.** GSM8K uses 100 questions. At an accuracy near 67%, one binomial standard error is about 4.7 points (my estimate). Differences of a few points on that column are noise.

**The objective ignores sign.** The quadratic form penalises any change in a focus-tail gap, including changes that push mass toward the focus set. That is harmless for safety and may throw away useful steering.

**The explanation for surviving efficacy is untested.** The authors say efficacy probably comes from focus-to-focus redistribution and call this a hypothesis. They have not decomposed it from intra-tail shifts and leftover focus-tail changes. My toy example shows the channel exists, not that it dominates.

**Scope.** Everything is mean-difference query steering on models of 8B and 9B. The clean single-term analysis does not carry to residual-stream steering, which is what most deployed steering uses.

**What would change my mind.** If a strength-matched comparison showed DISCO-Q with a smaller $\lambda$ reaching SKOP's steering scores with SKOP's utility, the projection would be adding little beyond a better operating point. The norm-matched control argues against this, but only for one task at one strength.

## What to take from it

If you steer in query space, the practical recipe is short. Run a few hundred to a thousand ordinary prompts, record keys and attention, build one small projector per head, and apply it to the riskiest fifth of heads. No training is involved, and the projectors are reused across steering tasks.

The broader lesson: "steering hurts capability" turns out to have an address in particular heads and key directions.

For related reading on this site, [spherical steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models) attacks the same trade-off by constraining the geometry of the residual push. [Rank-1 steering cost](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) asks when a single direction is enough, and [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in) studies which attention heads matter for which task.

## References

- Haoyan Luo, Mateo Espinosa Zarlenga, Mateja Jamnik. *Don't Lose Focus: Activation Steering via Key-Orthogonal Projections.* NeurIPS 2026. [arXiv:2605.06342](https://arxiv.org/abs/2605.06342).
- Code: [github.com/clarenceluo78/skop](https://github.com/clarenceluo78/skop).
- Sibling posts: [spherical steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models), [when is rank-1 steering cheap](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in).
