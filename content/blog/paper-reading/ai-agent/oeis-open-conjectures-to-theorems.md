---
title: "OEIS Open: counting the conjectures a plain agent loop turns into theorems"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "An Epoch AI benchmark of 492 open OEIS conjectures, graded by the Lean kernel under a fixed dollar budget, and what its per-run data says about agent scaffolds and real cost."
tags:
  [
    "paper-reading",
    "agent",
    "ai-agent",
    "theorem-proving",
    "lean",
    "formal-verification",
    "benchmark",
    "llm-for-math",
    "oeis",
    "agent-evaluation",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "OEIS Open: How many conjectures can language models turn into theorems?"
  authors: "Tom Adamczewski (Epoch AI)"
  venue: "arXiv 2608.11941v2 (13 August 2026), preprint, not peer reviewed"
  url: "https://arxiv.org/abs/2608.11941"
---

> [!tldr]
> - **Benchmark.** 492 open conjectures from the OEIS (Online Encyclopedia of Integer Sequences), stated in the Lean proof assistant. A model must prove the statement or its negation, and a checker replays the proof through the Lean kernel.
> - **Headline.** With a plain tool loop and a cap of \$50 per conjecture, Claude Opus 4.8 resolved 147 (30%). On a random 100 of them with a \$200 cap, the best model, Claude Fable 5, resolved 44.
> - **Scaffolds.** A fancier agent loop and a 476,000-paper library did not move the scores much. My paired recount of the released results agrees, with one borderline cell.
> - **The catch.** The per-solve costs the paper quotes leave out failed attempts. Including them, a resolved conjecture cost \$128 to \$185, not \$6 to \$10.
> - **Status.** An arXiv preprint (v2), not peer reviewed. Code and per-sample results are public.

## Why this benchmark exists

Claims that an AI "solved an open problem" usually arrive without a denominator. We are not told how many problems were tried, what each attempt cost, or how much a human steered.

OEIS Open is an attempt to supply the denominator. The conjectures come from Tsoukalas and co-authors, who collected 2,649 open conjectures from the OEIS, had Gemini pick 500 that looked non-trivial and suited to automated proving, and had a Gemini-based agent write them in Lean. Eight were dropped for technical reasons. Those same statements had previously been attacked only by the authors' own system, AlphaProof Nexus, which I covered in [a separate post](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search). Adamczewski's contribution is an open harness that lets any ordinary language model try them, under the same rules.

Why insist on formal proofs? Other open-problem benchmarks ask for an object that is hard to find and cheap to check, such as a graph or a polynomial. That excludes most mathematics, which asks for a proof of a general statement. With a Lean statement the kernel is the verifier, and a false conjecture is still solvable, because proving the negation counts.

**OEIS Open** is all 492, run once per model at \$50 per conjecture. **OEIS Open Lite** is a random 100 at \$200, so comparisons stay affordable.

## The grader: what a model cannot fake

An agent with a shell can try to win by breaking the judge. It could patch Mathlib (the Lean math library), rewrite the statement file, or smuggle in an axiom. The design splits every attempt across three Docker containers with no network access.

![Three containers between the model and the verdict](/imgs/blogs/oeis-open-conjectures-to-theorems-1.webp)

The agent container is where the model works. Only the proof's *source text* leaves it. A second, clean container compiles that text into a binary artifact (an `.olean` file), which matters because Lean can run arbitrary code while compiling. A third container runs SafeVerify, an open-source checker, against its own trusted copy of the statement.

The acceptance rule fits in one line. For a submission $s$ and target theorem $T$:

$$
\text{accept}(s) \iff \text{kernel}(s)=\text{ok} \;\wedge\; \text{type}(s)=\text{type}(T) \;\wedge\; \text{axioms}(s)\subseteq \mathcal{A}
$$

Here $\text{kernel}(s)$ means every declaration replays through a fresh Lean kernel, $\text{type}(\cdot)$ is the exact kernel-level statement, and $\mathcal{A}$ is the set of three standard axioms: `propext`, `Quot.sound` and `Classical.choice`. A `sorry` (Lean's "proof omitted" placeholder) introduces `sorryAx`, which is not in $\mathcal{A}$. So does `native_decide`, a shortcut that trusts the compiler instead of the kernel and is known to be subvertible.

A tiny example of what this blocks. Suppose the target says `theorem t : ∀ n, a n > 0`. An agent that redefines `a` as the constant function 1 can prove `t` in one line, and ordinary type-checking is happy. SafeVerify rejects it because definition bodies must be identical to the target's.

What stays trusted is the kernel, SafeVerify itself and the container isolation. That base is not empty. The author re-checked all Claude Opus 4.8 submissions with a second tool, Comparator. It rejected solves on five conjectures whose Lean formalizations had an unusual defect, and accepted two proofs that SafeVerify had rejected only because it ran out of resources. Under Comparator, Opus scores 144/492 (29%) instead of 147/492 (30%). The headline stays at 147, and future versions will switch checkers.

## The agent: a loop with three tools

The base agent is deliberately plain. It is a ReAct loop (the model alternates between reasoning and calling a tool) built on the Inspect evaluation library. The tools are a shell, a text editor, and a call that reports remaining time and budget. The container has Lean 4 with Mathlib, the SageMath algebra system, and Python with sympy, mpmath and numpy. It stops when the conjecture is resolved, the dollar cap is hit, or 72 hours pass. In pseudocode:

```
while spend < budget and hours < 72:
    action = model(history)          # reason, then pick a tool
    history += run_in_sandbox(action)
    if submission_accepted():
        break                        # proof or disproof, either counts
```

Two variants change one thing each:

| Variant | What it adds | What stays the same |
| --- | --- | --- |
| Base | nothing | three tools |
| Literature | an offline snapshot of LaTeX sources for 476,000 pure-mathematics arXiv papers, dated up to 2022 | same loop |
| DeepAgent | Inspect's `deepagent`: subagents, persistent memory, a to-do tool, a longer and more opinionated system prompt | same budget and checker |

## Headline results

![Figure 1 from Adamczewski (2026): solve rates on Lite at 200 dollars and on the full set at 50 dollars](/imgs/blogs/oeis-open-conjectures-to-theorems-fig1.webp)

| Model | Full set, \$50 cap (of 492) | Lite, \$200 cap (of 100) |
| --- | --- | --- |
| Claude Fable 5 | not run | 44 |
| GPT-5.6 Sol | not run | 43 |
| Claude Opus 4.8 | 147 (30%) | 39 |
| GPT-5.5 | 129 (26%) | 36 |
| Gemini 3.5 Flash | 109 (22%) | 29 |
| AlphaProof Nexus (reported) | 44 (9%) | not run |

Bars in the figure split into proofs and disproofs. For Opus on the full set, about 19 points are proofs and 11 are disproofs. A large share of "resolving a conjecture" here is finding that it is false.

The error bars are one standard error of a proportion:

$$
\text{SE} = \sqrt{\frac{\hat p\,(1-\hat p)}{n}}
$$

where $\hat p$ is the observed solve rate and $n$ the number of conjectures. For Opus on Lite, $\hat p = 0.39$ and $n=100$ give about 4.9 points. So the newest two models (43 to 44) sit about one standard error above Opus (39). The paper says as much: no qualitative jump, only a few points. On the full set, $n=492$ shrinks the error to about 2 points.

Against AlphaProof Nexus, the paper says the plain agent resolved more than three times as many conjectures (147 against 44). Read that with two caveats that the paper itself prints. Nexus used Gemini 3.1 Pro, released two to three months before GPT-5.5 and Opus 4.8, so model generation and scaffold are mixed together. And Nexus's paper reports 44 solves while its repository releases 38 OEIS proofs.

The three models also overlap far more than their scores suggest. From the released results, the union of all three full-set runs is 150 conjectures. Opus alone has 147, so the other two models add only three.

## Did complex scaffolds help?

This is the claim worth checking closely. The paper's wording is strong: "Agent variants had no effect." It offers a bar chart and no significance test.

![Figure 3 from Adamczewski (2026): solve rates on Lite by model and agent variant](/imgs/blogs/oeis-open-conjectures-to-theorems-fig3.webp)

| Model | Base | DeepAgent | Literature |
| --- | --- | --- | --- |
| Claude Opus 4.8 | 39 | 39 | 39 |
| GPT-5.5 | 36 | 41 | 37 |
| Gemini 3.5 Flash | 29 | 29 | 28 |

Most cells tell a flat story. GPT-5.5 with DeepAgent is 5 points up, inside two overlapping error bars. But overlapping error bars are the wrong test here, because all variants attempt the *same* 100 conjectures. The right comparison is paired: look only at the conjectures where the two agents disagree. McNemar's exact test asks how surprising that split is if each disagreement were a fair coin:

$$
p = \min\!\left(1,\; 2\sum_{k=0}^{\min(b,c)} \binom{b+c}{k} \left(\tfrac12\right)^{b+c}\right)
$$

where $b$ counts conjectures only the base agent solved and $c$ counts those only the variant solved. The paper does not report these counts, so I computed them from the released per-sample `scores.json` files. This is my analysis, not the author's.

| Comparison | Only base ($b$) | Only variant ($c$) | Exact $p$ |
| --- | --- | --- | --- |
| Opus, DeepAgent | 2 | 2 | 1.00 |
| Opus, literature | 1 | 1 | 1.00 |
| GPT-5.5, DeepAgent | 0 | 5 | 0.0625 |
| GPT-5.5, literature | 0 | 1 | 1.00 |
| Gemini, DeepAgent | 1 | 1 | 1.00 |
| Gemini, literature | 2 | 1 | 1.00 |

![GPT-5.5 base against DeepAgent, one square per conjecture](/imgs/blogs/oeis-open-conjectures-to-theorems-2.webp)

The interesting row is GPT-5.5 with DeepAgent: five conjectures gained, none lost. With five disagreements all one way, $p = 2 \times (1/2)^5 = 0.0625$. That misses the usual 0.05 line by a hair, and I ran six comparisons, so one near miss is unremarkable. The claim "not significantly better" survives.

"No effect" is a stronger statement than the data can carry. Averaged over the three models, DeepAgent is +1.7 points with an approximate 95% interval of −0.7 to +4.0, and literature is 0.0 with an interval of −1.6 to +1.6 (normal approximation over conjectures). So a large average gain from either scaffold is ruled out on this set, while a few points from delegation on one model is still possible.

The disagreement counts carry a second lesson: they are small. Swapping the agent loop or adding the library changes the outcome on 1 to 5 conjectures out of 100. Which problems fall seems to be set mostly by the model and the budget.

There is one thing the paper does not report: whether the literature agents actually read the library. A null result from an unused tool and one from a used but unhelpful tool mean different things. The snapshot also stops at 2022, while some of these conjectures were posed in 2025.

Compare [MAKER](/blog/paper-reading/ai-agent/maker-million-step-zero-errors), where structure did the heavy lifting on a task with a known decomposition, and [the matched-budget re-tests of self-improvement](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget), where simple baselines catch up.

## Spend: the variable that does move the score

![Figure 2 from Adamczewski (2026): solve rate as a function of dollars spent at the moment of solving, log scale](/imgs/blogs/oeis-open-conjectures-to-theorems-fig2.webp)

Figure 2 plots the fraction of conjectures resolved with spend at most $x$. Reading a curve at $x$ estimates what a run capped at $x$ would score (imperfectly, since agents are told their budget). The paper summarises it as roughly ten points per tenfold increase in spend:

$$
S(x) \approx S(x_0) + \beta \log_{10}\frac{x}{x_0}, \qquad \beta \approx 10 \text{ points}
$$

where $S(x)$ is the solve rate at cap $x$. It concludes there is no clear plateau at \$200, and estimates that the best models would resolve about 216 of 492 at that cap. That is $0.44 \times 492$, and with a standard error of 5 points on the 100-problem sample it means roughly 216 plus or minus 25.

The base-agent runs on Lite, recomputed from the released costs, show the trend is not universal:

| Base agent on Lite, solves within | \$10 | \$50 | \$100 | \$200 |
| --- | --- | --- | --- | --- |
| Claude Fable 5 | 27 | 37 | 40 | 44 |
| GPT-5.6 Sol | 31 | 38 | 41 | 43 |
| Claude Opus 4.8 | 24 | 32 | 37 | 39 |
| GPT-5.5 | 27 | 34 | 35 | 36 |
| Gemini 3.5 Flash | 22 | 29 | 29 | 29 |

Gemini 3.5 Flash solved nothing at all between \$50 and \$200, although its failed attempts kept spending to the cap. That is a plateau, visible as the flat pink dashed line in Figure 2. Extrapolating the log-linear fit past \$200 is plausible for the Claude models and doubtful for Gemini.

## What a solve really costs

A footnote in the paper says the average cost per resolved conjecture was \$6 for GPT-5.5, \$9 for Gemini 3.5 Flash and \$10 for Opus, with a maximum of \$47. I reproduced those averages from the released data, and they are the mean cost *of the successful attempts*. Failed attempts are not in them.

The number a lab would pay is total spend divided by solves:

$$
C_{\text{solve}} = \frac{\sum_{i=1}^{n} c_i}{\sum_{i=1}^{n} y_i}
$$

where $c_i$ is the spend on conjecture $i$ and $y_i$ is 1 if it was resolved, else 0.

| Full set, \$50 cap | Total spend | Solves | Mean cost of a success | Spend per solve |
| --- | --- | --- | --- | --- |
| Claude Opus 4.8 | \$18,795 | 147 | \$10.3 | \$128 |
| GPT-5.5 | \$18,925 | 129 | \$5.9 | \$147 |
| Gemini 3.5 Flash | \$20,130 | 109 | \$9.1 | \$185 |

![Where the budget went on the full set](/imgs/blogs/oeis-open-conjectures-to-theorems-3.webp)

For every model, more than 90% of the money went to conjectures that stayed open. You cannot know in advance which ones will fall, so you pay for the rest as well. The paper compares its cost to AlphaProof Nexus's "roughly \$10 on average", a figure from private correspondence, so the two can only be compared success to success.

A higher cap makes this worse. It buys some harder solves, but each failure costs four times more: on Lite at \$200, Opus's total spend per solve rises to \$332.

## What the solves look like

The appendix lists the 100 costliest resolved conjectures, with summaries written by another model. Two kinds of result sit side by side.

Some are solid-looking number theory. A large family are Peter Bala's supercongruences, statements of the form $a(np^r) \equiv a(np^{r-1}) \pmod{p^{3r}}$ for primes $p \ge 5$. Others are disproofs by a single large counterexample: a conjecture that $a(n) = 1$ only for $n = 1$ or prime falls to the composite number 23,492,890,653,051, and one of Zhi-Wei Sun's representation conjectures fails at $n$ = 800,322,180.

Some are hollow. For a conjecture about the maximum number of regions formed by pentagrams (A383466), the formalization replaced geometric configurations with natural numbers, so the accepted proof is, in the table's own words, "definitional rather than a geometric upper-bound argument". For A145062, the claim "follows immediately" by simplifying the formal statement. The kernel was right both times. The Lean statement was not a faithful version of an interesting question.

The paper is plain about this: the formalizations were taken as-is, and it "seems likely that at least some conjectures are misformalized". Such statements are probably easier, so they inflate solve counts, though probably not the ranking between models.

One bookkeeping wrinkle: the table is described as drawn from 153 conjectures resolved by Fable on Lite or Opus on the full set, with 35 solved by both. But 147 + 44 − 35 is 156. The figure 153 matches the Comparator count of 144 (144 + 44 − 35), which suggests the appendix uses the stricter verdicts and the headline the looser ones. That is my inference, not something the paper states.

## Critique

**What is strong.** The denominator is public, the grader is mechanical, the harness is open, and per-sample transcripts, costs and verdicts are released. That last point is why anyone can redo the pairing and cost arithmetic above. The benchmark also avoids leakage for now: the evaluated models have training cutoffs before the Tsoukalas paper appeared.

**What limits the conclusions.**

- **Interest of the problems.** 37% of the set was proposed by one prolific conjecturer, Zhi-Wei Sun, and for 47% the underlying sequence's OEIS entry lists no links or references. "Open" here often means that few people tried.
- **One run per cell.** Each variant is one pass over 100 conjectures. The three Opus variants each scored 39, yet together they solved 41, so a few solves are luck of the run.
- **Formalization ability is mixed in.** A model can have the right argument and fail to write it in Lean.
- **Scaffold space barely sampled.** Two variants of one library's agent do not show that no scaffold helps. Proof-specific structure, such as a lemma store or a population of sketches, was not tried inside this harness. Those designs also carry their own failure modes, as [the Viva La Vida traces](/blog/paper-reading/ai-agent/viva-la-vida-multi-agent-proof-search-failures) show.
- **Contamination later.** Once a proof is published, the next model may have read it. Future comparisons need to drop conjectures resolved before a model's cutoff.

**What would change my mind** about scaffolds: a structured prover, run on the same 100 statements with the same model, checker and total dollars over at least three seeds, that resolves a set the plain loop misses by ten or more conjectures. Until then, the evidence favours spending the next dollar on a better model or more attempts before more machinery.

For agent builders, three habits transfer: give every attempt a hard dollar cap, keep the grader's sandbox apart from the worker's, and release per-item outcomes.

## References

- Tom Adamczewski. [OEIS Open: How many conjectures can language models turn into theorems?](https://arxiv.org/abs/2608.11941) arXiv:2608.11941v2, 2026. Preprint.
- Code: [epoch-research/LeanOpenProblems](https://github.com/epoch-research/LeanOpenProblems). Results used for the recomputations: [epoch-research/LeanOpenProblems-results](https://github.com/epoch-research/LeanOpenProblems-results) (commit 92d87bf, 15 December 2026).
- George Tsoukalas et al. [Advancing Mathematics Research with AI-Driven Formal Proof Search](https://arxiv.org/abs/2605.22763). arXiv:2605.22763, 2026.
- Related reading: [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search), [Viva La Vida](/blog/paper-reading/ai-agent/viva-la-vida-multi-agent-proof-search-failures), [self-improvement at matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget), [MAKER](/blog/paper-reading/ai-agent/maker-million-step-zero-errors).
