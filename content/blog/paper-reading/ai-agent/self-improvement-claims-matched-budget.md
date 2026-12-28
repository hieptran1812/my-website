---
title: "Self-Modification Is Not Self-Improvement: Re-testing Code Evolution Under a Matched Budget"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Two papers re-run self-improvement and code-evolution claims against stricter controls: a frozen driver under shared caps, and simple sampling baselines."
tags: ["paper-reading", "agent", "ai-agent", "self-improving-agents", "code-evolution", "evaluation", "baselines", "equivalence-testing", "llm-optimization", "recursive-self-improvement"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Self-Modification Without Self-Improvement? / Simple Baselines are Competitive with Code Evolution"
  authors: "YinChing Zhao and Harrison Ou; Yonatan Gideoni, Sebastian Risi and Yarin Gal"
  venue: "arXiv 2612.04773 (preprint, not peer reviewed); arXiv 2602.16805v2 (NeurIPS 2026)"
  url: "https://arxiv.org/abs/2612.04773"
---

> [!tldr]
> - **Question.** When a system that rewrites or evolves code looks like it improved, what was it compared against, and was the budget the same?
> - **Paper 1 (Zhao and Ou).** An LLM "improver" that rewrites itself grew from 24 to 127 lines, yet ended level with a frozen copy of the original under shared caps (difference +0.003, 90% CI −0.027 to +0.032). From a weaker seed it did worse.
> - **Paper 2 (Gideoni, Risi, Gal).** Two near trivial baselines, plain random sampling and a sequential variant, are competitive with purpose built code evolution pipelines across four domains.
> - **Surprise.** In one math problem, rewriting the problem formulation moved the bound far more than any search method did.
> - **Where it is weak.** One model and one toy-sized problem suite in the first paper; mostly single runs per problem and unequal proposer models in the second.

A self-improving agent is easy to demonstrate and hard to evaluate. You run it, the score climbs, and the code it wrote looks cleverer than what you started with. Neither fact says the *self-improvement* did anything. A search loop that draws more samples also climbs. A longer program also looks cleverer.

The two papers here test that gap from two directions: whether letting an improver rewrite itself beats keeping it fixed, and whether elaborate evolution pipelines beat sampling the model over and over.

This follows up on the [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents), [Hyperagents](/blog/paper-reading/ai-agent/hyperagents-self-referential-self-improvement) and [Waiting for Gödel](/blog/paper-reading/ai-agent/waiting-for-godel-do-self-improving-agents-improve-at-improving) posts.

**Publication status, exactly.** *Self-Modification Without Self-Improvement?* is an arXiv preprint (v1, 3 December 2026) by two independent researchers, not peer reviewed. It discloses substantial help from AI agents in planning, coding and running the experiments. *Simple Baselines are Competitive with Code Evolution* (v2, 12 October 2026) carries a NeurIPS 2026 footer in its PDF, and NeurIPS lists a poster page for it; its arXiv listing names no venue.

## The setup both papers share

A **self-improver** is code evolution where the program being rewritten is the search loop itself.

The first paper follows the STOP interface (Zelikman et al.): an improver is a Python function `improve` that takes a target program's source, a utility function and a budget, and returns new source. The seed improver $I_0$ is 24 lines. It scores the incumbent, makes up to eight proposals (four at the object level), and keeps a proposal only if it scores higher.

The targets are heuristics for six pseudo-Boolean problems on 100 bits from the IOHprofiler suite, such as Ising ring and NK landscapes. Performance is a normalised utility:

$$U = \frac{f - f_{\text{rand}}}{f_{\text{ref}} - f_{\text{rand}}}$$

Here $f$ is the best objective value the heuristic found within 1,000 evaluations, $f_{\text{rand}}$ is what random search reaches in the same budget, and $f_{\text{ref}}$ is what a fixed hill-climbing hybrid reaches. So $U = 0$ means random search and $U = 1$ means the reference. The seed improver already delivers $U = 1.107$ on sealed instances.

## Technique 1: the fixed driver as a control

**The problem.** If you compare a self-improving run against the untouched seed program, you conflate two things: the value of running more search, and the value of the search program changing.

**The intuition.** To know whether rewriting the method helped, run a second worker who keeps the original method but gets the same ingredients, time and notes on what failed.

**The mechanism.** Both arms start at $I_0$ and keep a history of scores and errors. They differ in one switch, which program runs the improvement step:

$$\text{F: } I_{g+1} = I_0.\text{improve}(I_g, \hat U_{\text{meta}}, B_{\text{gen}}) \qquad \text{R: } I_{g+1} = I_g.\text{improve}(I_g, \hat U_{\text{meta}}, B_{\text{gen}})$$

$g$ counts generations, $\hat U_{\text{meta}}$ is the meta-level score (12 episodes: six problems, two repeats) and $B_{\text{gen}}$ is the per-generation resource vector. The fixed driver F is *stateful*: it reads the history through the same interface, so frozen code does not mean a memoryless search.

![Two lineages: F reuses the 24-line seed every generation while R runs its own growing code](/imgs/blogs/self-improvement-claims-matched-budget-1.webp)

**The budget.** Caps cover model calls, utility requests, test runs, oracle evaluations and CPU time, and every nested call is charged to all its ancestors. In the tight envelope a lineage gets 200 model calls, 8 meta-level utility requests and 600 test runs per generation. A new utility evaluation is refused unless its worst case still fits.

**A worked example.** A utility request can cost up to 48 model calls. With 200 calls per generation, four worst-case requests take $4 \times 48 = 192$, leaving 8. Real runs go further because unused reservations are released, but a request made when little is left gets refused. An improver that learns to stop asking wastes less, without getting smarter at designing heuristics.

**When it fails.** Matched caps are matched *ceilings*, not matched spending. A policy that leaves budget unused is not punished, and one that is call hungry hits the wall first.

## Technique 2: testing for "no difference"

**The problem.** "No significant difference" from an ordinary test is weak. A noisy, tiny study also finds no difference.

**The intuition.** To claim two things are the same, decide beforehand how small a gap you would call irrelevant, then show the data rule out anything bigger.

**The math.** For each block $b$ (one F and one R lineage run side by side on the same instances), take $\Delta_b = U_B(R) - U_B(F)$, where $U_B$ averages 48 sealed test episodes. Then build a confidence interval:

$$\bar\Delta \pm t_{n-1} \cdot \frac{s}{\sqrt{n}}, \qquad \text{equivalent if the 90\% interval lies inside } [-\delta, +\delta]$$

$\bar\Delta$ is the mean difference, $s$ its standard deviation across blocks, $n$ the number of blocks, $t_{n-1}$ the Student critical value and $\delta = 0.05$ the margin, fixed before any F versus R data. Using a 90% interval is the two one-sided tests procedure at level 0.05.

**Worked, with the paper's numbers.** Study 1 has $n = 30$, $\bar\Delta = 0.003$, $s = 0.095$. The standard error is $0.095 / \sqrt{30} \approx 0.0173$, and $1.70 \times 0.0173 \approx 0.029$. The interval is about $[-0.026, +0.032]$, matching the reported $[-0.027, +0.032]$ up to rounding, and it sits inside the margin.

**When it fails.** The verdict is only as strong as $\delta$. The paper says so itself: the fixed driver's whole gain over the seed was $0.044$, *smaller than the margin*. The upper end of the interval, 0.032, is 73% of everything F achieved. Read the verdict as "no large edge", not "no edge".

![Figure 2 from Zhao and Ou (2026): main contrasts with 90 and 95 percent intervals against the equivalence margin](/imgs/blogs/self-improvement-claims-matched-budget-fig1.webp)

## What happened when the improver rewrote itself

R did change. An evolved improver executed 113 of its 150 generations, including all 30 blocks from generation 3 on, and it adopted new versions about as often as F did (97 versus 93 of 150). Median source grew from 24 to 127 lines. It asked for far fewer proposals: 4.07 `generate` calls per generation against F's 8.

It also hit the refusal wall less. F had 54% of its utility requests refused by the envelope, R 33%. Yet the two arms completed about the same number of 12-episode panels, 4.03 for F and 3.85 for R.

![Bar chart of utility requests versus completed panels for the fixed driver and self-applying improver](/imgs/blogs/self-improvement-claims-matched-budget-2.webp)

The endpoint results across four studies:

| Study | Change | R minus F | Reading |
| --- | --- | --- | --- |
| 1 | 30 blocks, 5 generations | +0.003 (90% CI −0.027, +0.032) | equivalent |
| 2 | same blocks, 10 generations | +0.010 (90% CI −0.009, +0.029) | equivalent, nominal |
| 3 | wider envelope, fresh blocks | −0.019 (90% CI −0.036, −0.002) | equivalent |
| 4 | weaker seed, 36 blocks | −0.055 (95% CI −0.107, −0.003) | R worse |

Both policies did beat the seed in Study 1 ($+0.044$ for F, $+0.046$ for R), so the meta-level step helped. Making it self-referential did not add to it. Under the wider envelope F completed 43.9 panels per block and R 29.1, and R left over a third of its model calls unused.

Study 4 is the sharpest test of the obvious rescue, that the seed was too good for rewriting to matter. From a weaker seed both arms improved, but F gained $+0.114$ and R only $+0.059$. The deficit came mostly from three of the six problems (−0.125 there, +0.016 on the other three), and it was smaller in the original 24 blocks (−0.036, interval including zero) than in the 12 completion blocks (−0.093).

The authors also found the winner's curse: on fresh seeds, about 0.036 (F) and 0.042 (R) vanished from claimed adoption gains of 0.082 and 0.073. Their deeper decomposition failed a consistency check in Study 2, so they draw no conclusion from it there.

## Technique 3: the two baselines

The second paper asks a blunter question: how much of code evolution's performance needs the evolution?

**IID random sampling (IID RS).** Prompt the model for a program, many times, independently. Run them all. Keep the best.

**Sequential conditioned sampling (SCS).** Generate one batch, then generate the next while showing the model three random programs from the previous batch that ran successfully, with their scores. Repeat for ten generations, restart, six trials in all. There is no explicit fitness selection: the programs shown are random among those that ran.

IID RS has no hyperparameters of its own and SCS has three, against tens in a system such as ShinkaEvolve.

**The math for comparing under a budget.** Suppose you sampled $n$ programs and $c$ of them match or beat ShinkaEvolve. A budget that buys $k$ samples succeeds with probability

$$P_{\text{match}}(k) = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$

which is one minus the chance that all $k$ draws miss. As a toy example with $n = 10$, $c = 2$, $k = 3$: $\binom{8}{3} / \binom{10}{3} = 56/120$, so $P_{\text{match}} \approx 0.53$.

**When it fails.** It assumes exchangeable samples, which SCS lacks (the paper bootstraps whole trials), and treats ShinkaEvolve's single run as fixed.

![Figure 2 from Gideoni et al. (2026): probability of matching or beating ShinkaEvolve by budget](/imgs/blogs/self-improvement-claims-matched-budget-fig4.webp)

At the full budget of 20 dollars, the curve for SCS ends at 73% and the curve for IID RS at 41%. That is an average over nine problems, not a claim that each problem is matched.

### Math bounds: the search space decides

The nine problems come from AlphaEvolve, for example circle packing (maximise the sum of 26 radii in a unit square) and the kissing number in 11 dimensions. All methods use Gemini 2.5 models, 20 dollars each and the same minimal prompt.

| Problem | ShinkaEvolve | IID RS | SCS |
| --- | --- | --- | --- |
| Kissing number, 11D (higher is better) | 402 | 438 | 438 |
| Circle packing (higher is better) | 2.63598 | 2.632 | 2.63590 |
| Second autocorrelation (higher is better) | 0.8955 | 0.8739 | 0.8795 |
| Problems where the method matches or beats ShinkaEvolve | reference | 4 of 9 | 6 of 9 |

AlphaEvolve's kissing number is 593, far above all three, with a likely much larger budget and more domain knowledge.

The most useful experiment changes the *problem*, not the method. For the uncertainty inequality, all methods improved the previous bound from 0.3523 to 0.3521. The authors then reformulated the verifier: better conditioned Hermite polynomials, and coefficients up to $\alpha_7$ instead of $\alpha_3$. With the same 20 dollars, both baselines and ShinkaEvolve reached 0.3482.

![Number line and bars comparing the gain from search with the gain from a new formulation](/imgs/blogs/self-improvement-claims-matched-budget-3.webp)

Prompts matter as much. ShinkaEvolve with its default expert prompt found the known circle-packing bound 3 times out of 3, and with a minimal prompt 1 time out of 3. Handing the expert prompt to the baselines made them *worse* (2.626 and 2.621), so domain knowledge is not method neutral. The formulation and the hints are written by people, and no pipeline evolves them.

## Technique 4: scoring noisy scaffolds

**The problem.** In agent design, the program being evolved is a *scaffold*, a chain of LLM calls, scored on math questions from the AIME competition. Each question is asked a few times to a small model (GPT-4.1 nano). Thirty questions three times gives 90 draws per score.

**The intuition and a number.** If true accuracy is 25%, the binomial standard error over 90 independent draws is about $\sqrt{0.25 \times 0.75 / 90} \approx 4.6$ points. Evaluate 50 scaffolds of equal skill and the best is expected to land roughly 2 standard errors above the mean, around 10 points of pure luck. That back-of-envelope is mine, not the paper's, but it fits what they see: the automated search methods lose more than 10 points from validation (AIME 2024) to test (AIME 2025), while majority voting loses about 5.

**The mechanism.** The paper proposes an evaluation cascade (score everything cheaply, re-score the top 20% with more repeats) and a **probability of dominance**:

$$P(A_1 > A_2, \ldots, A_M) = \Pr\big[\text{one run of } A_1 \text{ beats one run of every other } A_m\big]$$

with ties split among the leaders. Comparing means can mislead. Their example: a consistent scaffold that always scores 20% against a noisy one that scores 12% nine times in ten and 100% once. The noisy one has the higher mean (20.8%) and loses 90% of head-to-head runs.

**The result.** After re-evaluating discovered scaffolds 10 times, ShinkaEvolve and IID RS are indistinguishable, with $P(\text{Shinka} > \text{IID RS}) = 0.49$. The cascade picks a scaffold at 29.0% on AIME 2025, against 25.7% for Shinka's, 24.7% for plain IID RS, 16.0% for ADAS and 28.7% for a hand-written majority vote of 10.

![Figure 3 from Gideoni et al. (2026): reported versus re-evaluated AIME accuracies per method](/imgs/blogs/self-improvement-claims-matched-budget-fig2.webp)

### Contests and heuristics

On ten MLE-bench Kaggle competitions (24 hours each), SCS matched or beat the dedicated pipeline AIDE on 6 and IID RS on 2, after both gained a debug-until-it-runs loop. On ten ALE-Bench LITE heuristic tasks (50 programs per method), both baselines beat ShinkaEvolve on 8, though the average bars sit close together on a truncated axis.

![Figure 5 from Gideoni et al. (2026): relative ALE-Bench LITE scores per problem and method](/imgs/blogs/self-improvement-claims-matched-budget-fig3.webp)

## What was matched, and what was not

"Matched budget" means different things across these five comparisons. This grid is my reading of the two methods sections.

![Grid showing which of budget, proposer model, prompt and variance reporting were held equal in each comparison](/imgs/blogs/self-improvement-claims-matched-budget-4.webp)

The first paper is the tightest and narrowest. The second is broad and looser: for math bounds the baselines use only Gemini 2.5 Pro while ShinkaEvolve also uses Flash models and ran once per problem, and for scaffolds ADAS was driven by GPT-4o while IID RS used Gemini 2.5 Pro.

## Where the text and the figures or tables disagree

- **"Match or outperform existing methods across all domains."** This holds only for the better of the two baselines in aggregate. SCS trails ShinkaEvolve on 3 of 9 math problems and IID RS on 5. IID RS's average rank is 2.3 against ShinkaEvolve's 1.9, and on Kaggle it matches AIDE on only 2 of 10.
- **"All do worse than majority vote on the test set."** The caption of the AIME figure says this. In its three-repetition panel, IID RS scores 24.4% on AIME 2025 against 23.3% for a majority vote of 5. It does trail the vote of 10 (26.7%).
- **"Subpar scaffolds relative to a simple majority vote."** After re-evaluation ShinkaEvolve's 25.7% is slightly above the vote of 5 (25.0%) and below the vote of 10 (28.7%). The claim depends on which vote.
- **Equivalence versus effect size.** The first paper's verdict is correct under its pre-set rule, but its margin of 0.05 exceeds the 0.044 gain it is judged against. The authors state this; a one-line summary of the paper would likely drop it.

## What the evidence does not support

It does not show that self-modification is useless. The first paper tests one model (`deepseek-flash`, thinking off), one family of 100-bit problems, a single lineage with no archive, and at most ten generations. Systems such as the Darwin Gödel Machine differ on several of these at once: an archive, a coding task where editing the agent and doing the task overlap, and frontier models. The paper cites DGM's 50.0% on SWE-bench against 39.0% without self-improvement and does not refute it.

It does not show that pipelines never matter. The baselines were not tested on much larger budgets, and the authors' expectation that the result holds there is an argument, not a test.

**What would change my mind:** a self-applying improver that beats a stateful frozen driver, under caps that charge tokens or money as well as calls, with a pre-set margin smaller than the driver's own gain, on a task where the meta-level edits and the object skill differ. A thinking-mode model is the obvious first try. The first paper's probes found thinking calls used a median 21,484 completion tokens against 699 without, so call-counted caps would not be fair there.

## What to do with your own claims

Freeze a driver as the control, run IID sampling as the dumb baseline, match model, prompt, verifier and spend, re-score the winner on fresh data, and set your equivalence margin below the effect you care about. The posts on [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation) and the [Huxley-Gödel Machine](/blog/paper-reading/ai-agent/huxley-godel-machine-clade-metric-self-improvement) cover nearby traps.

## References

- YinChing Zhao and Harrison Ou. [Self-Modification Without Self-Improvement? Self-Applying Improvers under Matched Budgets in LLM-Driven Algorithm Design](https://arxiv.org/abs/2612.04773). arXiv 2612.04773, 2026. Preprint. Evidence package: [Zenodo](https://doi.org/10.5281/zenodo.24764825).
- Yonatan Gideoni, Sebastian Risi and Yarin Gal. [Simple Baselines are Competitive with Code Evolution](https://arxiv.org/abs/2602.16805). arXiv 2602.16805v2, NeurIPS 2026 ([poster page](https://neurips.cc/virtual/2026/poster/149355)). Code: [code_evo_simple_baselines](https://github.com/YonatanGideoni/code_evo_simple_baselines).
- [Darwin Gödel Machine: coding agents that rewrite their own source code](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents)
- [Waiting for Gödel: do self-improving agents improve at improving?](/blog/paper-reading/ai-agent/waiting-for-godel-do-self-improving-agents-improve-at-improving)
