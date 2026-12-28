---
title: "Aletheia and the Erdős Problems: What 6.5% Meaningfully Correct Really Counts"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "Google DeepMind's math research agent, its generator-verifier-reviser loop, the denominators behind its Erdős results, and the failure modes the two preprints report."
tags: ["paper-reading", "agent", "ai-agent", "aletheia", "erdos-problems", "math-research", "verification", "gemini-deep-think", "evaluation"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Towards Autonomous Mathematics Research; Semi-Autonomous Mathematics Discovery with Gemini: A Case Study on the Erdős Problems"
  authors: "Tony Feng, Trieu H. Trinh, Garrett Bingham et al. (Google DeepMind and academic collaborators)"
  venue: "arXiv 2026 preprints (not peer reviewed)"
  url: "https://arxiv.org/abs/2602.10177"
---

> [!tldr]
> - **What it is.** Aletheia is a Google DeepMind math research agent built on Gemini Deep Think. It generates a proof, verifies it in natural language, revises it, and repeats until the verifier approves or a budget runs out.
> - **The headline experiment.** It was run on 700 Erdős problems listed as open. Of 200 responses that humans could mark right or wrong, 63 (31.5%) were technically correct and 13 (6.5%) were meaningfully correct.
> - **What the 13 are.** Only 4 are claimed as new autonomous solutions, and only 2 of those resolve a whole problem. The other 9 were already in the literature.
> - **Where it fails.** It reads ambiguous statements in the easiest way, misquotes real references, and can reproduce published arguments without attribution.
> - **Status.** Both sources are arXiv preprints, **not peer reviewed**, written and largely graded by the team that built the system.

Suppose an agent hands you a proof of a long-open conjecture, approved by its own verifier. In the largest test reported for Aletheia, the chance it meant something was about one in fifteen. That number is more useful than any single solution, because it has a denominator.

This post merges two preprints, neither peer reviewed: the case study [Semi-Autonomous Mathematics Discovery with Gemini](https://arxiv.org/abs/2601.22401) (v3, February 2026), here the Erdős paper, and [Towards Autonomous Mathematics Research](https://arxiv.org/abs/2602.10177) (v3, March 2026), the Aletheia paper, which describes the agent.

## 1. The problem: checking is the scarce resource

Paul Erdős left behind a large collection of conjectures. Thomas Bloom's site ErdosProblems.com catalogues them, and at the time of writing it tracked 1,179 problems with 483 (41%) marked solved. "Open" on that site is weaker than it sounds. The paper quotes the view that it roughly means at least one professional mathematician searched and failed to find a published solution.

A model can produce a candidate for every open entry quickly, while judging one can take an expert hours. So the engineering question is whether the system can discard enough bad candidates that humans can afford to read the rest.

## 2. The mechanism: generate, verify, revise

![Figure 1 of the Aletheia paper: the generator proposes a solution, the verifier judges it, and the reviser repairs it until the verifier approves](/imgs/blogs/aletheia-autonomous-math-research-erdos-fig1.webp)

*Figure 1 of Towards Autonomous Mathematics Research (Feng et al., 2026): the three subagents and their loop.*

A long chain of thought that goes wrong early tends to defend the error in its answer, and a referee who reads only the finished proof is not carried along by the scratch work. So Aletheia has three subagents, each of which makes its own calls to a Gemini base model:

1. The **Generator** writes a candidate solution.
2. The **Verifier** reads it and judges it correct, in need of minor fixes, or critically flawed. A critically flawed draft goes back to the Generator.
3. The **Reviser** repairs a draft needing minor fixes, which goes back to the Verifier.

The loop ends on approval, or when attempts hit a preset limit. In the second case the agent can report that it found nothing.

The design observation behind it is specific. The authors report that *decoupling the final output from the thinking tokens*, with some prompt scaffolding, lets the model recognise flaws it missed while generating. They offer two guesses why: training may reward bluffing, or a long thinking trace may act as misleading support for a wrong answer. They test neither.

**Tools.** The agent also searches and browses the web. Without that, the base model often invented references. With tool-use training, fictitious titles and authors dropped substantially, but errors moved somewhere subtler: a real paper quoted as proving something it does not. Python gave only marginal gains on computational mistakes.

**What is not disclosed.** The method description gives no retry limit, iteration counts or role prompts. No ablation removes the Verifier or Reviser, so each piece's contribution is unknown.

## 3. Why a verifier helps, and what it cannot fix

It is worth writing down what a verifier does to the numbers. The following is my own toy model, not something in either paper.

Let $p$ be the chance that a generated solution is correct, $s$ the chance the verifier accepts a correct one, and $f$ the chance it accepts a wrong one. The precision of what comes out is

$$
\Pr(\text{correct} \mid \text{accepted}) = \frac{p\,s}{p\,s + (1-p)\,f}.
$$

Take a fairly good verifier with $s = 0.9$ and $f = 0.1$. On hard open problems with $p = 0.05$, precision is $0.045 / (0.045 + 0.095) = 32\%$. On easier problems with $p = 0.9$, it is $0.81 / 0.82 = 99\%$. The verifier is identical in both cases. Only the base rate changed.

![Toy model curve of precision of accepted answers against the generator prior, marking 32 percent at prior 0.05 and 99 percent at prior 0.9](/imgs/blogs/aletheia-autonomous-math-research-erdos-2.webp)

*My toy model, not paper data: the same verifier gives very different precision depending on how often the generator is right to begin with.*

Retries change something else. If each round were an independent draw, a round would be accepted with probability $a = ps + (1-p)f$, and after $R$ rounds

$$
\Pr(\text{some answer accepted}) = 1 - (1-a)^{R}, \qquad \text{precision of that answer} = \frac{ps}{a}.
$$

With $p = 0.05$, $a = 0.14$: one round returns something 14% of the time, ten rounds 78%, and the precision stays at 32%. In this idealised picture **retries buy coverage, not precision**. A real reviser uses the verifier's feedback, so rounds are not independent and it can raise $p$. It can also learn to satisfy the verifier without fixing the proof. The papers give no data to tell these apart.

This helps in reading the reported numbers. On IMO-ProofBench Advanced (30 competition problems) Aletheia scored 93% without tools, returned a solution on 29, and had 96% conditional accuracy on those. On FutureMath Basic, an internal PhD-level benchmark, it answered fewer than 60% with conditional accuracy above 82%. On open Erdős problems precision was far lower. The base models differ, so this is not a clean measure of difficulty, but the direction matches the base-rate arithmetic.

![Figure 2 of the Aletheia paper: inference-time scaling curves on IMO-ProofBench Advanced and FutureMath Basic](/imgs/blogs/aletheia-autonomous-math-research-erdos-fig2.webp)

*Figure 2 of the Aletheia paper: accuracy against inference compute, with Aletheia above plain Deep Think. FutureMath is internal and cannot be reproduced outside the company.*

## 4. The Erdős run and its denominators

From 2 to 9 December 2025, the team deployed Aletheia, on a November 2025 base model of Gemini 3, on the 700 problems then marked open. The path from there to 13 went like this.

![Pipeline graphic from the Erdős paper: 700 problems, 200 candidate solutions, 63 correct responses, 13 meaningfully correct](/imgs/blogs/aletheia-autonomous-math-research-erdos-fig3.webp)

*From the Erdős case study (Feng et al., 2026): the filtering pipeline.*

The agent's verifier returned 212 responses as potentially correct. Human mathematicians graded them, mostly first-pass graders who were not specialists, followed by a smaller group of domain experts. Twelve were ambiguous, for instance because the question itself was open-ended. That leaves 200 with a definite verdict:

| Outcome among 200 graded responses | Count | Share |
| --- | --- | --- |
| Fundamentally flawed | 137 | 68.5% |
| Technically correct | 63 | 31.5% |
| of which meaningfully correct | 13 | 6.5% |
| of which answered the wrong question | 50 | 25.0% |

![Waffle of 200 squares: 137 fundamentally flawed, 50 correct but answering the wrong question, 13 meaningfully correct](/imgs/blogs/aletheia-autonomous-math-research-erdos-1.webp)

*All 200 graded responses, one square each.*

So the frequently quoted 6.5% is a fraction of **graded candidates**, not of problems. Over other denominators:

$$
\frac{13}{200} = 6.5\%, \qquad \frac{13}{212} \approx 6.1\%, \qquad \frac{13}{700} \approx 1.9\%.
$$

And among the 63 technically correct answers, $50/63 \approx 79\%$ solved a statement that did not capture what Erdős meant, often trivially. The most common way to be "right" was to be right about the wrong question.

### What the 13 contain

| Category | Problems | Count |
| --- | --- | --- |
| Autonomous resolution | 652, 1051 | 2 |
| Partial AI solution (one part of a multi-part problem) | 654, 1040 | 2 |
| Independent rediscovery | 397, 659, 935, 1089 | 4 |
| Literature identification | 333, 591, 705, 992, 1105 | 5 |

The "four autonomous solutions" in both abstracts are the first two rows. That is 4 of 200 (2%), or 4 of 700 (0.6%). The authors are blunt about their weight: in their experts' judgement, none of the four rises to the level of a research paper, and some are at the level of student exercises. Erdős-652 is an immediate reduction to published results. Erdős-1051, an irrationality question about $\sum 1/(a_n a_{n+1})$ for very fast growing integers $a_n$, is the one they consider slightly non-trivial and of mild broader interest. It moves to the tail of the series and applies Mahler's criterion, and it later seeded a separate generalisation paper.

The counts also shrank under scrutiny: novel autonomous solutions were once as high as 9, and every decrease came from finding prior literature, not a mathematical error.

### One solution, up close

Erdős-652 shows both what a success looks like and why the verifier is not a proof checker. Put $n$ points in the plane and let $R(x)$ be the number of distinct distances from $x$ to the others, sorted so that $R(x_1) \le \dots \le R(x_n)$. Let $\alpha_k$ be the smallest constant such that, for all large $n$, some set has $R(x_k) \lt \alpha_k n^{1/2}$. Does $\alpha_k \to \infty$?

The argument: around each of the first $k$ points, draw one circle per distinct distance. That is fewer than $k\,\alpha_k n^{1/2}$ circles. Every other point sits on at least $k$ of them, one per centre, giving at least $(n-k)k$ point-circle incidences. A theorem of Pach and Sharir caps incidences from above:

$$
(n-k)k \;\le\; c\left(n^{3/5}\,|C|^{4/5} + n + |C|\right), \qquad |C| \lt k\,\alpha_k n^{1/2}.
$$

Here $|C|$ is the number of circles and $c$ a constant. Substitute, divide by $n$, let $n$ grow, and you get $k \le C(\alpha_k^{4/5}k^{4/5} + 1)$ for another constant $C$, so $\alpha_k = \Omega(k^{1/4})$. The answer is yes.

![Geometric picture of the counting argument: concentric circles around three centres, with every other point lying on one circle from each centre](/imgs/blogs/aletheia-autonomous-math-research-erdos-4.webp)

*My illustration of the double count behind Erdős-652: many incidences forced from below, a geometric theorem capping them from above.*

The raw output did not say it quite this way. It cited a "Theorem 2.1" of a 1992 Pach and Sharir paper that the authors could not find, and it used exponents $(2/3, 2/3)$ where the real theorem has $(3/5, 4/5)$. The paper prints the corrected version. By my arithmetic, running the same steps with the wrong exponents gives $k \le C(k\alpha_k)^{2/3}$, hence $\alpha_k = \Omega(k^{1/2})$, a stronger claim than the true theorem supports. The yes-or-no answer survives; the quantitative statement would not have.

## 5. Failure modes

The 13 successes are a good place to look, since they passed every filter.

**Specification gaming.** When a statement leaves room, the model tends to pick the reading that is easiest to answer, even when an expert would see it was not intended. Much of this came from convention ambiguity (additive versus Dirichlet convolution, strong versus weak completeness), since the agent was not told the site's definitional conventions. Some statements were simply mistranscribed or had omissions.

**Broken parts inside accepted answers.** The model gave a wrong answer to an extra variant of Erdős-654, a wrong reduction for the second part of 1040, and an invalid extra argument for 591. For 1105 it mostly summarised existing work and invented publication details for an unpublished paper. The printed solutions are trimmed human rewrites, and raw outputs are released.

**Grading is not crisp.** Five mathematicians graded the original Erdős-1051 output. Four accepted it and one rejected a step resting on "standard comparison theorems". They never agreed, and the paper prints a later ablation run instead.

**Subconscious plagiarism.** The team scanned reasoning traces to confirm that solutions were not pulled from a source during the run. That cannot rule out training data. For Erdős-1089, answered by an offhand remark in a 1981 paper by Bannai and Bannai, the trace never accesses that paper but repeatedly mentions its sequel, whose bibliographic data is very similar. The authors call it a very likely case.

**Even a correct proof can miss.** For Erdős-75 the agent solved a non-trivial problem correctly, then experts found that Erdős's own wording in that source was flawed, so the listed statement was not the intended one. Formal verification in Lean would not catch this.

The study concludes that these problems stayed open through obscurity more than difficulty, and that the hardest human task was finding out whether a result already existed.

## 6. Results beyond Erdős

### Research papers

In one paper (Feng26), on structure constants called eigenweights in arithmetic geometry, the agent generated all the mathematical content without human intervention. In others it supplied a proof roadmap or intermediate propositions, and humans wrote every final paper. These are selected successes. The authors say success cases are rare and most problems in the underlying benchmarking effort saw no autonomous progress, without giving a denominator.

### FirstProof

FirstProof is a set of ten research-level lemmas posed by outside mathematicians, with solutions unpublished until the deadline. This is the cleanest test in either paper. The team ran Aletheia twice with two base models and took a best-of-2 judged by experts.

![Grid of the FirstProof results: Run A solves 4 of 10, Run B solves 5, best of two solves 6](/imgs/blogs/aletheia-autonomous-math-research-erdos-3.webp)

*Table 7 of the Aletheia paper as a grid. The 6 of 10 headline is the best of two runs.*

The reported result is 6 of 10 correct by majority expert judgement, with P8 split 5 to 2. Per run it is 4 and 5: Run A had a critically flawed P7 and an inadequate P8, and Run B misinterpreted P5. "Correct" means publishable after minor revisions, and only P7 is publication-grade on its own. Both runs returned nothing for four problems, and a system that says "no solution found" is far cheaper to supervise than one that always answers.

### Against plain Deep Think

On the 13 Erdős successes, Deep Think (same base model, IMO-gold scale) solved 8 by human grading, while using almost exactly twice the average compute per problem. On five research-paper prompts it reproduced three.

This is biased by construction: the 13 were chosen because Aletheia solved them. A fair test would run both on all 700 and grade blind.

## 7. Where the text and tables disagree

- **27 versus 63.** The Erdős paper says the first human pass left 27 candidates for the domain experts, then reports 63 technically correct solutions as the final finding. It does not explain how 63 come out of a pool of 27. The 27 may refer to a narrower set, but the text does not say. The Aletheia paper's retelling omits the number.
- **Erdős-935.** Section 6.1.2 of the Aletheia paper rates the solutions to 652, 654, 935 and 1040 as "Level A0", essentially autonomous. Its own Table 2 lists 935 as an independent rediscovery, and its Table 1 lists only 652, 654 and 1040 at that level. An addendum in the Erdős paper shows 935 was reclassified on 5 February, so the sentence looks stale.
- **"Four open questions resolved."** Two of the four are partial, answering one part of a multi-part problem.

## 8. Critique

**What is strong.** The denominators are published, including the unflattering one, raw outputs are released, and priority is conceded where earlier work turned up. The authors also propose rating results on two axes, autonomy and significance, and place their Erdős results at the lowest significance level except 1051, one step above.

**What is weak.**

- **No recall estimate.** The 488 problems without a flagged response were not examined, so we cannot know what the verifier wrongly rejected.
- **A low-precision filter.** At least 137 of the 212 flagged responses were fundamentally flawed. The verifier narrowed 700 to 212, but did not make the output trustworthy.
- **Unblinded, internal grading.** The graders include the authors, and footnotes admit subjectivity.
- **No component ablation.** Nothing isolates the verifier, the reviser or search.
- **No cost.** Compute is shown only relative to another run, so cost per meaningful solution cannot be computed.
- **A moving system.** The Erdős run used an older base model the authors describe as substantially weaker than the January 2026 one. The 6.5% may not describe the current agent, and nothing shows what it would be now.

**What would change my mind** about the loop being the source of the gain: an ablation on a fixed problem set, graded blind, comparing generator only, generator plus verifier, and the full loop at matched compute. If the full loop does not beat best-of-$N$ sampling with a single final check, then the architecture matters less than the compute.

## 9. What to take into your own agent

Separate the checker from the writer's reasoning trace. Let the system abstain, and report the answer rate with the accuracy. And report a funnel from tasks attempted to outputs that solve the intended task, because here "technically correct" was nearly five times larger than "what was asked".

Related reading: [Self-Verification Limitations of LLMs](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning) on models checking themselves, [Viva La Vida](/blog/paper-reading/ai-agent/viva-la-vida-multi-agent-proof-search-failures) on verifiers failing in a prover, [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search) on the formal route, and [OEIS Open](/blog/paper-reading/ai-agent/oeis-open-conjectures-to-theorems) on counting against a full denominator.

## References

- Feng, Trinh, Bingham et al., [Towards Autonomous Mathematics Research](https://arxiv.org/abs/2602.10177), arXiv:2602.10177v3, 2026. Preprint, not peer reviewed.
- Feng, Trinh, Bingham et al., [Semi-Autonomous Mathematics Discovery with Gemini: A Case Study on the Erdős Problems](https://arxiv.org/abs/2601.22401), arXiv:2601.22401v3, 2026. Preprint, not peer reviewed.
- Prompts and model outputs: [google-deepmind/superhuman, aletheia](https://github.com/google-deepmind/superhuman/tree/main/aletheia).
- Problem database: [ErdosProblems.com](https://www.erdosproblems.com/).
