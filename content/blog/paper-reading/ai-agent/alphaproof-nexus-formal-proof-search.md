---
title: "AlphaProof Nexus: a compiler loop, nine Erdős statements, and the cost of an open problem"
date: "2026-12-28"
description: "How Google DeepMind's formal proof search agent works, what its nine Erdős results cover, and why the reported cost per proof leaves out the runs that failed."
tags:
  [
    "paper-reading",
    "agent",
    "formal-verification",
    "lean",
    "theorem-proving",
    "alphaproof",
    "evolutionary-search",
    "llm-for-math",
    "erdos-problems",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Advancing Mathematics Research with AI-Driven Formal Proof Search"
  authors: "George Tsoukalas, Anton Kovsharov, Sergey Shirobokov, et al. (Google DeepMind)"
  venue: "arXiv 2605.22763v2 (2026); published version in Science 394, 234-239 (2026)"
  url: "https://arxiv.org/abs/2605.22763"
---

> [!tldr]
> - AlphaProof Nexus asks a large language model (LLM) to write proofs in Lean, a language whose compiler checks every step, and loops until no gap remains.
> - The full agent closed 9 of 353 formalized Erdős statements and 44 of 492 conjectures from the Online Encyclopedia of Integer Sequences (OEIS).
> - The surprise: a bare loop of LLM plus compiler, run afterwards on the same nine, solved all nine.
> - The catch: "a few hundred dollars per problem" counts successful runs only, and the nine come from seven problem numbers, several of them marked as variants.

**Which version this is.** The paper is published. Crossref's record for DOI [10.1126/science.aej2213](https://doi.org/10.1126/science.aej2213) lists it in *Science*, volume 394, pages 234-239, dated 8 October 2026. I have not read that six-page text, only its metadata and abstract. Everything below analyses **arXiv v2, dated 8 June 2026** (60 pages, appendices included), and the two may differ. The abstracts already do: the *Science* abstract drops the clause saying the basic agent was costlier on the hardest problems.

## 1. The problem: fluent proofs are expensive to check

An LLM can write a convincing proof with one false step on page three. Finding that step costs an expert hours, and an agent that builds on it inherits the error.

A proof assistant removes the reviewer from the inner loop. In Lean, a theorem is a type and a proof is a program of that type, so the compiler either accepts it or points at the line that fails. The one escape hatch is the `sorry` tactic, which closes any goal while still passing the type checker. Proving a theorem therefore means producing code that compiles and contains no `sorry`.

The input is a Lean file called a *proof sketch*: the target theorem with `sorry` as its body, plus definitions and imports. Markers say what the agent may touch.

```lean
namespace Erdos125
open ...

-- EVOLVE-BLOCK-START
-- You can put your definitions and lemmas here.
-- EVOLVE-BLOCK-END

theorem target_theorem_0 :
    answer(
    -- EVOLVE-VALUE-START
    default
    -- EVOLVE-VALUE-END
    ) ↔ 0 < ({x : ℕ | (digits 3 x).toFinset ⊆ {0, 1}}
             + {x : ℕ | (digits 4 x).toFinset ⊆ {0, 1}}
        ).lowerDensity := by
  -- EVOLVE-BLOCK-START
  sorry
  -- EVOLVE-BLOCK-END
```

This is Figure 1(a)'s input. `EVOLVE-BLOCK` regions accept new lemmas and tactics. `EVOLVE-VALUE` regions accept a value, here the yes-or-no answer the agent must also discover. Everything else is frozen, which stops the agent from "solving" a problem by weakening it.

![Figure 1 of Tsoukalas et al. (2026): the Lean input, the assembled prompt with prior attempts and Elo ratings, and one prover episode on Erdős 125 with two AlphaProof calls](/imgs/blogs/alphaproof-nexus-formal-proof-search-fig1.webp)

Panel (c) is worth reading closely. The model decides the answer is `False`, writes a skeleton, and calls AlphaProof, DeepMind's reinforcement-learned Lean prover. Three of four goals close. The model calls the fourth "too monolithic", splits it into smaller lemmas, and the second call reports 6 of 6 proved.

## 2. The core loop: a Ralph loop around a compiler

**The problem it solves.** One LLM session cannot hold an arbitrarily long search. Context fills up and early mistakes keep steering later turns.

**The intuition.** Think of a relay of mathematicians sharing one notebook. Each works until tired, writes down what did and did not work, and leaves. The next starts fresh with only the notebook.

**The mechanism.** This is what the paper calls a *Ralph loop*. A subagent runs a sequence of *episodes*. In each, Gemini 3.1 Pro edits the file through a search-and-replace tool, Lean recompiles after every edit, and errors go back into the conversation. At the end the file is checked by SafeVerify, a tool that confirms the theorem statement is intact and no forbidden axiom was injected. If `sorry` remains, the model writes its lessons into a comment and the next episode starts from that file. If validation fails, the file reverts.

The basic agent, called (A), is $N$ such subagents sharing nothing. They all start from the same sketch and all stop when one succeeds.

```python
def prover_step(sketch):
    session = LlmSketcher(sketch)            # fresh context each episode
    while tool_call := session.recv():
        if tool_call.is_search_replace():
            sketch, feedback = search_replace_then_compile(sketch, tool_call)
        session.send(feedback)
    if lean_compiler.verify_integrity(sketch):  # statement intact, no hacks
        return sketch

def prover_subagent(sketch):
    while within_budget() and sketch.contains_sorry():
        if new_sketch := prover_step(sketch):
            sketch = new_sketch              # the only memory carried over
    return sketch
```

This is condensed from Figure 4 of the paper.

**The math.** If one run succeeds with probability $p$ and runs are independent, then $K$ parallel runs succeed with probability

$$
p_K = 1 - (1-p)^K .
$$

**A worked example.** On problem 12(i), I read $p \approx 0.34$ at $K=1$ from the paper's Figure 3. The formula predicts $1 - 0.66^3 = 0.71$ at $K=3$ and $0.98$ at $K=10$, close to the plotted 0.72 and 0.99. The curves look like independent retries, which is what agent (A) is by construction.

**When it fails.** Retries only help when $p > 0$. Lessons travel down one subagent's lineage and never sideways, so ten subagents can walk into the same wall ten times.

## 3. Adding AlphaProof, a goal cache and a population

The full agent (D) keeps the episode and changes what surrounds it.

![Figure 2 of Tsoukalas et al. (2026): prover subagents feed validated sketches into a population database, and rater subagents rank them to steer the next episode](/imgs/blogs/alphaproof-nexus-formal-proof-search-fig2.webp)

### 3.1 AlphaProof as a tool for small goals

The LLM writes the plan and leaves routine steps as `sorry`. AlphaProof attacks each one by tree search and returns a proof, a disproof, or a failure message. Proofs are pasted into the file; the other two go into the next prompt. A disproof is the valuable case, because it kills a false lemma before the model builds on it.

The budget is tight: typically 400 simulations per goal, at most 5 AlphaProof queries and 90 search-and-replace edits per episode. Solved or disproved goals are cached under a deep hash of the exact Lean state, so two sketches that generate the same subgoal pay for it once.

### 3.2 Ranking unfinished proofs with Elo

**The problem it solves.** Evolutionary search needs a fitness score, but a Lean proof is binary: finished or not. Counting `sorry`s does not work either, since one `sorry` can hide the whole theorem.

**The intuition.** A judge who cannot grade an unfinished essay can still say which of two drafts is more promising. Enough such comparisons give a ladder, as in chess.

**The mechanism.** Rater agents on the cheaper Gemini 3.0 Flash take $P = 7$ sketches and order them by plausibility, clarity and novelty. The orderings are fitted with a Plackett-Luce model, in which each sketch $s$ has a hidden strength $\lambda_s > 0$. In its standard form, the probability of the ranking $1 \succ 2 \succ \dots \succ P$ is

$$
\Pr(1 \succ \dots \succ P) = \prod_{i=1}^{P} \frac{\lambda_i}{\sum_{j \ge i} \lambda_j},
$$

so the winner is drawn in proportion to strength, then the runner-up from those left, and so on. The paper puts the prior $\lambda_s \sim \text{Gamma}(1, r_s)$ with $r_s \sim \text{Gamma}(1,1)$, samples the posterior by Gibbs sampling, and reports

$$
\text{Elo}_s = 1200 + 400 \log_{10} \lambda_s^{\text{mean}},
$$

where $\lambda_s^{\text{mean}}$ is the average of 1,000 samples taken after 200 burn-in samples.

**A worked example.** Strengths 2 and 1 mean the first sketch wins a pairwise match with probability $2/3$ and sits $400 \log_{10} 2 \approx 120$ Elo points higher.

**When it fails.** The score is the raters' opinion, not progress toward a proof. A side note from my own integration: the stated prior has marginal density $1/(1+\lambda)^2$, whose mean is infinite, so the posterior mean of a barely played sketch could be unstable. The paper does not discuss this.

### 3.3 P-UCB: which sketch to work on next

**The problem it solves.** Always extending the top sketch collapses the search into one lineage.

**The intuition.** You mostly go to your favourite restaurant, but one you have never tried gets a bonus for being unknown.

**The math.** Only the 64 highest-rated sketches are eligible. Their Elo ratings are rescaled to $q \in [0,1]$, and each gets

$$
\text{score} = q + c \, \frac{\sqrt{\sum_i V_i}}{v + 1},
$$

where $v$ is this sketch's visit count, $\sum_i V_i$ is the total visits over the eligible set, and $c = 0.2$.

**A worked example** with invented values. Sketches A, B and C have $q$ of 1.0, 0.8 and 0.5 and visit counts of 20, 4 and 0. The total is 24, so the scores are $1.047$, $0.996$ and $1.480$. The weakest, never-visited sketch goes next. After a few visits its bonus shrinks and it has to earn its place on rating.

![P-UCB scores for three sketches: an unvisited sketch with the lowest rating gets the largest exploration bonus and is picked next](/imgs/blogs/alphaproof-nexus-formal-proof-search-2.webp)

**When it fails.** A good idea rated 65th is invisible, and the paper says $c$ and the cutoff of 64 were chosen empirically, with no sweep reported.

## 4. What was proved, and two proofs you can check by hand

| Target | Attempted | Closed |
| --- | --- | --- |
| Erdős statements from the Formal Conjectures repository | 353 | 9 (2.5%) |
| OEIS conjectures, autoformalized by Gemini | 492 | 44 (8.9%) |
| Open algebraic geometry problems | 4 | 2 |

The nine Erdős results are 12(i), 12(ii), 125, 138, 152, 741(i), 741(ii), 846 and 26. That is **seven distinct problem numbers**. The paper's Table 1 marks 138 and 26 as variants, and notes that the variant of 26 was not posed by Erdős. The appendix also says that the answer to 12(ii) implies the answer to 12(i), and that after release it was noted that a minor adjustment to an earlier published construction could have answered both.

Two proofs are short enough to follow.

### 4.1 Erdős 138: a ten-line extension argument

$W(k)$ is the smallest $N$ such that every red/blue colouring of $1..N$ contains $k$ equally spaced numbers of one colour. The question: does $W(k+1) - W(k) \to \infty$?

The proof shows $W(k+1) \ge W(k) + k$. Take a colouring of $1..W(k)-1$ with no one-colour progression of length $k$. Add $k$ more numbers, colouring each red unless that completes a red progression of length $k+1$, in which case use blue.

Suppose both colours are blocked at $M+1$. Then there is a red $k$-term progression with step $d_R$ and a blue one with step $d_B$, both stopping just before $M+1$. Each must use a new number, which forces both steps to be at most $k-1$. Now look at the point

$$
M + 1 - d_R \, d_B .
$$

It is $d_B$ steps back along the red progression and $d_R$ steps back along the blue one, so it must be both colours. Contradiction.

I checked $k=3$ by brute force: $W(3)=9$, and `RRBBRRBB` is a valid colouring of 8. The greedy rule appends `RRR`, giving 11 numbers with no one-colour progression of length 4, so $W(4) \ge 12$.

![Extending a two-colouring by three cells, and why both colours cannot be blocked at once](/imgs/blogs/alphaproof-nexus-formal-proof-search-1.webp)

### 4.2 Erdős 125: two bases that almost line up

Let $A$ be the numbers whose base-3 digits are only 0 and 1, and $B$ the same in base 4. Does $A+B$ have positive *lower density*, meaning does it keep at least a fixed share of $1..N$ for every large $N$?

Counting does not settle it. $|A \cap [1,N]|$ grows like $N^{0.63}$ and $B$ like $N^{0.5}$, and the exponents sum to 1.13, so there are enough pairs to fill the line. The agent shows they collide too often. Pick $3^k \approx 4^m$ and let $M$ be the smaller. Every $x \in A+B$ below $M N_0$ splits into a high part $y \in A+B$ below $N_0$ and a remainder of at most

$$
C = |4^m - 3^k| \, N_0 + \frac{3^k - 1}{2} + \frac{4^m - 1}{3}.
$$

So the density at scale $M N_0$ is at most the density at scale $N_0$ times $(C+1)/M$.

With $k=5$ and $m=4$, $3^5 = 243$ and $4^4 = 256$. At $N_0 = 1$, $C = 13 + 121 + 85 = 219$ and the factor is $220/243 = 0.905$. At $N_0 = 3$ the same pair gives 1.012, which is useless, so we need a closer one: $(k,m) = (24,19)$ gives 0.929. Because $\ln 4 / \ln 3$ is irrational, Dirichlet's approximation theorem supplies close enough pairs at any scale, each cutting the density bound by a factor of at most 0.99. Repeat forever and the lower density is 0.

This result has a lesson attached. The informal statement said "density", and the agent first proved the claim under natural density, a limit that need not exist. Humans corrected the statement to lower density and the agent solved it again. Lean checks the proof against the statement, not the statement against the intent.

## 5. Beyond the Erdős list

The paper also reports collaborations: an exact $O(1/t)$ rate for anchored gradient descent-ascent (with the step schedule searched alongside the proof), Zanello's log-concavity conjecture for pure O-sequences of codimension 3 and type 2, a counterexample settling Green's problem 57, several quantum-graph conjectures, and a bipartite graph reconstruction result under strong extra conditions. These are case studies, not a benchmark with a denominator.

The OEIS sweep has one design choice worth copying. Since Gemini wrote the formal statements, the agent first had to prove *test lemmas* matching the opening terms of each sequence, and humans then reviewed the 44 successes.

## 6. What the ablations say

After the sweep, the authors reran four agents on the nine solved statements: (A) basic, (B) basic plus AlphaProof, (C) basic plus evolution, and (D) everything.

![Figure 3 of Tsoukalas et al. (2026): solve rate against mean cost in dollars for the four agents on six of the nine Erdős statements](/imgs/blogs/alphaproof-nexus-formal-proof-search-fig3.webp)

All nine fell to (A). According to the text, (D) is 2 to 5 times cheaper on problems 138 and 125 and roughly half as cost-efficient on the rest. Other comparisons:

| System | Setting | Solved of 9 |
| --- | --- | --- |
| AlphaProof alone | about 64 v6e TPU hours per problem | 0 |
| Basic loop on Gemini 3.0 Flash or 3.1 Flash-Lite | 100 runs, 24 hours | 0 |
| Codex (GPT-5.5), goal mode | 12-hour limit on failures | 7 |
| Claude Code (Opus 4.7), goal mode | maximum effort | 0 |

![Components of each agent and how many of the nine Erdős statements each system solved](/imgs/blogs/alphaproof-nexus-formal-proof-search-4.webp)

The load-bearing part looks like a frontier model plus compiler feedback. The Codex row suggests the effect is not tied to Gemini or to this harness. I would not rank Codex against Claude Code from this: they ran different prompts, no cost was recorded, and the authors build a competing model.

One slip: the text says runs were grouped "into chunks of size 100/K", which would give a single chunk at $K=1$ and contradict the plotted fractions. It must mean $100/K$ chunks of size $K$.

## 7. Critique

**Strong.** Verification is mechanical and the proofs are public. The failure analysis is candid: on unsolved problems, the best-rated sketches often pushed the whole difficulty into one helper lemma with `sorry`, which explicit prompting did not prevent, or marked a hallucinated lemma as known literature.

**The cost figure is conditional on success.** Cost is summed over successful chunks only, up to the first success. Money spent by failing chunks never appears. On problem 125, agent (A) at $K=10$ solves about 10% of the time at about \$710, which is one successful chunk out of ten. Agent (D) solves about 50% at about \$265. If a failed run costs at least as much as a successful one, which is my assumption and plausible since it runs until the budget ends, the expected spend per proof is at least cost divided by solve rate:

$$
\mathbb{E}[\text{cost per proof}] \;\ge\; \frac{\bar{c}_{\text{success}}}{p}.
$$

That is at least \$7,100 for (A) and \$530 for (D), a gap of about 13 times instead of 2.7. The estimate both raises the bill and strengthens the case for the full agent on this one problem. These inputs are read off a chart, and (D) rests on a single point with no error bar.

![Cost per proof on Erdős 125 as reported for successful runs, and a lower bound once failed runs are counted](/imgs/blogs/alphaproof-nexus-formal-proof-search-3.webp)

Costs for (B) and (D) also exclude AlphaProof, estimated at \$60 (27.5 TPU hours) per problem. And the sweep itself, 353 statements with a cap of 3,000 episodes each, has no reported total.

**The ablation set is selected.** The nine statements are exactly those (D) solved. Anything (A) could solve and (D) could not is absent by construction, and anything (A) cannot solve was never a candidate. "The basic agent solved all 9" is a fact about these nine, not evidence that (A) would have found nine on its own across 353.

**Missing ablations.** No run varies the rater (a random or `sorry`-count fitness would show what Elo buys), the value of $c$, or the episode caps. The appendix does report that (D) with one generator sampling from the database did worse than the basic setup, so sampling helps only as a way to coordinate parallel workers.

**What would change my mind.** I currently read the result as "the model and the compiler did the work". I would switch to "the architecture matters" if (A) and (D) were run on all 353 statements under one fixed dollar budget, failures counted, and (D) closed clearly more of them.

## 8. What to take into your own agent

You want a checker that cannot be argued with, a frozen specification, an explicit marker for unfinished work, and a fresh context that inherits only the artifact.

Use it when correctness is mechanically checkable and the specification is short enough to audit by eye: type-level proofs, verified kernels, tests that truly pin down behaviour. Do not expect it where the specification is the hard part. The same loop against a weak test suite optimizes for passing the suite. The misformalizations this agent exposed show the gap survives even a proof checker.

## References

- Tsoukalas et al., "Advancing Mathematics Research with AI-Driven Formal Proof Search", [arXiv:2605.22763](https://arxiv.org/abs/2605.22763) (v2, the version analysed here).
- Published version: *Science* 394, 234-239, [doi:10.1126/science.aej2213](https://doi.org/10.1126/science.aej2213) (not read).
- Lean proofs released by the authors: [google-deepmind/alphaproof-nexus-results](https://github.com/google-deepmind/alphaproof-nexus-results).
- Related posts: [Seed-Prover](/blog/machine-learning/frontier-models/seed-prover-formal-theorem-proving-lean-imo), [CombiBench](/blog/paper-reading/reasoning/combibench), [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents).
