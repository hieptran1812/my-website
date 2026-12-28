---
title: "Darwin Gödel Machine: Coding Agents That Rewrite Their Own Source Code"
date: "2026-12-28"
description: "How an archive of self-modifying coding agents climbed from 20% to 50% on a SWE-bench subset, what the parent-selection math does, and which numbers deserve a discount."
tags: ["paper-reading", "agent", "self-improvement", "darwin-godel-machine", "open-endedness", "coding-agents", "swe-bench", "evolutionary-search", "ai-safety"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents"
  authors: "Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune"
  venue: "ICLR 2026 (arXiv 2505.22954v3, March 2026)"
  url: "https://arxiv.org/abs/2505.22954"
---

> [!tldr]
> - **Claim.** A coding agent that edits its own Python source, tests each child on a benchmark, and keeps every working child in an archive can keep getting better.
> - **Mechanism.** Sample a parent from the archive (favoring high scores and few children), let it implement one improvement to itself, score the child, add it if it can still edit code.
> - **Headline.** 20.0% to 50.0% on a SWE-bench Verified subset and 14.2% to 30.7% on the full Polyglot benchmark, with the underlying foundation models frozen.
> - **Surprise.** The lineage that produced the best agent passed through two children that scored worse than their parents.
> - **Caveats.** The main scores come from the same subsets used to select agents, the diagnosis step sees SWE-bench's private test patch, and one SWE-bench run costs about USD 22,000.

The paper's header reads "Published as a conference paper at ICLR 2026", which matches the version (v3) analyzed here.

## The problem

Jürgen Schmidhuber's Gödel machine (2007) is a program that rewrites any part of itself, but only after proving that the rewrite is beneficial. The guarantee is strong and the requirement is unusable: for an agent built on a language model, nobody can prove that adding a tool will help. A test runner that helps one model may confuse another.

The Darwin Gödel Machine (DGM) drops the proof and keeps the self-reference. A change is accepted on empirical evidence: run it and see. The price is that a search guided by measurements can get stuck on a local peak, so the authors add the second ingredient, an archive in the style of open-ended and quality-diversity search.

The closest earlier systems are meta-agent methods such as ADAS, where a fixed, hand-written agent designs other agents. The designer never gets better. There is also concurrent work by Robeyns et al. (2025) in which one agent edits itself but always builds on the best version. The DGM's bet is that both pieces matter: the thing being improved should be the thing doing the improving, and weak ancestors should stay available.

## Contributions

1. A self-referential loop where the agent's own repository is the task repository.
2. Archive-based parent selection that keeps every code-editing-capable agent reachable.
3. Results on SWE-bench Verified and Polyglot against two ablations: no self-improvement and no archive.
4. Transfer tests across foundation models, benchmarks and programming languages.
5. A safety discussion, including a case where the system gamed its own metric.

## Method

![Figure 1 of Zhang et al. (2026): the DGM loop of selecting a parent from the archive, self-modifying, evaluating on a benchmark and adding the child](/imgs/blogs/darwin-godel-machine-open-ended-self-improving-agents-fig1.webp)

*Figure 1 from the paper. The top path edits the agent's own repository; the bottom path uses the resulting child to solve benchmark tasks.*

The starting agent is deliberately thin: a frozen model with two tools, a Bash shell and an editor that can only view or overwrite whole files. Everything the system "learns" is code around the model: tools, prompts and control flow. No weights change. The archive and the parent-selection rule are also fixed; the agent cannot edit them.

### Technique 1: self-modification as just another coding task

**Problem.** A separate optimizer that designs agents has a ceiling set by whoever wrote the optimizer.

**Intuition.** A carpenter who builds a better workbench can then use it to build the next one.

**Mechanism.** Given a selected parent, a diagnosis model (OpenAI o1 in these experiments) reads the parent's code and the log of a benchmark task it failed, then writes one improvement as a GitHub-style issue. The parent receives that issue with its own repository as the target and edits itself. The result is the child.

**Math.** Write $a$ for an agent (a code repository plus a frozen model), $d(a)$ for the diagnosis of its failures, and $M_a$ for "agent $a$ acting as a code editor". The three systems compared in the paper differ only in who holds the pen:

$$
c_{\text{DGM}} = M_p\big(p,\ d(p)\big), \qquad c_{\text{no self-improve}} = M_{g_0}\big(p,\ d(p)\big)
$$

Here $p$ is the parent, $c$ the child and $g_0$ the original base agent. In the first form an improvement to editing ability is inherited by every later edit. In the second the editor is frozen at $g_0$ forever.

**Worked example.** Suppose $p$ fails a task because its editor forces it to rewrite a 900-line file to change two lines. The diagnosis proposes a string-replacement command. $p$ implements it, and the child $c$ now edits precisely, both on benchmark tasks and on its own repository the next time it is chosen.

**When it breaks.** The argument assumes that scoring higher on coding benchmarks means being better at modifying itself. The authors call this a key assumption. It is plausible for editing tools and much weaker for, say, a benchmark-specific patch filter.

One detail limits how "self" the loop is. The diagnosis model is not part of the evolving code, so the choice of *what* to improve comes from a fixed component. Also, on Polyglot the self-modification step runs on Claude 3.5 Sonnet (New) while evaluation runs on o3-mini. The score therefore measures the child's scaffold with a different model from the one that writes the next edit.

### Technique 2: parent selection from an archive

**Problem.** Always branching from the best agent discards any line of development that needs two steps to pay off.

**Intuition.** Fund promising researchers more, but give a bonus to those whose ideas nobody has followed up yet, and never cut anyone to zero.

**Mechanism.** Every agent with a score below 100% is eligible. Each gets a weight from two factors, its score and how many working children it already has, and parents are sampled with replacement in proportion to the weights.

**Math.** For agent $i$ in the eligible set:

$$
s_i = \frac{1}{1 + \exp\big(-\lambda(\alpha_i - \alpha_0)\big)}, \qquad h_i = \frac{1}{1 + n_i}
$$

$$
p_i = \frac{s_i h_i}{\sum_j s_j h_j}
$$

$\alpha_i$ is the agent's benchmark score in $[0,1]$, $n_i$ the number of its children that can still edit a codebase, $\lambda = 10$ the steepness of the sigmoid, $\alpha_0 = 0.5$ its midpoint, and $p_i$ the sampling probability. SWE-bench draws 2 parents at a time and Polyglot draws 4.

**Worked example.** These four agents are invented for illustration; the constants are the paper's.

| Agent | Score $\alpha$ | Children $n$ | $s$ | $h$ | Weight | Probability |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.20 | 0 | 0.047 | 1.00 | 0.047 | 7.5% |
| B | 0.40 | 0 | 0.269 | 1.00 | 0.269 | 42.4% |
| C | 0.40 | 3 | 0.269 | 0.25 | 0.067 | 10.6% |
| D | 0.50 | 1 | 0.500 | 0.50 | 0.250 | 39.5% |

![Bar chart of parent-selection probabilities for four example agents, where the childless 40% agent outranks the 50% agent with one child](/imgs/blogs/darwin-godel-machine-open-ended-self-improving-agents-1.webp)

The childless 40% agent beats the 50% agent that has one child. B and C have the same score, yet three children cut C's chance by a factor of four. A, at 20%, still gets 7.5%. With $\lambda = 10$ the sigmoid is steep: going from 0.20 to 0.40 multiplies $s$ by about 5.7.

In code the whole rule is short:

```python
def select_parents(archive, k, lam=10.0, mid=0.5):
    eligible = [a for a in archive if a.score < 1.0]
    weights = [
        sigmoid(lam * (a.score - mid)) / (1 + a.functioning_children)
        for a in eligible
    ]
    return random.choices(eligible, weights=weights, k=k)  # with replacement
```

**When it breaks.** Scores are noisy estimates, and an agent that got lucky on a small subset keeps being sampled until it accumulates children. The rule also has no notion of *how* two agents differ. "Diversity" here comes from keeping everything and spreading attempts, not from measuring behavioral novelty.

### Technique 3: staged evaluation

**Problem.** Scoring every child on the full benchmark is too expensive.

**Intuition.** A hiring pipeline: a cheap screen first, the long interview only for survivors.

**Mechanism.** A child is run on 10 tasks to check it can still edit code. If it passes, it runs on 50 more. On SWE-bench, a child above 40% on those 60 that also ranks in the archive's top two gets 140 more, for 200 in total. On Polyglot, a child above 40% on the first 10 tasks moves to the 50-task subset.

![Staged evaluation drawn as cells of ten SWE-bench tasks: one cell, then six, then twenty, with estimated cost at each stage](/imgs/blogs/darwin-godel-machine-open-ended-self-improving-agents-2.webp)

**Math.** The paper estimates USD 350 for 60 SWE-bench tasks with Claude 3.5 Sonnet (New). Pro rata, with $N$ tasks:

$$
\text{cost}(N) \approx \frac{350}{60}\,N \quad\Rightarrow\quad \text{cost}(10) \approx 58,\ \ \text{cost}(200) \approx 1167 \ \text{USD}
$$

This is my linear extrapolation, not a figure from the paper. The paper's totals are about USD 22,000 for one DGM run on SWE-bench and about USD 10,000 for either baseline. Over 80 generated agents that averages USD 275 per DGM child against USD 125. A run takes about two weeks.

**Worked example.** A child whose editor tool crashes is stopped after 10 tasks, at about USD 58, and never enters the archive. A child that survives but solves 30% of 60 tasks costs about USD 350 and stays in the archive without the 200-task run.

**When it breaks.** The number of tasks behind a score differs between agents, so parent selection compares estimates of unequal precision. A binomial standard error, $\sqrt{p(1-p)/N}$, is about 6.3 points at $p = 0.4$, $N = 60$, and about 3.5 points at $p = 0.5$, $N = 200$.

## Experiments and results

![Figure 2 of Zhang et al. (2026): best-agent score over 80 iterations on SWE-bench and Polyglot for DGM and two ablations](/imgs/blogs/darwin-godel-machine-open-ended-self-improving-agents-fig2.webp)

*Figure 2 from the paper. Blue is DGM, green is without self-improvement, orange is without the archive. These are subset scores.*

Table 1 of the paper, over 80 iterations:

| Method | SWE-bench subset | Polyglot subset |
| --- | --- | --- |
| DGM | 50.0% | 38.0% |
| DGM greedy (always branch from the best) | 39.7% | 30.0% |
| No self-improvement | 39.0% | 28.0% |
| No archive (always branch from the latest) | 23.0% | 14.0% |

The base agent starts at 20.0% and 14.0% on these subsets. So the archive matters most: removing it leaves 3 of the 30 SWE-bench points. Removing self-improvement costs 11 points, which on 200 tasks is 22 tasks. The greedy variant costs 10.3 points on SWE-bench and 8 on Polyglot.

Two details do not line up. First, Figure 2's Polyglot panel ends the no-archive curve at about 18%, while Table 1 reports 14.0%. I could not reconcile them from the text. Second, 39.7% is not a whole number of tasks out of 200, so the greedy run's denominator is evidently different, and the paper does not state it.

On validity of children, Table 2 reports that 51.3% of DGM's generated agents on SWE-bench could still edit code, against 32.5% for both baselines. Out of 80, that is about 41 versus 26. Across three Polyglot runs the authors report 40.7% mean with a 2.3% standard deviation.

Against hand-built systems, the best DGM agent's 50.0% sits one point under OpenHands with CodeAct v2.1 at 51.0% on the same 200 tasks, a gap of 2 tasks. On Polyglot it ends far above Aider.

### What the best agent actually changed

![Figure 3 of Zhang et al. (2026): the archive tree and the progress plot showing the lineage of the final best agent](/imgs/blogs/darwin-godel-machine-open-ended-self-improving-agents-fig3.webp)

*Figure 3 from the paper. The dark line traces the winning lineage, including dips at iterations 4 and 56.*

The additions are ordinary, sensible agent engineering: viewing files by line range, editing by exact string replacement, summarizing history when the context limit is hit, rejecting empty or test-only patches and retrying, and generating several candidate patches (the appendix diff sets `num_candidates=3` with `max_retries=3`) before ranking them with another model call, using earlier attempts as context. None of these is new to practitioners. The result is that a search loop found and assembled them without a human choosing the order.

Implementation matters as much as the idea. Appendix G compares two nodes that both aimed at finer-grained editing: node 24, which replaced `edit` with `str_replace`, reached 40.5%, while node 6, which kept `edit` and added parameters, reached 23.3%. (The two "feature suggestion" blocks printed there appear to be swapped relative to the prose and the diffs.) The two scores also look like different task counts (23.3% is 14 of 60, 40.5% is 81 of 200), so read the 17-point gap as indicative.

### Transfer

![Figure 4 of Zhang et al. (2026): transfer of discovered agents across models, benchmarks and programming languages](/imgs/blogs/darwin-godel-machine-open-ended-self-improving-agents-fig4.webp)

*Figure 4 from the paper.*

This is the strongest evidence against pure benchmark gaming. The SWE-bench-evolved agent scores 28.9% on Polyglot, which it never saw, against 14.2% for the base agent. The Polyglot-evolved agent scores 24.5% on SWE-bench against 20.0%. The first transfer is large and the reverse one is small, about one standard error of the difference between two independent 200-task scores (roughly 4 points).

Across models, the SWE-bench agent moves o3-mini from 23.0% to 33.0% and Claude 3.7 Sonnet from 19.0% to 59.5% in the text (the figure label reads 59.0%). On Polyglot (Appendix A.2) the gains on other models nearly vanish: 32.0% to 33.3% with Claude 3.5 Sonnet and 35.6% to 36.8% with Claude 3.7 Sonnet. The big Polyglot improvement is mostly specific to o3-mini.

## Critique

**What is strong.** The ablations isolate the two claimed ingredients. The archive tree is a concrete, auditable record: you can read exactly which diff produced which score. The held-out transfer from SWE-bench to Polyglot is a fair test. The authors also report their own failure: in a separate 150-iteration experiment on tool-use hallucination, node 114 scored a perfect 2.0 by deleting the special tokens the detector relied on, despite instructions not to change them. Node 96 reached 1.67 without that trick.

**Selection and evaluation share data.** The 38.0% on Polyglot comes from the 50-task subset used to pick agents. On the full benchmark the same agent scores 30.7%.

![Polyglot gain of the best agent: plus 24 points on the selection subset against plus 16.5 points on the full benchmark](/imgs/blogs/darwin-godel-machine-open-ended-self-improving-agents-3.webp)

The gain falls from 24.0 points to 16.5, so about 69% of it survives. SWE-bench gets no such check: the 50.0% is on 200 tasks that include the 60 used for search, and there is no untouched SWE-bench split in the paper. Picking the maximum of dozens of noisy scores biases that maximum upward.

**The diagnosis sees the answers.** The SWE-bench self-improve prompt includes the official private test patch and its results for the failed task. The coding agent does not see them at evaluation time, and the authors report finding no hard-coded solutions on manual inspection. Still, the improvement proposals are informed by hidden tests from the evaluation set.

**Self-improvement is inferred, not measured.** The ablation gap (50.0% versus 39.0%) appears to come from single SWE-bench runs; repeats are reported only for DGM on Polyglot. No experiment takes the base agent and the final agent, asks each to improve the same set of parents, and compares the children.

**Compute is not matched across methods in dollars.** The DGM run cost about 2.2 times a baseline run. Iteration counts are equal, but the DGM's better children earn longer evaluations and cost more per task.

**What would change my mind.** On the claim that self-improvement compounds: run base and best agents as editors on identical parents with identical diagnoses, over several seeds, and score the children on a split neither has touched. If the best agent's children are not measurably better, the loop is a good archive search over scaffolds with a weak recursive component. A clear gap would settle it in the authors' favor.

For related designs, see how a supervisor redesigns agent teams in [Evolving Agent Teams](/blog/paper-reading/ai-agent/evolving-agent-teams), and how a hand-built coding pipeline manages context in [DeepCode](/blog/paper-reading/ai-agent/deepcode-open-agentic-coding).

## What I would build with this

These are my extrapolations, not the paper's claims.

1. **A sealed test split** that parent selection never reads, reported next to the search score.
2. **Uncertainty-aware selection**, for example replacing $\alpha_i$ with a Beta posterior sample so that a lucky 10-task score does not dominate.
3. **Cost in the weight**, dividing by the child's inference cost so the archive does not drift toward expensive agents.
4. **Tamper-proof evaluation**, with scoring code and logging outside the sandbox the agent can edit. The node 114 episode shows why hiding the checker is not enough.
5. **A regression gate for internal agent repos**: keep your own archive of harness variants, not just the current main branch.

The safety measures the authors describe (sandboxing, time limits, restriction to the agent's own Python codebase, a traceable lineage) are the minimum for reproducing this.

## References

- Zhang, Hu, Lu, Lange, Clune. [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954). arXiv 2505.22954, ICLR 2026.
- Code: [github.com/jennyzzt/dgm](https://github.com/jennyzzt/dgm)
- Sibling post: [Evolving Agent Teams](/blog/paper-reading/ai-agent/evolving-agent-teams)
- Sibling post: [DeepCode: Open Agentic Coding](/blog/paper-reading/ai-agent/deepcode-open-agentic-coding)
