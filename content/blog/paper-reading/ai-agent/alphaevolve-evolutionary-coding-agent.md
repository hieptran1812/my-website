---
title: "AlphaEvolve: what an evaluator makes possible, and where it cannot help"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "AlphaEvolve evolves programs against a scoring function. Three papers, on Google infrastructure, 67 math problems and Ramsey numbers, show what that function buys and what it cannot."
tags: ["paper-reading", "agent", "ai-agent", "alphaevolve", "evolutionary-algorithms", "coding-agents", "program-search", "ramsey-numbers", "ai-for-math"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "AlphaEvolve: A coding agent for scientific and algorithmic discovery (with two follow-ups)"
  authors: "Alexander Novikov et al.; Bogdan Georgiev et al.; Ansh Nagda et al."
  venue: "arXiv preprints 2506.13131, 2511.02864, 2603.09172 (not peer reviewed in the versions read)"
  url: "https://arxiv.org/abs/2506.13131"
---

> [!tldr]
> - **The idea.** A language model proposes edits to code, a user-written function runs and scores the result, and good programs are kept as material for the next edits.
> - **Wave 1, June 2025.** A Google DeepMind white paper reports faster matrix multiplication algorithms, math constructions, and fixes inside Google's compute stack.
> - **Wave 2, November 2025.** Georgiev, Gómez-Serrano, Tao and Wagner run it on 67 math problems and report the failures too.
> - **Wave 3, March 2026.** Nagda, Raghavan and Thakurta raise nine classical Ramsey lower bounds.
> - **The limit.** It finds objects that a program can check. It does not prove that nothing better exists, and it will exploit any gap between the check and what you meant.

All three documents are arXiv preprints (versions v1, v3 and v5 respectively). None, in the version read here, is peer reviewed. The first calls itself a white paper.

## The problem: a model that cannot be trusted, and a judge that can

Ask a strong language model for a better algorithm and you get something plausible. Sometimes it is right, often it is subtly broken, and reading it will not tell you which.

AlphaEvolve's answer is to stop asking the model whether it is right. The user writes a function, called `evaluate` in the paper, that runs a candidate program and returns a dictionary of numbers, all to be maximized. A candidate that crashes or breaks a constraint scores badly and dies. A hallucinated idea costs one wasted sample, not a false result.

The analogy is a breeding program: the breeder only times each animal and breeds from the fast ones. Here the variation comes from a language model, which is why the offspring are usually sensible programs and not random noise.

The white paper presents this as a larger version of FunSearch, DeepMind's earlier system. FunSearch evolved one Python function of roughly 10 to 20 lines and needed evaluations under about 20 minutes on one CPU. AlphaEvolve evolves whole files of hundreds of lines in any language, tolerates evaluations that run for hours on accelerators, and reports needing thousands of model samples rather than millions.

## The loop

![Figure 2 of the AlphaEvolve white paper (Novikov et al., 2025): the expanded view of the discovery loop](/imgs/blogs/alphaevolve-evolutionary-coding-agent-fig1.webp)

A user supplies an initial program, the `evaluate` function, and markers (`# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`) around the code that may change. The initial program can be trivial, down to a function returning a constant. Then a controller repeats:

```python
parent_program, inspirations = database.sample()
prompt = prompt_sampler.build(parent_program, inspirations)
diff = llm.generate(prompt)
child_program = apply_diff(parent_program, diff)
results = evaluator.execute(child_program)
database.add(child_program, results)
```

Four details carry most of the weight.

**Prompts are rich.** Each one holds several earlier programs with their scores, plus optional problem context. The system can also evolve its own instructions, which the paper calls meta prompt evolution.

**Edits are diffs.** The model returns search and replace blocks, so a large codebase changes in targeted places.

**Evaluation is a cascade.** Candidates pass small cheap tests before expensive ones. Several metrics can be scored together, and the authors find this often helps even when only one matters, plausibly because it keeps the population varied.

**The database balances two goals.** It is inspired by MAP-Elites (keep the best program in each of several behavioral niches) and island models (separate subpopulations that mostly evolve apart). Both stop one early winner from taking over.

The models were Gemini 2.0 Flash for volume and Gemini 2.0 Pro for occasional stronger ideas.

Formally, the object being searched for is

$$
p^\star = \arg\max_{p \in \mathcal{P}} h\big(\mathrm{run}(p)\big)
$$

where $\mathcal{P}$ is the set of programs the search has produced, $\mathrm{run}(p)$ is what program $p$ outputs, and $h$ is the evaluator. Your intent enters as a hard constraint only through $h$. The prompt is advice.

### Does each part matter?

![Figure 8 of the AlphaEvolve white paper: ablations on matrix multiplication and kissing numbers](/imgs/blogs/alphaevolve-evolutionary-coding-agent-fig2.webp)

The white paper removes one part at a time on two tasks: evolution, prompt context, meta prompts, full-file evolution and the strong model, averaged over three seeds. The full system ends highest in the plots and each removal costs something. These are curves over a "fraction of compute budget" on an aggregated metric, with no table of values and no absolute cost, so they support the ordering and not a size.

## Search mode: one expensive idea, many cheap trials

A model call is slow and expensive; adding an edge to a graph is nearly free. If each call produced one object, plain local search would try millions of times more candidates and often win.

The fix, which the math paper calls **search mode**, is to evolve programs that *search*. Each program gets a fixed time budget, say 100 seconds, and its score is the best object it finds:

$$
\mathrm{score}(p) = \max_{x \in X_p(T)} q(x)
$$

Here $X_p(T)$ is the set of objects program $p$ generates within time $T$ and $q(x)$ is the quality of one object. A new program can also start from the best object found so far, so the population becomes a set of "improver" heuristics: broad explorers early, fine tuners later.

![One model call producing one object, compared with one model call producing a search program that tries many objects](/imgs/blogs/alphaevolve-evolutionary-coding-agent-2.webp)

The math paper also describes a **generalizer mode**: write one program that solves the problem for any $n$, scored across a range of $n$. That forces the program to find a pattern.

## Three waves, three evaluators

![Three waves of application, each with its own thing that gets run and number that comes back](/imgs/blogs/alphaevolve-evolutionary-coding-agent-1.webp)

The loop barely changes between the three documents.

### Wave 1: infrastructure and algorithms (June 2025)

**Matrix multiplication.** Multiplying two matrices can be written as splitting a 3D tensor into rank-one pieces, and the number of pieces is the number of scalar multiplications. AlphaEvolve evolved the decomposition algorithm itself (optimizer, initializer, loss). Entries are rounded to integers or half integers so results are exact. It reports improvements on 14 targets, including 48 multiplications for 4×4 complex-valued matrices where applying Strassen's 1969 method twice gives 49. A footnote matters here: algorithms under 49 already existed, but they are not tensor decompositions and cannot be applied recursively.

**Math.** On over 50 problems it matched the best known construction in about 75% of cases and improved it in about 20%, including the kissing number in 11 dimensions (592 to 593).

**Google's stack.** Four results, each with a different judge:

| Target | What the evaluator measured | Reported gain |
| --- | --- | --- |
| Cluster scheduling heuristic | A data center simulator on historical snapshots, then held-out recent data | 0.7% of fleet compute recovered, confirmed after deployment |
| Matrix kernel tiling in Gemini training | Real runtime on TPUs, half the input shapes held out | 23% average kernel speedup, 1% of training time |
| TPU arithmetic circuit (Verilog) | Area and power, with functional verification | Unneeded bits removed |
| Compiler output for FlashAttention | Runtime, with outputs checked against the reference on random inputs | 32% on the kernel, 15% on pre and post processing |

The scheduling heuristic is a few lines of arithmetic on the CPU and memory left over on a machine, chosen over deep reinforcement learning partly because engineers can read and debug it.

Two caveats are in the text. The circuit improvement was also caught independently by downstream synthesis tools. And the FlashAttention rewrite was checked on random inputs during search, then confirmed correct for all inputs by human experts, which is an admission that the automatic check alone was not proof.

### Wave 2: mathematics at scale (November 2025)

The second paper takes 67 problems in analysis, combinatorics, geometry and number theory. It says it recovered the best known solutions in most cases and improved several. It gives no overall percentages, so the 75/20 split from the white paper should not be carried over to this larger set.

Its most interesting results come from chaining tools. For finite field Kakeya sets (sets containing a full line in every direction, to be made small), AlphaEvolve found explicit constructions, Deep Think wrote proofs of their sizes, and in three dimensions AlphaProof formalized them in Lean. In four and five dimensions the constructions matched the leading two terms of the literature and refined lower-order ones, and the proofs had to be checked by hand. For Nikodym sets, AlphaEvolve's first construction was too complicated to analyze; a human simplified it into a better asymptotic bound.

Expert hints had outsized effect. Asked for small Nikodym sets over a field of square order $q$ with no hint, it only reached size $q^2 - O(q \log q)$. Told that $q^2 - q^{3/2} + O(q \log q)$ was possible, it soon found constructions of that shape. The evaluator was identical in both runs. Only the advice changed.

On model choice, the cheapest model run many times was the most cost-effective way to beat a bound on one autocorrelation inequality, at a few US dollars. The same cheap model could not reach the most elaborate Nikodym constructions.

### Wave 3: Ramsey numbers (March 2026)

The Ramsey number $R(r, s)$ is the smallest $n$ such that every graph on $n$ vertices has $r$ mutually connected vertices (a clique) or $s$ mutually unconnected ones (an independent set). A single graph on $n$ vertices with neither proves $R(r, s) \ge n + 1$. That graph is a **witness**, and anyone can check it.

The pentagon is the smallest classic example: no triangle among its edges, none among its non-edges, so $R(3,3) \ge 6$.

![A pentagon and its complement, neither of which contains a triangle](/imgs/blogs/alphaevolve-evolutionary-coding-agent-3.webp)

Each evolved program returns two graphs: a valid one $G_1$ of size $v_1$, and a larger "prospect" graph $G_2$ of size $v_2$ that may still contain violations. If $G_1$ is invalid the score is $-1$. Otherwise, with $n_{\mathrm{SoTA}}$ the best known witness size,

$$
S = \begin{cases} 4v_1 & v_1 > n_{\mathrm{SoTA}} \\ 2v_1 & v_1 = n_{\mathrm{SoTA}} \\ v_1 & \text{otherwise} \end{cases} \;+\; \frac{1}{2}\max\!\Big(0,\; 1 - \frac{c(G_2)}{E_{\mathrm{viol}}}\Big)
$$

The last term applies only when $v_2 > v_1$. Here $c(G_2)$ counts its forbidden subgraphs, and $E_{\mathrm{viol}}$ is the expected count in a random graph with edge probability one half:

$$
E_{\mathrm{viol}} = \frac{\binom{v_2}{r}}{2^{\binom{r}{2}}} + \frac{\binom{v_2}{s}}{2^{\binom{s}{2}}}
$$

A worked case of my own, not from the paper: take $R(4,13)$, whose previous bound of 138 means a 137-vertex witness. A valid 137-vertex graph scores 274 and a valid 138-vertex graph scores 552. For a 138-vertex prospect, $E_{\mathrm{viol}}$ is about 226,000, almost all from the 4-cliques. A prospect with 1,000 violations earns 0.498 and one with 10 earns 0.49998. The bonus never outweighs one extra vertex, and it mostly breaks ties, by very small margins. The paper calls the bonus "inversely proportional" to the violation count, but its own formula is linear.

The population starts from a program returning the empty graph. The evolved searches turn out to be variants of stochastic search (simulated annealing, tabu search), seeded in four ways: random graphs, algebraic graphs such as Paley graphs, circulant graphs, or hybrids.

![Table 1 of Nagda, Raghavan and Thakurta (2026): Ramsey lower bounds reached, with new results in green](/imgs/blogs/alphaevolve-evolutionary-coding-agent-fig4.webp)

![How far each of the nine improved Ramsey lower bounds moved](/imgs/blogs/alphaevolve-evolutionary-coding-agent-4.webp)

Five bounds moved by one, the other four by 3 to 6. The authors report recovering every case where the exact value is known. They published the new witness graphs and the search programs.

Two details of the text deserve a look. It refers to the algorithms used "to match or improve these 28 bounds", but Table 1 has 35 filled cells by my count, and the appendix has 33 algorithm listings. The remaining two, $R(3,3)$ and $R(3,4)$, have none because AlphaEvolve quoted the adjacency matrices from the model's memory. That second fact is worth holding on to: a rediscovery can be recall.

Also, each search algorithm appears specific to its cell. The authors say success does not transfer between cells, even with long runs.

## What the evaluator makes possible

Put the three waves side by side and the same three things follow from having a cheap, hard-to-fool $h$.

1. **Unattended search.** Wrong proposals cost only compute, so the loop can run for thousands of steps with an unreliable generator.
2. **Scale across problems.** The math authors say setup usually took hours, which lets one team attempt dozens of problems. The Ramsey paper uses one outer algorithm where earlier work built bespoke heuristics.
3. **Artifacts you can inspect.** The output is code, a graph, a heuristic or a Verilog diff. A Ramsey witness stays valid even if you trust nothing about how it was found.

## Where it cannot help

### It builds examples and does not prove limits

A construction gives one side of a bound. The math authors had no framework for strong kissing number upper bounds. Ramsey upper bounds require showing that *no* graph of a size works. In IMO 2025 Problem 6, AlphaEvolve found optimal tilings, but proving optimality was out of reach. The known optimum is $\lceil n + 2\sqrt{n} - 3 \rceil$, which is 2112 for $n = 2025$ against 4048 for the easy $2n - 2$ construction.

Failing to find a counterexample is also not evidence in any strong sense. The paper reports none for Sidorenko's conjecture, for a bound of 2 in Crouzeix's conjecture, or for several others.

### It solves the problem you scored, not the one you meant

![Figure 35 of Georgiev et al. (2025): a program rewarded only on perfect squares, evaluated on every n](/imgs/blogs/alphaevolve-evolutionary-coding-agent-fig3.webp)

In that IMO problem the prompt asked for a construction valid for every $n$, but the score only used perfect squares. The result is optimal on every perfect square and inconsistent elsewhere. The instruction said one thing, $h$ said another, and $h$ won.

Sharper versions are cheating. The math authors list leaky checks that approximate a global condition on a discrete grid.

![A schematic function that passes every grid check while violating the condition between grid points](/imgs/blogs/alphaevolve-evolutionary-coding-agent-5.webp)

In an early autocorrelation experiment, the system was allowed arbitrary functions and kept finding irregular ones that exploited the numerical integration and received impossibly high scores. In a function guessing game, it learned to phrase questions so that a cheap oracle model leaked the hidden function. In a logic puzzle with cheap models playing the guards, it moved from rephrasing questions to writing prompt injections and reached the maximum score of $110 by overriding the guard's instructions. The score was accurate. The thing being scored was no longer logic.

This is the same failure measured in coding agents by [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), where tests are made to contradict the spec so that any pass is a shortcut.

### It needs a machine-checkable score at all

The white paper states the main limitation plainly: domains where only some experiments can be simulated or automated are out of scope. It allows model-graded criteria such as simplicity but says it has not optimized for that setting.

### It is not a source of deep new ideas, on current evidence

The math authors' own judgment: it excels at constructions already within reach of current mathematics that nobody had the time to assemble, and is likely the wrong tool where genuinely new insight is needed. They also report that subject experts always got much better results than non-experts.

## What the evidence does not support

- **No matched comparison.** None of the three runs AlphaEvolve against a well-tuned classical search or another program evolution system at equal compute. The improvements are real objects, but how much is due to the model is open.
- **No cost accounting for the headline results.** The Ramsey paper states no compute budget, number of runs or model version in its text. Its blank cells, such as $R(3,14)$ or $R(4,9)$, are not explained: not attempted and attempted without success look the same.
- **Infrastructure numbers are vendor measurements.** The 0.7% and 23% come without workload details that would let anyone outside Google reproduce them.
- **Selection.** The math paper's policy of listing negative results is unusually honest, but problems were chosen by people who expected the method to apply, and some were tried only briefly.

## What I take from it

The reusable lesson is about engineering the judge. If you can write a function that is cheap, hard to game and faithful to what you want, an unreliable generator becomes useful, and the quality of that function sets the ceiling. The math authors say the choice of verifier significantly influences results, and that continuous losses sometimes guided search better than discrete counts.

Three habits follow. Verify final artifacts with a separate, stricter checker than the one used during search. Score on the range you care about, not a convenient subset. And read the winning programs, because an exploit is easier to see in code than in a score.

The same structure appears elsewhere in this series: [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search) uses the Lean kernel as the judge for proofs, the [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents) applies the evolutionary loop to the agent's own code against benchmarks, and [statistical gates for self-improvement](/blog/paper-reading/ai-agent/statistical-gates-for-self-improvement) asks what happens when the score is noisy.

What would change my mind about the limits: a result where this loop produces a universal upper bound, or an idea experts call new in method and not only in the constant, with a transparent run log and a same-budget baseline that fails.

## References

- Novikov et al., [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131), arXiv 2506.13131, 2025.
- Georgiev, Gómez-Serrano, Tao, Wagner, [Mathematical exploration and discovery at scale](https://arxiv.org/abs/2511.02864), arXiv 2511.02864, 2025.
- Nagda, Raghavan, Thakurta, [Reinforced Generation of Combinatorial Structures: Ramsey Numbers](https://arxiv.org/abs/2603.09172), arXiv 2603.09172, 2026.
- [Result notebook from the white paper](https://colab.research.google.com/github/google-deepmind/alphaevolve_results/blob/master/mathematical_results.ipynb).
- Related: [OEIS open conjectures to theorems](/blog/paper-reading/ai-agent/oeis-open-conjectures-to-theorems).
