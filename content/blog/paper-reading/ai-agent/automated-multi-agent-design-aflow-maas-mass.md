---
title: "Automated multi-agent design: what AFlow, MaAS and Mass actually search, and which part pays"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "Three peer-reviewed methods that search for agent workflows, read side by side: the search spaces, the math, and what their own ablations say about prompts versus topology."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "agentic-workflows", "prompt-optimization", "architecture-search", "evaluation", "monte-carlo-tree-search"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "AFlow: Automating Agentic Workflow Generation; Multi-agent Architecture Search via Agentic Supernet; Multi-Agent Design: Optimizing Agents with Better Prompts and Topologies"
  authors: "Jiayi Zhang et al.; Guibin Zhang et al.; Han Zhou et al."
  venue: "ICLR 2025; ICML 2025; ICLR 2026"
  url: "https://arxiv.org/abs/2502.02533"
---

> [!tldr]
> - **The question.** Can software design a multi-agent system better than a person can, and if so, which part of the design is doing the work?
> - **The three answers.** AFlow (ICLR 2025) searches for one program with tree search. MaAS (ICML 2025) learns a probability distribution over architectures and samples one per query. Mass (ICLR 2026) optimizes prompts, then topology, then prompts again.
> - **What the evidence favours.** Prompt quality is a large share of the gain, and the winning shapes are often plain: several independent solvers plus a vote, sometimes with a code check.
> - **Where it is thin.** Small test splits, no error bars in two papers' main tables, and no ablation in MaAS for its headline feature, the per-query choice.

Should your agent team have a critic? Three solvers or nine? Is the problem the wiring or the prompts? Automated design methods answer by searching against a validation set.

This post reads three peer-reviewed conference papers together (ICLR 2025, ICML 2025, ICLR 2026, the last as printed on the PDF). They test on overlapping benchmarks, sometimes on each other, so we can check them against one another.

![Three panels: AFlow's tree of mini workflows ending in one program, MaAS's four-layer grid where an easy query exits at layer 2 and a hard one runs all four, and Mass's three tuning stages ending in one system](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-1.webp)

The key difference is what each method hands you: one program, a distribution, or one system with twice-tuned prompts.

## 1. The shared problem

All three treat a **workflow** as a set of LLM calls plus the control flow that connects them. Given a task with a scoring function, find the workflow that scores highest:

$$W^{*} = \arg\max_{W \in \mathcal{S}} G(W, T)$$

Here $T$ is the task (a dataset of questions with answers), $\mathcal{S}$ is the set of workflows the method is allowed to build, $G(W,T)$ is the score of workflow $W$ on $T$, and $W^{*}$ is the winner.

A workflow has two knobs: **prompts** (what each agent is told) and **topology** (who reads whose output). A larger $\mathcal{S}$ holds better designs but costs more to explore, since every evaluation is a batch of paid API calls.

## 2. AFlow: tree search over whole programs

### What it searches

AFlow represents a workflow as Python code. Nodes are LLM calls with a model, prompt, temperature and output format. In practice the model, temperature and format are fixed, so the search covers **prompts and code structure**. It also gets ready-made operators: Generate, Format, Review and Revise, Ensemble, Test, Programmer, and a Custom fallback.

### The mechanism

The search is a variant of **Monte Carlo tree search** (MCTS), which grows a tree of options and spends more on promising branches. Each tree node is a *complete workflow*. One iteration does four things:

1. **Select** a parent workflow from the best few found so far, plus the blank template.
2. **Expand** it: an optimizer LLM (Claude 3.5 Sonnet) reads the parent's code and its history of past edits, then writes a modified child.
3. **Evaluate** the child five times on the validation set.
4. **Back-propagate**: record the edit and whether it helped.

The history in step 2 is the real idea: the optimizer sees which edits helped and which hurt, so it does not repeat failures.

![AFlow Figure 6: a search tree over GSM8K rounds, with the best path's scores rising from 0.8591 to 0.9352 and a modification note on each step (Zhang et al., ICLR 2025)](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-fig1.webp)

Here the validation score on the highlighted path climbs from 0.8591 to 0.9352. The best workflow is not exotic: five independent solutions, an ensemble step that picks one, then a Programmer operator that checks the answer by running code.

### The selection math, with numbers

AFlow picks a parent with a mix of uniform and score-weighted probability:

$$P_{\text{mixed}}(i) = \lambda \cdot \frac{1}{n} + (1-\lambda)\cdot \frac{\exp\big(\alpha (s_i - s_{\max})\big)}{\sum_{j=1}^{n}\exp\big(\alpha (s_j - s_{\max})\big)}$$

where $n$ is the number of candidate workflows, $s_i$ is the score of candidate $i$, $s_{\max}$ is the best score, $\alpha$ sets how strongly score matters, and $\lambda$ is the share given to pure exploration.

The main text sets $\alpha = 0.4$ and $\lambda = 0.2$. Algorithm 1 in the appendix says the opposite: $\lambda = 0.4$ and $\alpha = 0.2$. Both cannot describe the same run.

A second ambiguity matters more. The formula's behaviour depends on whether a score is written as 0.9352 or 93.52. Take three scores from the figure, 0.8591, 0.8872 and 0.9352, with the main-text constants. This is my arithmetic, not the paper's: written as fractions, the selection probabilities are 0.330, 0.333 and 0.338; as percentages they are 0.099, 0.165 and 0.737.

![Bar chart of AFlow pick probabilities for three workflows: 0.330, 0.333, 0.338 with scores as fractions, and 0.099, 0.165, 0.737 with scores as percentages](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-2.webp)

With fractions, selection among the top candidates is nearly a coin toss, so the intelligence sits in the top-few filter and the edit history. The appendix logs scores as fractions, but I could not determine what the code feeds the formula. Check this if you reimplement it.

### What the results say

Table 1 runs every method on GPT-4o-mini across six benchmarks (HotpotQA, DROP, HumanEval, MBPP, GSM8K, MATH). AFlow averages 80.3, the best hand-designed baseline (self-consistency with five samples) averages 76.0, and ADAS, an earlier automated method, averages 67.2.

The abstract says "5.7% average improvement over state-of-the-art baselines". That is the relative gain of 80.3 over 76.0 (4.3 points), not a mean over all baselines.

The ablation is narrow: on GSM8K, AFlow without the operator library still reaches 93.1, against 93.5 with it and 92.8 for the best manual method in that column. It also reinvents an ensemble unaided.

A workflow found on GPT-4o-mini and executed with DeepSeek-V2.5 matches plain GPT-4o on the HumanEval test split (93.9 against 93.89) at USD 0.0291 against USD 0.6371. That is one benchmark and execution cost only; search cost is excluded.

## 3. MaAS: learn a distribution, sample per query

### What it searches

MaAS argues that one fixed system is wasteful, since easy questions do not need a debate. So it searches for a **supernet**, a stack of $L = 4$ layers where every layer offers the same menu of operators (plain input/output, chain-of-thought, debate, self-consistency, self-refine, ensemble, testing, ReAct, and an early exit). Each query gets its own path through the stack.

![MaAS Figure 2: queries of different difficulty enter a controller that samples a path through the agentic supernet, and environment feedback updates both the controller and the operators (Zhang et al., ICML 2025)](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-fig2.webp)

### The mechanism and the math

The goal is a conditional distribution, not a single graph:

$$\max_{P(G \mid q)} \; \mathbb{E}_{(q,a)\sim D,\; G \sim P(G\mid q)}\Big[\,U(G; q, a) - \lambda\, C(G; q)\,\Big]$$

where $q$ is a query with reference answer $a$ from dataset $D$, $G$ is a sampled agent graph, $U$ is how well it performed, $C$ is what it cost in tokens, and $\lambda$ trades one against the other.

A small **controller network** embeds the query (with a lightweight sentence encoder) and the operators chosen so far, and scores every operator for the next layer. Operators are switched on in descending score order until the running total passes a threshold of 0.3. A top score of 0.36 runs one operator; scores of 0.22 and 0.20 run two.

Two things are learned. The **probabilities** are updated from $K = 4$ sampled architectures per query, each weighted by its share of success minus its share of cost:

$$m_k = \frac{p(a\mid q, G_k)}{\sum_i p(a\mid q, G_i)} - \lambda\, \frac{C(G_k; q)}{\sum_i C(G_i; q)}$$

Here $G_k$ is the $k$-th sample and $p(a \mid q, G_k)$ is how likely it was to produce the right answer. The **operators themselves** (prompts, temperatures, internal structure) are rewritten from natural-language feedback, which the authors call a textual gradient.

A worked example with illustrative numbers: four samples, the first two correct, costs of 1, 3, 1 and 5 units, $\lambda = 0.01$ (the largest value the paper lists). The weights are 0.499, 0.497, -0.001 and -0.005. The cheap correct path and the expensive correct path differ by less than half a percent. Read literally, the cost term is faint. Yet the ablation shows removing it raises cost by about 37% on HumanEval, so either small pushes accumulate or the implementation scales cost differently. The text does not settle which.

### What the results say

On five math and code benchmarks with GPT-4o-mini, MaAS averages 83.59 against 82.25 for AFlow, the strongest baseline: a gain of 1.34 points. On MATH it wins by 0.54 points (51.82 against 51.28) on a test split of 486 problems. One standard error for a single accuracy near 50% on that many items is about 2.3 points, and the table has no error bars. A paired comparison could be tighter, but none is reported.

The summary sentences also do not match Table 1. The text says MaAS beats hand-designed systems by 3.90 to 6.40% and automated ones by 2.07 to 8.26%. Subtracting rows, DyLAN (listed as hand-designed) trails by 2.90 points and AFlow by 1.34, both below the stated ranges.

The cost results are stronger. On MATH, MaAS reports training for USD 3.38 against USD 22.50 for AFlow, and inference for USD 0.42 against USD 1.66. On GAIA, a tool-use benchmark, it averages 20.69 against 16.61 for the next best.

### The ablation that carries the paper, and the one that is missing

![Horizontal bars of MaAS MATH accuracy with a marked axis break: full 51.82, no early exit 51.53, no cost penalty 51.19, no textual-gradient updates 48.23, plus AFlow 51.28 and LLM-Debate 48.54 for reference](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-5.webp)

Removing the textual gradient drops MATH from 51.82 to 48.23 and HumanEval from 92.85 to 90.17. Without operator rewriting, MaAS sits **below** AFlow in the same paper (51.28 and 90.93) and below plain LLM-Debate on MATH (48.54). The supernet and controller, on their own, do not beat the baselines. The other two removals mostly raise cost.

What is missing: no run replaces the query-conditional controller with a single fixed distribution, or with random paths under the same rewritten operators. No row isolates the headline claim.

One possible confound: the base model is described as GPT-4o-mini for all baselines, but the appendix says the Ensemble operator uses three LLM agents "from different sources", and the LLM-Blender baseline uses Qwen-2.5-72B and Llama-3.1-70B alongside GPT-4o-mini. If the MaAS operator does the same, part of its gain could come from a stronger model. Table 7 shows Qwen alone scoring 63.80 on MATH against 46.29 for GPT-4o-mini. The paper does not name the operator's models.

## 4. Mass: prompts first, topology second, prompts again

### What it searches

Mass starts from an analysis, then builds the method around it. With Gemini 1.5 Pro on MATH, a single agent with an optimized prompt is more token-efficient than adding more agents with default prompts. And on HotpotQA, of the blocks tested, only debate improved on the optimized base agent (by about 3%). Its conclusion is to tune agents before wiring them, and to search only the wiring that shows a positive effect.

Its blocks are Aggregate (parallel solvers plus a vote), Reflect, Debate, Summarize and Execute.

![Mass Figure 3: block-level prompt optimization over five block types, then a workflow topology optimization loop, then workflow-level prompt optimization on the best topology (Zhou et al., ICLR 2026)](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-fig3.webp)

### The mechanism and the math

Stage 1 optimizes each block's prompts separately, using the MIPRO prompt optimizer to pick both instructions and worked examples. Then each block gets an **influence score**, its validation performance relative to the base agent, which becomes a probability of staying in the search space:

$$I_{a_i} = \frac{\mathcal{E}(a_i^{*})}{\mathcal{E}(a_0^{*})}, \qquad p_a = \text{Softmax}(I_a, t)$$

where $a_0^{*}$ is the optimized single agent, $a_i^{*}$ the optimized block $i$, $\mathcal{E}$ the validation score, and $t = 0.05$ a temperature that sharpens the differences. Stage 2 draws $u$ uniformly from 0 to 1, keeps block $i$ only if $u < p_{a_i}$, samples sizes within a budget of agents, and evaluates 10 topologies. Stage 3 jointly re-optimizes all prompts in the winner.

With illustrative influences of 1.03 for debate, 1.00 for aggregate and reflect, and 0.98 for summarize, the softmax gives 0.41, 0.22, 0.22 and 0.15. A 3% edge becomes nearly double the keep probability.

One oddity. Softmax probabilities sum to one, so if each block is drawn independently as written, a sampled topology keeps **one** block on average. The chance of keeping all four is then at most about 0.4% per draw. Yet the reported LiveCodeBench system uses all four of its dimensions. The released code may differ from the text; I could not resolve it from the paper.

### What the winners look like

Mass's appendix holds the most useful table in the three papers. On MATH the final system is nine parallel solvers and an aggregator, with no reflection and no debate. On DROP it is five. The code tasks mix reflection and code execution. Multi-hop tasks keep debate.

So on the reasoning tasks, the searched answer is self-consistency with better prompts. The gap to the default-prompt version is large: on MATH, self-consistency with nine samples scores 77.33 and Mass scores 84.67; on DROP, 74.06 against 90.52.

### Where the gain comes from

![Five rising bars of Mass average accuracy: 63.5 base agent, 68.0 optimized prompt, 74.2 best tuned block, 77.3 topology search, 78.8 joint prompt tuning](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-4.webp)

These eight-task Gemini 1.5 Pro averages are recomputed from the per-task rows of Table 6. The table's own average column disagrees with its rows: it prints 74.56, 77.55 and 78.40 for the last three stages, while the rows average 74.15, 77.34 and 78.79. The last matches Table 1's 78.8.

The steps are +4.5 from optimizing the single agent, +6.2 from the best tuned block, +3.1 from topology search and +1.5 from joint tuning. The second step picks a block *and* tunes it, so there is no clean prompts-versus-topology split. It does show that searching arrangements, after blocks are tuned, is worth about three points.

With test sets of 100 to 200 items, one or two points is one to four questions, and the reported deviations are across evaluation runs, not across sampled questions.

## 5. Reading the three against each other

MaAS and Mass both report AFlow as a baseline. MaAS runs it on GPT-4o-mini, the executor AFlow used, so the numbers can be set side by side.

![Paired bars of AFlow on GPT-4o-mini as reported by the AFlow paper and the MaAS paper: GSM8K 93.5 and 91.16, MATH 56.2 and 51.28, MBPP 83.4 and 81.67, HumanEval 94.7 and 90.93](/imgs/blogs/automated-multi-agent-design-aflow-maas-mass-3.webp)

| AFlow on GPT-4o-mini | AFlow paper | MaAS paper | Gap |
|---|---|---|---|
| GSM8K | 93.5 | 91.16 | 2.3 |
| MATH | 56.2 | 51.28 | 4.9 |
| MBPP | 83.4 | 81.67 | 1.7 |
| HumanEval | 94.7 | 90.93 | 3.8 |

Neither paper need be wrong: splits and search randomness differ. The point is scale: one method on one model moves by 1.7 to 4.9 points between papers, while MaAS's margin over AFlow on these four is 0.5 to 1.9.

Mass's AFlow row differs. The authors say AFlow's meta-prompt only works with Claude as optimizer, so they ran Gemini as executor, mark the row as reference only, and lose some cells to timeouts. AFlow* still beats Mass on 2WikiMQA (76.51 against 73.34).

On evaluation data, AFlow searches on a 20% split chosen for high score variance and tests on 80%, MaAS trains on 20% and tests on 80%, and Mass subsamples both. For code tasks, Mass and AFlow feed the executor the public test cases of HumanEval and MBPP, which a production task may not offer.

## 6. Critique

**Strong.** All publish enough to check the arithmetic. AFlow's edit history is simple and reusable, MaAS treats cost as an objective, and Mass asks which knob matters and reports how plain the winners are.

**Weak.** None reports uncertainty over test items. MaAS's headline mechanism has no ablation. Mass compares against debate and self-refine with default prompts, so part of its margin is "optimized versus unoptimized". In its Claude appendix table, debate scores 0.00 on MBPP, which reads like a broken harness. And every benchmark here has an exact scoring function; nothing shows these searches work when the judge is another LLM.

**The missing experiment.** Compare each searched system with a prompt-optimized agent plus self-consistency and a code check, at the *same token budget*, on a large held-out split with paired intervals. The same budget problem shows up in [single agent or multi-agent at equal budget](/blog/paper-reading/ai-agent/equal-budget-single-vs-multi-agent) and in [the matched-budget re-tests of self-improvement](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).

**What would change my mind.** A searched topology beating prompt-optimized self-consistency by more than the run-to-run spread, at equal tokens, on a few thousand items of a task that is not solved by voting. Then topology search would be a default step, not a late refinement.

## 7. What to do with this on Monday

This order follows the evidence, not any one paper.

1. **Write the scoring function and hold out a test set** the search never touches.
2. **Optimize one agent's prompt**, including worked examples.
3. **Add independent samples and a vote**, the shape the searches keep finding on reasoning tasks ([debate or vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting)).
4. **Add an external check** where one exists: run the code, validate the schema.
5. **Only then search.** Tree search gives one auditable program. MaAS fits mixed easy and hard traffic, once per-query routing beats a fixed design on your data. Mass staging fits untuned prompts.

## References

- Jiayi Zhang et al., "AFlow: Automating Agentic Workflow Generation", ICLR 2025. [Proceedings page](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5492ecbce4439401798dcd2c90be94cd-Abstract-Conference.html). Code: [FoundationAgents/AFlow](https://github.com/FoundationAgents/AFlow).
- Guibin Zhang et al., "Multi-agent Architecture Search via Agentic Supernet", ICML 2025, PMLR 267. [PMLR page](https://proceedings.mlr.press/v267/zhang25bi.html). Code: [bingreeky/MaAS](https://github.com/bingreeky/MaAS).
- Han Zhou et al., "Multi-Agent Design: Optimizing Agents with Better Prompts and Topologies", ICLR 2026. [arXiv:2502.02533](https://arxiv.org/abs/2502.02533).
- Related: [towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems).
