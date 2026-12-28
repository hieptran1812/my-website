---
title: "RepoAudit: a code-auditing agent that reads one function at a time and doubts itself"
date: "2026-12-28"
description: "How RepoAudit walks a repository on demand, keeps a memory of data-flow facts, filters its own reports with two validators, and what its precision figures do and do not show."
tags: ["paper-reading", "agent", "code-auditing", "static-analysis", "llm-agent", "program-analysis", "software-security", "agent-memory", "repoaudit"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "RepoAudit: An Autonomous LLM-Agent for Repository-Level Code Auditing"
  authors: "Jinyao Guo, Chengpeng Wang, Xiangzhe Xu, Zian Su, Xiangyu Zhang"
  venue: "ICML 2025 (PMLR 267)"
  url: "https://proceedings.mlr.press/v267/guo25n.html"
---

> [!tldr]
> - **The claim.** An LLM agent can audit large C and C++ repositories for memory bugs without compiling them, if it follows values function by function instead of reading everything.
> - **The design.** A parser picks starting points, an explorer asks the model about one function at a time and records facts in memory, and a validator rejects reports whose order or branch conditions do not hold.
> - **The headline.** 40 true positives and 11 false positives on 15 projects (78.43% precision), at 0.44 hours and USD 2.54 per project on average, with Claude 3.5 Sonnet.
> - **The most useful result.** Switching the validators off leaves true positives at 40 and raises false positives from 11 to 38.
> - **Where to be careful.** "Recall" covers only previously known bugs, and two of the printed precision figures do not match the paper's own table rows.

A bug such as a null pointer dereference is rarely visible in one place. The null is created in one function, returned through another, and dereferenced in a third. A reviewer who reads files top to bottom will not see it, and a model handed the whole repository cannot hold it.

RepoAudit, from a group at Purdue, is a defensive tool built around that observation. It asks small questions about single functions and lets ordinary code decide which function to ask about next. That division of labour carries over to agents that have nothing to do with bugs.

## The problem: paths through a very large graph

Three terms are enough to follow the paper.

- A **data-flow fact** says that one value may affect another. The paper writes it as $u@s_a \hookrightarrow v@s_b$: the value of variable $u$ at statement $s_a$ may affect variable $v$ at statement $s_b$ along some execution path.
- A **program path** is a sequence of statements in execution order. It is **feasible** if some input satisfies every branch condition along it.
- A **source** is where a suspicious value is born (a `NULL` literal). A **sink** is where it does harm (a dereference).

A bug report is then a chain of facts from a source to a sink along a feasible path:

$$
\text{source} \hookrightarrow x_1 \hookrightarrow x_2 \hookrightarrow \cdots \hookrightarrow \text{sink}
$$

Each $x_i$ is a program value at a statement. Every link must hold, and all the links must be able to hold in the same execution.

The running example is a real bug in `sofa-pbrpc`, simplified. A function `field2json` sets `json = NULL`, fills it only when the field is repeated, and under some conditions returns it. Its caller `parse_msg` dereferences the result.

![Figure 1 from Guo et al. (2025): a null value created in field2json is returned to parse_msg and dereferenced there](/imgs/blogs/repoaudit-llm-agent-for-repository-level-code-auditing-fig1.webp)

The scale is what makes this hard. The paper reports 1,508 nodes and 6,196 edges in this project's call graph, and 160,875 nodes and 360,096 edges in its data dependence graph. The number of paths through a function also grows exponentially with its branches, the usual "path explosion" of program analysis.

The authors tried the obvious shortcut first: give Claude 3.5 Sonnet all five relevant functions and ask for the bug. It reported that almost all dereferenced pointers were null, even with few-shot examples.

They then probed what the model does well inside one function: cutting it down to the statements that matter for a value, saying what a pointer may point to under which condition, and noticing that two branch conditions conflict. RepoAudit is an attempt to use only those three abilities and to give everything else to ordinary software.

## The architecture: three parts and a memory

![Figure 3 from Guo et al. (2025): the initiator, explorer and validator, sharing a parser, an LLM and a memory](/imgs/blogs/repoaudit-llm-agent-for-repository-level-code-auditing-fig2.webp)

The paper calls this an agent, and it is worth being precise about which decisions the model makes.

| Component | What it does | Who does the work |
| --- | --- | --- |
| Initiator | Finds source values | `tree-sitter` pattern matchers |
| Explorer: analyze | Data-flow facts per path in one function | LLM |
| Explorer: select | Which function comes next | Call graph plus escaping values |
| Memory | Stores facts, doubles as a cache | Data structure |
| Validator: order | Rejects facts that run backwards | Parser-based check |
| Validator: feasibility | Rejects contradictory cross-function paths | LLM |

This is a long way from a free-form tool-calling loop. The model never picks a tool, writes a search query or decides when to stop. Control flow is fixed in code, and the model is a reader that answers narrow questions.

## On-demand exploration

**The problem it solves.** Summarizing every function in a repository before looking for bugs spends most of the budget on code that no suspicious value ever reaches.

**The intuition.** Follow the value, the way you would trace a suspicious parcel. You open the next room only when the parcel goes through that door.

**The mechanism.** For each source, the explorer runs one round. It asks the model about the function holding the source, using a three-step prompt: identify aliased pointers, extract the statements that move the value (calls, returns, assignments), then collect the feasible paths that cover those statements and list the facts on each. If the value escapes the function, for example through a return value, a parameter or a global, the explorer consults the call graph and analyzes the function it escapes into. If it does not escape, the walk stops there.

![Three frames of on-demand exploration: the source in field2json, the escape to parse_msg, and the dereference that yields a report, while other functions stay unread](/imgs/blogs/repoaudit-llm-agent-for-repository-level-code-auditing-2.webp)

**The memory.** Results go into a map $M$ keyed by a function and a starting value:

$$
M(f, v@s) = \{(p_1, F_1), (p_2, F_2), \ldots, (p_n, F_n)\}
$$

Here $f$ is a function, $v@s$ is value $v$ at statement $s$, each $p_i$ is a feasible path through $f$, and $F_i$ is the set of facts that hold on it. Before analyzing a pair $(f, v@s)$, the explorer checks whether the key exists.

**A worked example.** For the `NULL` at line 4 of `field2json`, the paper's entry has three paths:

$$
M(\texttt{field2json}, \texttt{NULL}@s_4) = \begin{cases} p_1: \{\texttt{NULL}@s_4 \hookrightarrow \texttt{json}@s_4,\ \texttt{json}@s_4 \hookrightarrow \texttt{json}@s_{14}\} \\ p_2: \{\texttt{NULL}@s_4 \hookrightarrow \texttt{json}@s_4\} \\ p_3: \{\texttt{NULL}@s_4 \hookrightarrow \texttt{json}@s_4\} \end{cases}
$$

Only $p_1$ carries the null out, through `return json` at line 14. That single fact is why `parse_msg` gets analyzed next. There, the return value lands in `field_json` at line 7 and is dereferenced at line 8, and the four facts concatenate into a report.

![The three feasible paths through field2json shown as visited line cells, with only the first one returning the null](/imgs/blogs/repoaudit-llm-agent-for-repository-level-code-auditing-1.webp)

One detail in the paper's illustration does not add up. The second path, $p_2$, skips line 6 and ends at line 15. Skipping line 6 means `repeated` is false, which makes the test at line 13 true, so line 15 cannot be reached. The paper also says the model's contradiction rules out paths covering both lines 6 and 14, yet its third path covers both. None of this changes the bug, which lives on $p_1$, but it shows that the path lists are model judgments, not proofs.

**When it breaks.** Exploration stops at a calling depth of $K = 4$ functions, so longer chains are missed by construction. Cost also scales with the number of sources, since each one starts its own round.

**What the cache is worth.** The no-cache variant needed on average 3.55 times as many prompts, 3.48 times the money and 3.75 times the time, over 14 projects. The fifteenth, `icu`, did not finish within 72 hours and passed 20,000 prompting rounds, against 662 with caching. In that project, parsing functions were served from cache 623 times. Pooled rather than averaged per project, the 14 finished ones go from 848 prompts to 2,929, a factor of 3.45.

## The validator

**The problem it solves.** A function-level answer can be wrong in ways that are cheap to catch: facts that run against execution order, and chains whose pieces can never happen together.

**The intuition.** The explorer proposes, and a separate check tries to refute. A refutation is a much narrower question than a search.

### Check one: execution order

If the model claims $u@s_1 \hookrightarrow v@s_2$ on path $p$, then $s_2$ cannot come before $s_1$ on $p$. In my notation, with $\text{pos}_p(s)$ the position of statement $s$ on path $p$:

$$
\text{keep } (u@s_1 \hookrightarrow v@s_2) \text{ on } p \iff \text{pos}_p(s_1) \le \text{pos}_p(s_2)
$$

The inequality is not strict because one statement can both create and receive a value, as `json = NULL` does. This check uses the parser and runs before anything enters memory, so a bad fact is never cached and never reused. For an agent with memory, that placement matters as much as the check.

It is also only a necessary condition. A fact can respect the order and still be false, for instance if the variable was overwritten in between.

### Check two: path feasibility across functions

Inside one function, the explorer already considers feasibility. Across functions, each segment can be fine while their conditions conflict. If $\varphi_i$ is the branch condition the path needs inside the $i$-th of $m$ functions, a report survives only if

$$
\varphi_1 \land \varphi_2 \land \cdots \land \varphi_m \ \text{is satisfiable}
$$

Read that formula as the intent, not the implementation. RepoAudit does not build the formulas or call an SMT solver (a constraint solver such as Z3). It hands the path to the model with a short prompt: if branch conditions conflict or values contradict the required conditions, the path is infeasible. The authors argue that translating loops, aliasing, pointer arithmetic and string operations into logic is expensive and fragile, which is why tools that try it struggle. The price is that the second validator is the same kind of judge as the explorer, with a narrower task and no guarantee.

**When it breaks.** The appendix gives a clear false positive from a project called `frr`, shortened here. `vrf_get` returns null only when the name is null and the ID is unknown. The caller passes an unknown ID and a name from `yang_dnode_get_string`, then dereferences the result. The tool reports it. In reality the schema layer guarantees the name is never null. No check over the visible code path can know that, because the invariant lives in a contract elsewhere.

## What precision buys, and what it cost

Precision is the share of reports that are real:

$$
\text{precision} = \frac{TP}{TP + FP}
$$

with $TP$ the true positives and $FP$ the false positives. On the 15-project benchmark (average size 251 KLoC) that is $40 / 51 = 78.43\%$. Of the 40, 21 reproduce previously reported bugs and 19 are new in the historic versions; 21 are inter-procedural.

Splitting the paper's Table 2 by bug type gives these figures, which I computed from its rows.

| Bug type | TP | FP | Precision |
| --- | --- | --- | --- |
| Null pointer dereference | 21 | 7 | 75.0% |
| Memory leak | 13 | 3 | 81.3% |
| Use after free | 6 | 1 | 85.7% |
| All | 40 | 11 | 78.4% |

The cost average hides a long tail. Project costs sum to USD 38.04, and `icu` alone is USD 18.15, or 47.7% of it. The median project costs USD 0.86, and the mean without `icu` is USD 1.42. Per true positive the total works out to USD 0.95, with 1,510 prompting rounds, about 38 for each.

### Ablation

![True and false positives for the full system, without validators, and without abstraction](/imgs/blogs/repoaudit-llm-agent-for-repository-level-code-auditing-3.webp)

| Variant | TP | FP | Precision |
| --- | --- | --- | --- |
| Full system | 40 | 11 | 78.4% |
| No validators | 40 | 38 | 51.3% |
| No abstraction step | 21 | 31 | 40.4% |

The validators remove 27 false positives, 71% of what the unchecked system would report as wrong, and lose no true positive on this set. That is the strongest evidence in the paper. (The appendix text says false positives rise "to 31" without validators; its table and its 245.45% figure both give 38.)

The abstraction step matters even more. It is the single sentence in the prompt that asks the model to extract the statements relating to the value first, and removing it halves the true positives. The likely reading is that narrowing what the model attends to helps both recall and precision.

Both validators were switched off together, so the paper does not say how much of the 27 belongs to the deterministic order check and how much to the model's feasibility check. For anyone copying the design, that is the number to measure.

### Baselines and new findings

Meta Infer, a compile-based analyzer, could be run on only 8 of the 15 projects and found 7 true and 2 false positives. Amazon CodeGuru reported 18 false positives and no true ones on the 10 projects it covered. A single-function LLM detector found 1 bug and a multi-function one found 10, and both were handed only functions tied to RepoAudit's own true positives. The agent baseline LLMDFA, which summarizes data flow function by function and then joins the summaries, used on average 165 times as many prompts and 123 times as many input tokens even when restricted to functions on the buggy paths.

On nine further actively maintained projects the tool reported 185 true bugs, with 95 confirmed and 79 fixed by developers.

![Table 4 from Guo et al. (2025): per-project true and false positives, confirmations and fixes on nine additional projects](/imgs/blogs/repoaudit-llm-agent-for-repository-level-code-auditing-fig3.webp)

Two things stand out when you add up this table. First, the findings are concentrated: `libuv` and `memcached` account for 155 of the 185, or 83.8%. Second, the printed totals disagree with the rows. The memory-leak rows sum to 75 true positives, not 76, and the use-after-free rows show 1 false positive, not 2. The rows give 185 and 30, a precision of 86.0%. The stated 85.71% is what you get from the printed totals, 186 and 31.

### Other models

| Model | TP | FP | Stated precision | Cost per project (USD) | Time per project (s) |
| --- | --- | --- | --- | --- | --- |
| Claude 3.5 Sonnet | 40 | 11 | 78.43% | 2.54 | 1,577 |
| DeepSeek R1 | 46 | 6 | 88.46% | 0.57 | 4,572 |
| Claude 3.7 Sonnet | 46 | see below | 86.79% | 1.59 | 1,191 |
| OpenAI o3-mini | 42 | 9 | 82.35% | 0.30 | 625 |

For Claude 3.7 Sonnet, the appendix table rows sum to 5 false positives, which would give 90.2%. The stated 86.79% corresponds to 7. I cannot tell from the paper which is right. Either way, the reasoning models did better than the headline model.

## Critique

**What is strong.** The split between code and model is clean: parsing, call-graph lookup and order checking are software, and judgment about one function is the model. Memory is keyed precisely enough to work as a cache. Developer confirmations and fixes are evidence that does not depend on the authors' own labels.

**What is weak.**

- **Recall is narrow.** The temperature study reports 100% recall, but it means all 21 previously known bugs were reproduced. The benchmark projects were chosen from bug reports of earlier work, so nothing here estimates how many bugs the tool misses.
- **Labels are the authors' own** on the benchmark. The paper does not describe an independent review of which reports are true.
- **Bookkeeping is loose.** Beyond the items above, the introduction says ten further repositories where the rest of the paper says nine. The text says 14 of the 19 new historic bugs are already fixed, while the Table 2 caption defines the same count as bugs still present in the latest versions.
- **No soundness.** Depth is capped at four, and a missed fact silently ends the walk. The appendix shows one: a `libsass` leak that Claude 3.5 Sonnet overlooked and DeepSeek R1 caught.
- **Coverage is three bug types**, all memory errors in C and C++ projects. The claim that other languages follow easily is not tested.

**What would change my mind.** I read the paper as showing that a fixed, parser-guided walk plus cheap refutation gives usable precision. I would drop that reading if, on a set of projects with independently labeled bugs that the authors did not select, precision fell to around the unvalidated 51%, or if an ablation showed the order check does nearly all the filtering, leaving the model-based feasibility check as decoration.

## What to take for your own agent

Let code choose what to read next when the problem's structure is computable. Ask one narrow question per call. Validate before writing to memory, because a cached mistake is repeated on every hit. Keep at least one check that is not a model. And report recall separately from precision: high precision with unknown recall is a triage tool, not a certificate. For why external checks matter, see [the limits of LLM self-verification](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning).

## References

- Jinyao Guo, Chengpeng Wang, Xiangzhe Xu, Zian Su, Xiangyu Zhang. [RepoAudit: An Autonomous LLM-Agent for Repository-Level Code Auditing](https://proceedings.mlr.press/v267/guo25n.html). ICML 2025, PMLR 267.
- [Paper PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/guo25n/guo25n.pdf)
- [Code repository](https://github.com/PurCL/RepoAudit)
- [Why do multi-agent LLM systems fail? (MAST)](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
- [Recursive language models](/blog/paper-reading/ai-agent/recursive-language-models-context-as-a-repl-variable)
- [Self-verification limitations of LLMs](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning)
