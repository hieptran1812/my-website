---
title: "Yunque DeepResearch: Sub-goal Memory, a Supervisor, and What the Ablation Really Shows"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "A close reading of Tencent's Yunque DeepResearch report: how sub-goal folding and an error-triggered supervisor work, and which claims its own tables support."
tags: ["paper-reading", "agent", "ai-agent", "deep-research", "agent-memory", "context-management", "error-recovery", "ablation", "yunque-deepresearch"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Yunque DeepResearch Technical Report"
  authors: "Yuxuan Cai et al."
  venue: "arXiv 2026 preprint (not peer reviewed)"
  url: "https://arxiv.org/abs/2601.19578"
---

> [!tldr]
> - **What it claims.** A hierarchical research agent with sub-goal memory, specialist sub-agents and an error-triggered Supervisor reaches state of the art on GAIA, BrowseComp, BrowseComp-ZH and Humanity's Last Exam (HLE).
> - **Why it matters.** It reports per-component ablations, which most deep-research reports skip.
> - **Most surprising result.** With the Supervisor removed, the framework scores below a plain ReAct loop on the same model, on both GAIA and BrowseComp-ZH.
> - **Where it falls short.** On GAIA it is second, not first. Several gains are measured against baseline numbers copied from vendor reports. There are no token, latency or variance measurements.

**Publication status:** arXiv preprint 2601.19578v1 (27 January 2026), a technical report from Tencent BAC with co-authors at Tsinghua and Fudan. It is **not peer reviewed**.

A deep-research agent is a language model in a loop: it thinks, calls a tool (search, open a page, run code), reads the result, and repeats until it can answer. That pattern is usually called ReAct. It has two well-known problems over long tasks. The transcript grows with every step, so the original question gets buried under raw web text. And when a step goes wrong, the failed attempt stays in the transcript and invites the model to try it again.

Yunque DeepResearch targets both, one mechanism each.

## The architecture in one picture

![Figure 1 from Cai et al. (2026): the Main Agent, Context Manager, Atomic Capability Pool and Supervisor](/imgs/blogs/yunque-deepresearch-subgoal-memory-supervisor-fig1.webp)

There are four modules. The **Main Agent** plans and decides what to call next. The **Context Manager** decides what the Main Agent gets to see. The **Atomic Capability Pool** holds basic tools (search, read, a Docker Python sandbox) plus two specialist sub-agents. The **Supervisor** watches the trajectory and interrupts when it goes wrong.

The important design choice is that the Main Agent may call a cheap tool directly or hand a long job to a sub-agent. Each sub-agent is capped at 10 steps, and each question at 75 tool calls and 1.5 hours.

## Technique 1: fold history by sub-goal

### The problem and the analogy

Summarising history when the context fills up is a common fix, but the cut point is arbitrary: it can land in the middle of an unfinished line of work. A researcher does something else. When one question is settled, they write three lines about it in a notebook and clear the desk. While a question is still open, every scrap stays on the desk.

Yunque does the same, with the **sub-goal** as the unit of folding.

### The mechanism

Each finished stretch of work becomes a memory unit:

$$
m_i = (R_i,\; g_i,\; T_i,\; s_i)
$$

where $R_i$ is the list of round numbers that served this sub-goal, $g_i$ is a sentence describing the sub-goal, $T_i$ is the tool log (tool names, parameters and results) and $s_i$ is a running summary of what was learned.

After every round $t$, a memory model reads the agent's latest response $a_t$, the observation $o_t$ and the newest unit $m_n$:

$$
(m_{out},\; \delta_{fold}) = F_{mem}(a_t,\, o_t,\, m_n)
$$

Here $\delta_{fold}$ is a one-bit flag. Read it carefully, because the name suggests the opposite of what it does. $\delta_{fold} = 1$ means this round is still on the **same** sub-goal, so $m_{out}$ overwrites the last unit. $\delta_{fold} = 0$ means a **new** sub-goal started, so $m_{out}$ is appended as a fresh unit.

The paper calls $F_{mem}$ "an end-to-end memory model" and says nothing more. Which model it is, what prompt it uses, and whether it was trained are all unstated.

### What the agent actually sees

With $Q$ the user's question, $r_t$ the latest response and $|R_n|$ the number of rounds in the current unit, the context for round $t$ is:

$$
C_t =
\begin{cases}
C_{t-1} \oplus [r_t, o_t] & \text{if } |R_n| > 1 \\
(Q,\; M_{1:n-1}) \oplus [r_t, o_t] & \text{if } |R_n| = 1
\end{cases}
$$

$M_{1:n-1}$ is every unit except the current one, and $\oplus$ means concatenation. The first branch is ordinary ReAct: keep appending. The second is a **reset**: as soon as a round opens a new sub-goal, throw away the raw transcript and rebuild from the question, the folded units and that one round.

![Schematic of the context at rounds 4, 5 and 6: small folded units, large raw traces, and a reset at round 6](/imgs/blogs/yunque-deepresearch-subgoal-memory-supervisor-2.webp)

The authors say this changes context growth from $O(t)$ in total rounds to $O(n)$ in sub-goals. The shape is right in one sense: finished sub-goals cost one unit each. But two things limit it. Inside the current sub-goal the context still grows with every round. And by the definition above, $T_i$ contains tool **results**, which are the bulky part of any web agent. The report never measures a token, and its limitations section says so.

### A worked example from the paper's own case

Appendix A walks through a BrowseComp question: find the podcast started by the author of a PhD thesis about dating apps. The printed memory shows 8 units across 12 rounds.

![The 12 rounds of the Appendix A case grouped into 8 memory units, four of them single rounds, with tiles counting the queries in each printed search call](/imgs/blogs/yunque-deepresearch-subgoal-memory-supervisor-1.webp)

Units 1, 4, 5 and 7 are one round each, and the rest are two. Each new unit triggers a reset, so raw traces in this run rarely survive beyond a single sub-goal of one or two rounds. The agent is working mostly from its notebook.

That makes the notebook's quality decisive, and the same case shows a weakness. Unit 3 (rounds 4 to 5) logs two search batches, the second with five queries. The first batch in unit 8 (rounds 11 to 12) is **those same five queries, word for word**. It then sends a Google Scholar batch in which four of the five strings repeat unit 5's search.

![A 12-round strip and two columns showing five identical search queries in memory unit 3 and memory unit 8](/imgs/blogs/yunque-deepresearch-subgoal-memory-supervisor-5.webp)

The paper offers this case as evidence of a systematic "Investigation-Reasoning-Verification" workflow. To me it reads as the loop that sub-goal memory was supposed to prevent. The printed tool logs also record only `"status": "success"` and no results, which may be an abridgement for the page or may be what the agent sees. The case stops at unit 8 without a final answer, so we cannot tell whether it was right.

The design question this raises applies to any folding scheme: does a unit record what was **ruled out**? "I searched these strings and found nothing new" is the sentence that stops a repeat. A summary of positive findings does not carry it. The related failure, memory that degrades as a model rewrites it, is covered in [useful memories become faulty under LLM consolidation](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation), and a different trigger for compaction in [self-compacting language agents](/blog/paper-reading/ai-agent/self-compacting-language-agents).

## Technique 2: a Supervisor that fires on failure

### The problem and the analogy

Some agents reflect on a fixed schedule, say every few steps. That interrupts good chains of reasoning and can still be late for bad ones. Yunque's alternative is closer to a circuit breaker: nothing happens while current flows normally, and it trips on a fault.

### The mechanism

The Supervisor looks for two symptoms: **syntactic errors** such as a malformed tool call, and **semantic stagnation** such as repeated outputs or recursive loops. When it detects one, it forces the agent from "Acting Mode" into "Reflective Mode" and runs three stages:

1. **Anomaly diagnosis.** The agent is asked to read the history and name the root cause.
2. **Trajectory pruning.** The recent invalid traces are deleted from the context.
3. **Re-generation.** The agent writes a revised plan or a corrected conclusion.

![Illustrative context before and after recovery: three invalid rounds are cut, then a diagnosis and a new plan are added](/imgs/blogs/yunque-deepresearch-subgoal-memory-supervisor-3.webp)

Stage 2 is the interesting one. Telling a model "that did not work" while the failed calls remain in view leaves it a pattern to copy. Deleting them removes the pattern. The cost is that the agent can also forget what failed, which is why diagnosis comes first: the lesson should outlive the trace.

If you write $h$ for the history and $B$ for the set of turns flagged as invalid, the recovery step amounts to:

$$
h' = (h \setminus B) \oplus d
$$

with $d$ the diagnosis. This is my notation, not the paper's, which gives no equation for this module.

### What is missing to reproduce it

The paper gives no detection rule, no threshold for "repetitive", no window size for what gets pruned, no limit on consecutive interrupts and no count of how often it fired. Neither appendix example shows it triggering. There is a [public repository](https://github.com/Tencent-BAC/YunqueAgent); I read the paper, not the code, so these details may live there. For why deciding **which** step failed is hard in itself, see [who and when: failure attribution](/blog/paper-reading/ai-agent/who-and-when-failure-attribution).

## Technique 3: two specialist sub-agents

The **Browser-Use GUI Agent** handles pages that need clicking and scrolling. At each step it receives text context, the browser state for the visible viewport and a full-page screenshot. The screenshot is shown for that step only and never written into the history, which is a cheap and sensible way to keep images from piling up. It reads long PDFs in pages rather than all at once, and makes at most one tool call per turn.

The **Data Analysis Agent** first profiles each file (metadata, schema, preview), then writes Python, runs it and repairs it on error.

![Figure 2 from Cai et al. (2026): the Data Analysis Agent, profiling followed by a code and feedback loop](/imgs/blogs/yunque-deepresearch-subgoal-memory-supervisor-fig2.webp)

The appendix GAIA trace shows the split working: the browser agent finds a World Bank CSV link, the analysis agent downloads it and filters for countries with gross savings above 35% of GDP in every year from 2001 to 2010.

## Results

The primary metric is Pass@1: the chance a single run is correct. Ablations use Gemini 3 Pro. Scores marked with a star are copied from official reports and were not re-run.

| System | BrowseComp | BrowseComp-ZH | GAIA | HLE |
| --- | --- | --- | --- | --- |
| Gemini 3 Pro + ReAct | 52.5 | 67.1 | 73.8 | 45.8* |
| DeepSeek-V3.2 + ReAct | 51.4* | 65.0* | 70.9 | 40.8* |
| GPT-5 High + ReAct | 54.9* | 63.0* | 76.4* | 35.2* |
| MiroFlow | 33.2* | 47.1* | **82.4*** | 27.2* |
| Yunque (Gemini 3 Pro) | **62.5** | **75.9** | 78.6 | **51.7** |

Across backbones, Table 2 of the paper reports GAIA gains of +5.8 (DeepSeek-V3.2), +4.9 (Kimi K2 Thinking) and +4.8 (Gemini 3 Pro).

GAIA here means the 103-question text-only validation subset, judged by Qwen3-235B. The other three use GPT-4o as judge. So one GAIA question is worth about 0.97 points.

### The ablation

| Variant | GAIA | BrowseComp | BrowseComp-ZH | HLE |
| --- | --- | --- | --- | --- |
| Full system | 78.6 | 62.5 | 75.9 | 51.7 |
| No memory | 77.7 (-0.9) | 52.1 (-10.4) | 68.5 (-7.4) | 51.7 (0) |
| No Supervisor | 69.9 (-8.7) | 58.1 (-4.4) | 65.4 (-10.5) | 50.5 (-1.2) |
| No browser agent | 71.8 (-6.8) | 61.7 (-0.8) | not run | not run |
| No data agent | 75.7 (-2.9) | not run | not run | 51.7 (0) |

![Bar chart of GAIA scores: full system 78.6, four ablations, and the plain ReAct baseline at 73.8 as a dashed line](/imgs/blogs/yunque-deepresearch-subgoal-memory-supervisor-4.webp)

Put the ablation next to the ReAct row and three things appear that the text does not discuss.

**Without the Supervisor, the framework is worse than doing nothing.** GAIA drops to 69.9 against 73.8 for plain ReAct, and BrowseComp-ZH to 65.4 against 67.1. Memory, sub-agents and orchestration together, minus the safety net, lose 3.9 points on GAIA. One reading is that the added machinery creates new ways to fail (sub-agent handoffs, structured tool calls) and the Supervisor mostly pays that cost back.

**Removing the browser agent also lands below ReAct** (71.8 against 73.8).

**On BrowseComp, memory is the whole gain.** Without it the system scores 52.1, against 52.5 for ReAct.

The removals also do not add up. They cost 8.7, 6.8, 2.9 and 0.9 points on GAIA, 19.3 in total, while the full system's lead over ReAct is 4.8. The components depend on each other heavily, so no single delta is "the value" of a component.

## Where the text and the tables disagree

- **State of the art on GAIA.** The abstract lists GAIA among the state-of-the-art results, and the analysis says the system "consistently outperforms both open-source and closed-source baselines". Table 1 shows MiroFlow at 82.4 against 78.6, and the paper's own results paragraph calls it second place.
- **Memory as the biggest browsing factor.** The text says removing memory causes "the sharpest performance drop on browsing tasks". True on BrowseComp (-10.4 against -4.4). False on BrowseComp-ZH, where removing the Supervisor costs more (-10.5 against -7.4).
- **Universal enhancement.** The text says the framework "universally enhances" problem solving. Kimi K2 Thinking goes from 62.3 to 61.9 on BrowseComp-ZH, and two of its four cells are blank. The authors also say they picked backbones that follow tool-call instructions well.

## Critique

### What holds up

Sub-goals are a sensible unit for compaction, and keeping the open sub-goal verbatim avoids the worst failure of periodic summarisation. Pruning failed traces after diagnosing them is a simple idea worth copying. Publishing an ablation across several benchmarks is good practice, and it is the reason the problems above are visible at all. The BrowseComp memory effect is large relative to sampling noise: with 1,266 questions, one standard error is about 1.4 points.

### What the evidence does not support

**Small GAIA differences.** With 103 questions, one standard error at 78.6% is about 4 points. A -0.9 delta is one question, and +4.8 over ReAct is five. A paired analysis could be tighter, but none is reported, and there are no repeated runs despite temperature 1.0.

**Comparisons with starred numbers.** Judge, tool budget and task set can all differ. The 82.4 attributed to MiroFlow cannot be a count out of 103 (84 correct is 81.6%, 85 is 82.5%), so it was very likely scored on a different set. Even the headline HLE gain of +5.9 compares against a vendor-reported 45.8.

**One number to check.** BrowseComp-ZH is described as 289 questions, yet 219 correct is 75.8% and 220 is 76.1%. The reported 75.9 matches neither. Excluded or errored questions could explain it; the paper does not say.

**Cost.** The stated motivation is context overload, and there is no measurement of context size, tokens or latency. A memory model call every round and a supervisor on top are not free.

**The missing ablation.** Memory folding is never compared with a cheaper compaction method, such as summarising on overflow or clearing old tool results. The report does not describe what the "no memory" arm does instead. If it is plain accumulation, the result shows that some compaction helps, not that sub-goal compaction is the right one. The paper on [how far we are from useful deep research agents](/blog/paper-reading/ai-agent/how-far-are-we-from-genuinely-useful-deep-research-agents) is a good companion for how much benchmark scores say about real usefulness.

**What would change my mind:** a same-harness, matched-budget run on the full GAIA validation set with repeated seeds, comparing sub-goal folding against overflow summarisation and the Supervisor against a simple "retry and delete the malformed call" rule, with tokens reported for each. If folding and diagnosis still win by more than the run-to-run spread, the design claim stands.

## When to borrow this

Borrow the pruning step if your logs show agents repeating malformed calls: it costs little and you can write the trigger as plain code. Borrow sub-goal folding if your tasks split into clear stages, and add an explicit "tried and ruled out" field to each unit, which the case study suggests is needed. Skip the full hierarchy until you have measured a single loop on your own tasks, because this ablation shows the extra structure can score below the baseline until error handling is in place.

## References

- Cai, Y. et al. (2026). [Yunque DeepResearch Technical Report](https://arxiv.org/abs/2601.19578). arXiv:2601.19578v1. Preprint, not peer reviewed.
- Code: [Tencent-BAC/YunqueAgent](https://github.com/Tencent-BAC/YunqueAgent)
- Related: [Useful memories become faulty under LLM consolidation](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation)
- Related: [Self-compacting language agents](/blog/paper-reading/ai-agent/self-compacting-language-agents)
- Related: [Who and when: failure attribution](/blog/paper-reading/ai-agent/who-and-when-failure-attribution)
