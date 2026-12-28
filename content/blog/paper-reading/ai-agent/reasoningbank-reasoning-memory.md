---
title: "ReasoningBank: An Agent Memory Built From Its Own Wins and Losses"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How ReasoningBank turns a web agent's successes and failures into short strategy notes, why it is easy to rebuild, and which of the paper's claims its own tables do not fully carry."
tags: ["paper-reading", "agent", "ai-agent", "agent-memory", "reasoningbank", "test-time-scaling", "web-agents", "self-improving-agents", "large-language-model"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory"
  authors: "Siru Ouyang, Jun Yan, I-Hung Hsu, Yanfei Chen, Ke Jiang, Zifeng Wang, et al."
  venue: "ICLR 2026; arXiv:2509.25140v2"
  url: "https://arxiv.org/abs/2509.25140"
---

> [!tldr]
> - **Claim.** After every task, have the model judge its own run, distill at most three short strategy notes from it (whether it won or lost), and retrieve those notes for similar later tasks. Success rates go up and step counts go down.
> - **Headline number.** On WebArena with Gemini-2.5-flash, overall success rises from 40.5% to 48.8%, and to 51.8% with the scaling add-on called MaTTS.
> - **Why it is interesting.** The whole system is a JSON file, an embedding lookup and two or three extra prompts. No training.
> - **Caveat.** Gains on several slices are a handful of tasks, no variance is reported, and a few sentences in the paper say more than its tables do.

An agent that forgets everything between tasks pays for the same mistake again and again. It opens "Recent Orders", answers that your first purchase was last March, and does exactly that next time too. ReasoningBank, from UIUC and Google Cloud AI Research and accepted to ICLR 2026, asks what the smallest useful fix is. A short [bookmark note](/blog/notes/x-bookmarks/reasoningbank-memory-for-learning-agents-921801) flagged it earlier; this is the full read.

## 1. The problem: what should an agent remember?

The setting is **test-time learning**. Tasks $q_1, q_2, \dots, q_N$ arrive one at a time. The agent cannot see future tasks and never receives a ground-truth score. Whatever it learns, it has to learn from its own runs.

The obvious designs each lose something. Storing **raw trajectories** (the full sequence of thoughts and actions) keeps every detail, but a 20-step browser log is long and mostly specific to one page. Storing **workflows**, the reusable action routines of Agent Workflow Memory (AWM), is more compact, but the routine is distilled only from runs that worked. A failed run, which may carry the most useful warning, is thrown away.

ReasoningBank stores neither. It stores **strategy notes**: a sentence or three about how to approach a class of situation, written from either outcome.

![Figure 2 from Ouyang et al. (2025): the ReasoningBank loop of retrieval, extraction by success or failure, and consolidation along a task timeline](/imgs/blogs/reasoningbank-reasoning-memory-fig1.webp)

The paper's Figure 2 shows the loop. For each task: retrieve, act, judge, extract, append.

## 2. The memory item

Each item has three fields:

| Field | What it holds | Used at test time? |
| --- | --- | --- |
| `title` | A short name for the strategy | Yes |
| `description` | A one-sentence summary | No, not injected |
| `content` | 1 to 3 sentences of reasoning steps or pitfalls | Yes |

The paper's example item is titled "Prioritize user account sections for personal data", and its content tells the agent to look for and click the links that lead to account pages. Nothing in it names a product, a site or a query. The extraction prompts forbid that on purpose.

A bank entry is larger than an item. It keeps the task query, the original trajectory and the items extracted from it, with the query embedding precomputed in a second JSON file. That matters for retrieval, as you will see: the thing you search over is the old *task*, not the advice.

## 3. Writing memory from both outcomes

### The judge

With no ground truth, something has to say whether a run worked. The paper uses an **LLM-as-a-judge**: the same backbone model, at temperature 0.0, reads the task, the trajectory, the final page state and the agent's reply, then outputs `success` or `failure`.

The label picks one of two prompts. The success prompt says to work out why the run worked and summarize the insights. The failure prompt says to reflect on why it failed and state the lesson that would prevent it. Both cap the output at three items and run at temperature 1.0.

![Illustrative filmstrip: a memory bank that starts empty, stores a lesson from a failed task, then stores a strategy from a successful one](/imgs/blogs/reasoningbank-reasoning-memory-1.webp)

The filmstrip is my own toy run, not a trace from the paper. Task 1 fails and leaves a warning. Task 2 retrieves it, succeeds, and leaves a second note. Task 3 starts with both entries available.

Two details are easy to miss if you rebuild this. The failure prompt in the paper's Figure 9 reuses text from the success prompt: it still asks for content describing insights to "successfully accomplishing the task", and labels the input "trajectory that completes the query". It evidently worked well enough, but you would want to fix it. And consolidation is **pure addition**. Nothing is merged, pruned, rewritten or forgotten.

### What the failures actually buy

The paper isolates this on the WebArena Shopping subset (187 tasks, Gemini-2.5-flash). Using only successful runs, ReasoningBank scores 46.5%. Adding failures lifts it to 49.7%, against 39.0% with no memory.

In task counts that is about 73 tasks solved with no memory, 87 with success-only memory, and 93 with both. So failures add about 6 tasks and the note format itself adds about 14. The second figure is worth noticing: success-only ReasoningBank already beats AWM's 44.4%.

The baselines do not gain much from failures. Synapse, which stores trajectories as examples, moves from 40.6 to 41.7. AWM falls from 44.4 to 42.2. That supports the design argument: a failed run is harmful as an example to imitate and useful as a lesson.

## 4. Reading memory: one nearest neighbor

At the start of task $q$, the agent embeds the query with `gemini-embedding-001` and compares it with every stored query by cosine similarity:

$$
e^{\star} = \arg\max_{e \in \mathcal{B}} \; \cos\big(\phi(q), \phi(q_e)\big), \qquad \cos(u,v) = \frac{u^\top v}{\lVert u \rVert \, \lVert v \rVert}
$$

Here $\mathcal{B}$ is the bank, $e$ is one stored entry, $q_e$ is the task that produced it, and $\phi$ maps text to a vector. The default is top-1: one past experience, so at most three items. Their titles and contents go into the system prompt, with an instruction telling the agent to say at each step whether it is using each item.

![Retrieval picture: the new task query picks the single closest past task, and only that entry's titles and contents reach the prompt](/imgs/blogs/reasoningbank-reasoning-memory-2.webp)

For a worked case, suppose three stored queries have similarities 0.91, 0.62 and 0.48 to the new one (made-up values). Only the 0.91 entry is used, even if the best advice sits inside the 0.62 one.

Why just one? The paper's appendix sweeps the number of retrieved experiences on Shopping:

| Retrieved experiences | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| Success rate (%) | 39.0 | 49.7 | 46.0 | 45.5 | 44.4 |

More memory hurts after the first entry. The authors attribute this to conflicting or noisy advice. It is also a warning for anyone who plans to "just retrieve more". The same theme shows up in [the study of memories that decay under repeated rewriting](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation).

## 5. A version you can write this afternoon

The method is small enough to fit on one screen. `run_agent`, `llm` and `embed` are yours to supply.

```python
bank = []  # [{"query", "vec", "trajectory", "items"}]

def solve(query, top_k=1):
    q = embed(query)
    hits = sorted(bank, key=lambda e: -cosine(q, e["vec"]))[:top_k]
    notes = "\n".join(f"{m['title']}: {m['content']}"
                      for e in hits for m in e["items"])

    traj, answer = run_agent(query, system_extra=notes)

    ok = llm(JUDGE_PROMPT, query, traj, answer, temperature=0.0) == "success"
    prompt = SUCCESS_PROMPT if ok else FAILURE_PROMPT
    items = parse_items(llm(prompt, query, traj, temperature=1.0))[:3]

    bank.append({"query": query, "vec": q,
                 "trajectory": traj, "items": items})
    return answer
```

The authors' [code](https://github.com/google-research/reasoning-bank) is Apache-2.0 and covers WebArena and SWE-Bench, including scripts for the scaling variants. I found no Mind2Web instructions in the README. It also ships a patched WebArena harness with corrected shopping annotations and evaluation fixes, so match that before comparing your numbers with anyone's.

## 6. MaTTS: spending more compute on the same task

The second contribution is **memory-aware test-time scaling** (MaTTS). Test-time scaling usually means running the same task $k$ times and keeping the best answer. MaTTS also feeds those extra runs back into memory, in two ways.

- **Parallel.** Run $k$ trajectories, then show them all to the extractor together and ask what separated the successes from the failures. It may write up to five items. This is *self-contrast*.
- **Sequential.** Finish one trajectory, then ask the agent to re-check it, up to $k$ rounds. The intermediate corrections also feed extraction.

"Vanilla" test-time scaling, the control, runs the same $k$ trajectories but turns each into memory separately.

![Figure 4 from Ouyang et al. (2025): success rate against scaling factor k for MaTTS, MaTTS without aggregation, and MaTTS without memory](/imgs/blogs/reasoningbank-reasoning-memory-fig2.webp)

In the paper's Figure 4, parallel MaTTS climbs from 49.7 at $k=1$ to 55.1 at $k=5$. Vanilla scaling with memory ends at 52.4, and scaling without memory ends at 42.2. Sequential refinement leads at small $k$ and flattens near 54.5.

### Three different numbers for "success at k = 5"

The paper reports three metrics on the same five runs, and they are easy to confuse. Let $s_{i,j}\in\{0,1\}$ say whether run $j$ of task $i$ truly succeeded, over $N$ tasks:

$$
\text{pass@1} = \frac{1}{N}\sum_{i=1}^{N} s_{i,r_i}, \quad
\text{BoN} = \frac{1}{N}\sum_{i=1}^{N} s_{i,b_i}, \quad
\text{pass@}k = \frac{1}{N}\sum_{i=1}^{N} \max_{j \le k} s_{i,j}
$$

Here $r_i$ is a randomly chosen run and $b_i$ is the run an LLM selector picks as best. Pass@k is the ceiling a perfect selector would reach.

For parallel MaTTS on Shopping these are 53.0, 55.1 and 62.1. Table 1 reports pass@1, so its MaTTS row measures better *memory*, not answer selection. The selector adds only 2.1 points over a random pick and leaves 7.0 points on the table.

The 62.1 is also informative in itself. Five independent attempts at a 53% coin would almost always contain one success. Reaching only 62.1% means the runs mostly succeed or fail together: extra samples revisit the same behavior more than they explore.

## 7. Results

### WebArena, overall across 684 tasks

| Method | Flash SR | Flash steps | Pro SR | Pro steps | Claude 3.7 SR | Claude steps |
| --- | --- | --- | --- | --- | --- | --- |
| No memory | 40.5 | 9.7 | 46.7 | 8.8 | 41.7 | 8.0 |
| Synapse | 42.1 | 9.2 | 47.7 | 8.5 | 42.6 | 7.9 |
| AWM | 44.1 | 9.0 | 47.6 | 8.7 | 40.8 | 8.9 |
| ReasoningBank | 48.8 | 8.3 | 53.9 | 7.4 | 46.3 | 7.3 |
| + MaTTS (parallel, k = 5) | 51.8 | 7.9 | 56.3 | 7.1 | 48.8 | 7.2 |

Flash and Pro are Gemini-2.5. The pattern holds across all three backbones, which is the most convincing thing in the paper. The "up to 20% relative improvement" claim is the Flash row: 8.3 points over 40.5.

### SWE-Bench-Verified and Mind2Web

On SWE-Bench-Verified (500 issues), resolve rate goes from 34.2 to 38.8 on Flash and from 54.0 to 57.4 on Pro, with 2.8 and 1.3 fewer steps. Synapse on Pro lands below no memory, at 53.4. AWM is left out because open-ended bash commands give it no routines to extract.

On Mind2Web, element accuracy and action F1 improve by a few points in most cells. Task-level success stays tiny everywhere: the best cell is 5.1%, and cross-domain moves from 1.0 to 1.6 on Flash. This benchmark used only the two Gemini models.

### The cost

For a single run without MaTTS, the appendix reports 53,054.5 tokens per task against 50,847.4 with no memory, about 4.3% more. Action generation actually gets cheaper (49,306.1 tokens) because runs are shorter, which pays for most of the judge (2,186.3) and extractor (1,562.1). I found no token count for MaTTS, which runs roughly five trajectories per task at $k=5$. Read its extra 2.4 to 3.0 points with that in mind.

## 8. How much does the judge matter?

The real judge agrees with ground truth 72.7% of the time on Shopping. To test sensitivity, the authors replace it with a simulated one that returns the true label $y$ with probability $a$ and flips it otherwise:

$$
\hat{y} = \begin{cases} y & \text{with probability } a \\ 1 - y & \text{with probability } 1 - a \end{cases}
$$

It is worth working out what a stored "success" means under this noise. With a true success rate $p$, the chance that a run labeled success really succeeded is

$$
P(y=1 \mid \hat{y}=1) = \frac{p\,a}{p\,a + (1-p)(1-a)}
$$

At $p = 0.497$ and $a = 0.727$, that is about 0.72, so more than one in four "validated strategies" comes from a failed run. At $a = 0.5$ it collapses to $p$ itself: the label carries no information at all.

![Figure 8 from Ouyang et al. (2025): success rate under simulated judge accuracy from 100 percent down to 50 percent](/imgs/blogs/reasoningbank-reasoning-memory-fig3.webp)

The authors read their Figure 8 as robustness: 90, 80 and 70 percent give 49.7, 48.7 and 49.7. That is fair inside the range. Look at the ends, though. Perfect labels give 52.4 and coin-flip labels give 47.6, a 4.8-point spread on an axis that starts at 47. That is larger than the 3.2 points credited to failure trajectories.

![Bar chart of Shopping success rates from no memory through success-only, coin-flip judge, real judge, ground-truth labels and MaTTS](/imgs/blogs/reasoningbank-reasoning-memory-3.webp)

Putting the Shopping numbers on one axis from zero changes the impression. Even a coin-flip judge gets 47.6, well above no memory at 39.0. Most of the gain comes from having *some* short, relevant, generalized note in the prompt. Whether it was filed under the right outcome matters less than the framing suggests. That is my reading, and the paper has no ablation that would settle it, such as placebo notes of equal length.

## 9. Where the text and the tables disagree

- **Scaling and weak memories.** Section 4.4 says scaling "actually reduces performance for weaker memories", then gives Synapse rising from 40.6 to 41.2 and AWM from 44.4 to 45.5. Those are increases. The supportable claim is that they gain less than ReasoningBank's 49.7 to 53.0.
- **Step savings.** The analysis cites 2.1 fewer steps on successful cases as "a 26.9% relative reduction". Table 4 shows 6.8 falling to 4.7, which is 30.9%.
- **"Up to 1.4" steps.** True of the overall column. Individual subsets save more: Shopping on Flash goes from 8.2 to 6.1.
- **Cross-domain gains.** The text calls them especially pronounced there. In absolute points they are not the largest: on Flash, element accuracy gains 4.8 cross-domain against 6.1 cross-task, and action F1 gains 3.4 against 7.5 cross-website. The claim holds only for relative task success, on a base of 1.0%.
- **Emergent strategies.** The case study describes "the same memory item" evolving from a simple navigation rule into a cross-checking strategy. Under append-only consolidation no item is ever edited. What can happen is that later items are richer than earlier ones, shown for one hand-picked thread.

## 10. What the evidence does not support

![Three strips of 29 squares showing three, four and five solved tasks on the Multi subset](/imgs/blogs/reasoningbank-reasoning-memory-4.webp)

**Small slices.** The paper offers the Multi subset as its cross-site transfer test. It has 29 tasks. On Flash, the best baseline solves about 3, ReasoningBank 4 and MaTTS 5. On Claude, ReasoningBank goes from 0 to 1. Direction is consistent across models, but this cannot carry a transfer claim.

**No variance.** Agents run at temperature 0.7 and the extractor at 1.0, the bank depends on task order, and I found no standard deviations or repeated-seed results. On a 187-task subset one task is about half a point, so differences of 2 or 3 points may be noise.

**Retrieval between siblings.** This point uses outside knowledge: WebArena tasks are instantiated from shared templates, roughly three or four per template. A top-1 search over task queries will often find a sibling of the current task. Some of the gain may be "solve the same template twice" rather than transfer of general strategy. The paper does not split results this way.

**Lifelong learning.** The longest stream here is a few hundred tasks with a bank that only grows. Nothing tests what happens at tens of thousands of entries, or when a stored strategy goes stale after a site changes. Compare [ACE's counted, delta-edited playbook](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks), which at least tracks whether an entry helped.

**Baselines and tuning.** Baselines share the retrieval and consolidation code, which is a good control for comparing formats. The default of one retrieved experience, however, is backed only by a sweep of ReasoningBank on a test subset. And a fair budget for MaTTS would compare it with other uses of five times the compute, the concern raised in [this look at self-improvement under matched budgets](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).

## 11. Verdict

The strong part is the recipe. Store short generalized notes, write them from failures as well as successes, retrieve very few, and measure. It cost about 4% more tokens in their setup and improved success on three models and two kinds of task. If you run a repetitive agent workload, this is a cheap first experiment, with [the broader map of agent memory](/blog/paper-reading/ai-agent/the-components-of-agent-memory-logs-notes-wiki-dreaming) for what to try next.

The weaker part is the explanation of *why* it works. The judge ablation and the small slices leave room for a simpler story, where a concise relevant hint does most of the work.

What would change my mind: a run over several seeds and shuffled task orders, with results split by whether the retrieved entry shares a template with the current task, plus a control that injects equally long generic advice. If the gain survives on cross-template tasks and clearly beats the placebo, the strategy-memory story is right.

## References

- Ouyang et al., [ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory](https://arxiv.org/abs/2509.25140), ICLR 2026, arXiv:2509.25140v2.
- Code: [google-research/reasoning-bank](https://github.com/google-research/reasoning-bank).
- Related reading: [ACE: evolving playbooks](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks), [useful memories become faulty](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation), [the components of agent memory](/blog/paper-reading/ai-agent/the-components-of-agent-memory-logs-notes-wiki-dreaming), and [self-improvement at matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).
