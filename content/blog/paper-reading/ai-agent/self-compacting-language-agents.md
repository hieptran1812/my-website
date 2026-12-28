---
title: "Self-Compacting Agents: Let the Model Decide When to Summarize, but Give It a Checklist"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How SelfCompact gates context compaction behind a short rubric the model answers about its own trace, what you can copy today, and where the paper, its appendix and its code disagree."
tags: ["paper-reading", "agent", "ai-agent", "context-engineering", "context-compaction", "selfcompact", "long-context", "llm-agents", "kv-cache"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Self-Compacting Language Model Agents"
  authors: "Tianjian Li, Jingyu Zhang, William Jurayj, Xi Wang, Chuanyang Jin, Mehrdad Farajtabar, Eric Nalisnick, Daniel Khashabi"
  venue: "arXiv preprint v2, July 2026; Apple research page tags it NeurIPS"
  url: "https://arxiv.org/abs/2606.23525"
---

> [!tldr]
> - **The idea.** Do not summarize an agent's history on a timer. Every so often, ask the model a few yes/no questions about its own trace, and compact only when the answers say a piece of work is finished.
> - **The headline.** On agentic search, the method (SelfCompact) beats compaction at a fixed 30% of the context window by about 4.5 to 4.9 points of overall accuracy on three open-weight agents.
> - **What you can use now.** The rubric, the gates and the summarizer prompt are all short and need no training. The code for the search agent is public.
> - **Where to be careful.** It is usually not cheaper than the fixed schedule. The math "no compaction" baseline gets far fewer tokens. The appendix, the released code and one figure describe trigger setups that do not fit together.

**Publication status.** The arXiv PDF I read (v2, 10 July 2026) is marked "Preprint. Under Review." Apple's research page for the same title carries a NeurIPS tag and says "published October 2026". Neither page says which track, or whether the version on arXiv is the reviewed one. Treat the numbers below as those of the arXiv preprint.

## The problem: a timer does not know what the agent is doing

An agent working on a long task keeps one growing transcript: its own reasoning, tool calls, and whatever the tools returned. Old material does not sit there harmlessly. A wrong lead, a search result already dealt with, or a half-baked case split keeps shaping what comes next. The paper uses the common name for this, **context rot**.

The usual fix is **compaction**: replace the history with a short summary and keep going. The question is when. Most systems use a number, such as "every N turns" or "when the prompt passes X% of the window". A number cannot tell a finished sub-problem from a derivation that is halfway done. The costs are lopsided. A well-timed summary throws away dead weight. A badly timed one throws away the partial result the model was about to use.

![Figure 1 from Li et al. (2026): baseline, fixed-interval and SelfCompact on one BrowseComp question](/imgs/blogs/self-compacting-language-agents-fig1.webp)

*Figure 1 of the paper, an illustration on one question. The fixed schedule summarizes mid-reasoning and loses verified facts; the rubric-gated run keeps all four and answers correctly. It is a chosen example, not a measurement.*

## The mechanism: a probe, a verdict, and a reset

SelfCompact has the model pause now and then to ask: did I just finish something, and can I write down what I learned? The model that does the work also judges the timing and writes the summary. There is no second model and no fine-tuning. Formally, let $x$ be the original prompt and $y_{1:t}$ everything the model has generated up to step $t$. A summarizer $\mathcal{S}$ produces a short version:

$$
\tilde{y} = \mathcal{S}(x, y_{1:t}), \qquad \text{context} \leftarrow (x, \tilde{y})
$$

Here $\tilde{y}$ is the summary, and the second half says that generation resumes from the original question plus the summary. Nothing else survives.

At probe steps $t = N, 2N, 3N, \ldots$ the harness appends a rubric prompt $P_R$ as a user message and samples a verdict $r_t$:

$$
r_t \sim \pi(\cdot \mid x, y_{1:t}, P_R), \qquad r_t \in \{\text{COMPRESS}, \text{CONTINUE}\}
$$

where $\pi$ is the model. On `CONTINUE`, the harness removes the probe and the verdict, so the trajectory is exactly as before. On `COMPRESS`, it appends the summarizer instruction, takes $\tilde{y}$, and resets. $N$ is counted in reasoning tokens for math and in tool calls for search.

Both extra calls are appended to the existing prompt, not substituted for it. A serving engine with prefix caching (**KV cache** reuse: the attention keys and values for an unchanged prefix are not recomputed) therefore reuses the work already done on $y_{1:t}$.

The paper calls this a compaction tool plus a rubric. In the with-rubric system, the harness asks and the model answers. Letting the model call the tool whenever it likes is the ablation that underperforms.

## The rubric, which is the part worth copying

There are two rubrics, and they differ in an important way.

**Search agents.** The model answers four questions, and each "yes" must quote evidence from the transcript. An answer without evidence counts as "no".

- **C1, closed unit.** The last step is finished, such as a tool result now visible. It is not "let me check the next thing".
- **C2, summarizable.** You can write 3 to 5 cite-able facts that carry the state. Answer no if the value is spread across many small negatives, such as a list of dead-end queries you must not repeat.
- **C3, progress.** Since the last compaction you have a new concrete fact or a sharper sub-question.
- **N1, stuck.** At least 3 of the last 4 searches returned nothing new. With fewer than 4 searches, answer no.

The rule is:

$$
\text{COMPRESS} \iff C_1 \land C_2 \land C_3 \land \lnot N_1
$$

In words: finished, small enough to write down, something new happened, and not stuck. The last clause matters most. A stuck agent needs a new strategy, and a summary would hide the evidence that it is stuck.

**Math.** Three questions: is there a specific final answer (Q1), have the last two rounds added no new fact (Q2), and can you write the exact next step (Q3)?

$$
\text{COMPRESS} \iff Q_1 \lor (Q_2 \land Q_3)
$$

So the math rubric compacts either to lock in an answer, or to reset a stuck run that still has a named next step. The second branch **fires** on being stuck, while the search rubric **blocks** on it. The abstract's one-line summary (suppress when stuck) describes only the search version. If you borrow the idea, decide which of the two your "stuck" means: a reset with a concrete next action, or a diagnosis that needs the full history.

![The gates and four-question rubric as implemented in the released code](/imgs/blogs/self-compacting-language-agents-2.webp)

The released search agent does not probe blindly. Cheap code checks run first: at least iteration 3, at least 40,000 tokens of context, and at least 2 iterations since the last probe. Only then does the model get asked. After a `COMPRESS`, the history becomes four messages: the system prompt, the question, the summary as an assistant turn, and an instruction to continue the research.

The summarizer prompt is short and strict: keep only what is relevant and certain, and do not infer. A summary is the only memory left, so a guess in it becomes a fact.

## A worked example from the appendix

The paper walks through a BrowseComp-Plus question on MiniMax-M2.5 whose answer is the singer Majida El Roumi. The solution depends on spotting that a song is built on Albinoni's Adagio.

![One question under a fixed schedule and under SelfCompact, turn by turn](/imgs/blogs/self-compacting-language-agents-1.webp)

The fixed schedule compacts at turns 21, 41, 61 and 81. In the first 20 turns the agent had latched onto the wrong classical piece (Rachmaninoff, via a Céline Dion song), and every summary carried that lead forward. It hit the search cap and answered "None". The SelfCompact run corrected the piece to Albinoni at turns 18 to 20, compacted once at turn 24 (from 70.2k tokens to 0.9k), and found the answer by turn 42.

The lesson is plausible, but the evidence is weak. The appendix picks three questions on which both the fixed schedule and the no-compaction baseline fail and SelfCompact succeeds. They show what a win looks like, not how often it happens.

## When does it fire?

![Figure 2 from Li et al. (2026): context length when a summary fires, fixed-interval (top) and SelfCompact (bottom)](/imgs/blogs/self-compacting-language-agents-fig2.webp)

The top row clusters at the 30% line by construction. The bottom row spreads out and mostly sits to the left of it, which the authors read as the fixed threshold typically firing too late. The spread is real in the figure. The interpretation is one step further than the data goes: firing earlier is not by itself evidence of firing better.

It also creates a puzzle, covered below.

## Results on agentic search

The setup: three agents served through OpenRouter (GLM-4.7-Flash, MiniMax-M2.5, MiMo-V2-Flash), three benchmarks (BrowseComp, BrowseComp-Plus, DeepSearchQA), 150 sampled questions each, and standard deviations over 5 runs. The baselines are no compaction, a fixed-interval summary at 30% of the window, delete-all at the same threshold, and keep-last-3-turns at the same threshold.

Overall averages, shown as accuracy in percent / cost in USD per question:

| Policy | GLM-4.7-Flash | MiniMax-M2.5 | MiMo-V2-Flash |
| --- | --- | --- | --- |
| No compaction | 36.6 / 0.13 | 54.6 / 0.19 | 48.9 / 0.25 |
| Fixed-interval | 41.5 / 0.05 | 59.3 / 0.06 | 54.7 / 0.14 |
| Delete-all | 38.2 / 0.03 | 57.5 / 0.04 | 52.1 / 0.09 |
| Keep-last-3 | 41.2 / 0.04 | 59.6 / 0.06 | 55.4 / 0.10 |
| SelfCompact | 46.4 / 0.07 | 63.9 / 0.08 | 59.2 / 0.13 |

![Accuracy against cost for five policies on three agents](/imgs/blogs/self-compacting-language-agents-3.webp)

*The same numbers as a chart. Each panel has its own accuracy window, so compare points within a panel, not heights across panels.*

SelfCompact has the highest overall accuracy for all three agents. That is the strongest result in the paper. Against fixed-interval the margin is 4.9, 4.6 and 4.5 points.

Cost is a different story. SelfCompact is cheaper than **no compaction** by 46%, 58% and 48% overall. It is **more expensive** than fixed-interval on GLM (0.07 against 0.05) and MiniMax (0.08 against 0.06), and slightly cheaper only on MiMo (0.13 against 0.14). The abstract says it matches or exceeds fixed-interval summarization "at a fraction of the token cost". The table supports "higher accuracy than fixed-interval" and "a fraction of the cost of no compaction". It does not support both against the same baseline.

Three more places where the text and the tables part ways:

- The abstract gives "5–9 points" on search. That matches the gains over no compaction on BrowseComp-Plus (8.5, 9.2 and 5.3). Averaged over all three benchmarks the gains are 9.3 to 10.3, and one single cell reaches 15.2 (MiMo on BrowseComp).
- The text calls SelfCompact the strongest method for all three models. On BrowseComp-Plus with MiMo, keep-last-3 scores 63.5 against 62.9, inside the noise but not a win.
- The stated 30 to 70% cost saving has a cell outside it: GLM on BrowseComp saves 29%.

## Does it help most on hard questions?

![Figure 3 from Li et al. (2026): accuracy by difficulty quintile on BrowseComp-Plus](/imgs/blogs/self-compacting-language-agents-fig3.webp)

Questions are split into five bins by how many output tokens the no-compaction run needed. The paper says SelfCompact beats the 30% threshold by 5 to 20 points on the two hardest bins, consistently across the three models. Reading the bars, that is not what the figure shows. MiMo's fourth bin has SelfCompact clearly **below** the threshold policy (about 30 against 37), and GLM's hardest bin is only a few points ahead. MiniMax does show the pattern. These are eyeballed values, and each bin holds only about 30 questions.

## Results on math, and the budget caveat

The math runs use four Qwen models on IMO-AnswerBench and two HMMT sets, 16 samples per question, rounds capped at 16,384 generated tokens, up to 12 rounds, and summaries truncated at 512 tokens. SelfCompact is best in 11 of 12 model and benchmark cells. The exception is Qwen3-30B-A3B on HMMT February, where fixed-interval leads by 1.1 points.

![Math accuracy and tokens per question for three policies and four models](/imgs/blogs/self-compacting-language-agents-4.webp)

The headline "up to 18.1 points" is Qwen3.5-9B on HMMT February against no compaction: 52.3 against 34.2. Look at what each side spent. The baseline gets a single round of about 17k tokens. SelfCompact uses about 107k. Much of that gap may simply be more compute.

The fairer comparison is against fixed-interval, which the authors keep running until its budget is close to SelfCompact's (within about 3k tokens). Averaged over the three benchmarks, the gains are 3.6, 1.5, 7.2 and 3.1 points for the four models. That is a solid but much smaller effect, and in every block the fixed schedule still has slightly fewer tokens.

One wording slip: the text says gains are largest for the "thinking-enabled" models and names Qwen3.5-9B, while the table and appendix label both Qwen3.5 models "Thinking Disabled".

The paper also reports an oracle: run the fixed schedule, but skip a summary whenever the current answer is already correct. On Qwen3-4B IMO-AnswerBench that reaches 52.9 against 41.4 for fixed-interval and 45.5 for SelfCompact. It peeks at the answer key, so it is not an achievable policy. It also gives a useful count: of 2,495 answer changes across summaries, 1,009 (40.4%) went from correct to wrong.

## Is the rubric necessary?

The ablation removes the rubric and lets the model decide on its own whether to summarize.

| Method | GLM search average | Qwen3-4B IMO |
| --- | --- | --- |
| No compaction | 36.6 | 38.9 |
| Fixed-interval | 41.5 | 41.4 |
| Self-decide, no rubric | 41.0 | 40.9 |
| SelfCompact | 46.4 | 45.5 |

This suggests the rubric, not the act of letting the model choose, carries the gain. The scope is two models, not seven. The introduction also says some models call the bare tool at bad moments and others never do, but I found no table of call counts to check that. And the ablation changes more than the words: it also changes how the trigger happens, and it has no evidence-quoting step.

## Trigger setups that do not match

This is the part to read before you reproduce anything.

1. **Appendix B** describes four gates for search: iteration at least 3, at least 40,000 tokens, **at most one summary per trajectory**, and at least 2 rounds between probes. It adds a backstop that **forces** compaction at 30% of the context window. The fixed baseline also triggers at 30%.
2. **The released code** (commit dated 25 June 2026) has the same iteration, token and period gates, but the cap defaults to 1,000, which its own help text calls "effectively unbounded". I found no 30% backstop. Its fixed baseline triggers every N tool calls (default 6), not at 30% of the window.
3. **The paper's own traces.** For GLM, 30% of 128,000 is 38,400, below the 40,000 gate. Read literally, the backstop would always fire before the rubric was ever asked. For MiniMax, 30% is 58,982, yet the appendix shows a run that grows to 118.6k before compacting. And Figure 2 shows many triggers under 40,000 tokens.

I cannot tell which configuration produced the search table. None of this shows the results are wrong. It does mean you should not expect the repository defaults to reproduce them, and you should not copy the appendix gates verbatim without checking the arithmetic for your own window size.

The repository also covers only the search agent; I found no math scaffold in it.

## What a builder can use this week

- **Probe, do not schedule.** Add a no-tools call after a tool round that returns a structured verdict. Remove it from history afterwards.
- **Gate the probe in code.** Minimum iteration, minimum context size, minimum spacing. These cost almost nothing.
- **Require quoted evidence, default to no.** A parse failure should mean "continue", because compaction cannot be undone.
- **Block on stuck.** Or, if you reset when stuck, make the model name the next step first.
- **Set your own backstop** as overflow protection, placed well above your probe threshold, so it does not preempt the rubric.
- **Log every verdict** with the context size, then read a sample. The paper's probe output is compact enough to audit.

On cost, the probe is cheap but not free: it rereads the whole prefix at the cached price. As my own illustration with the paper's GLM price of USD 0.01 per million cached tokens, one probe on a 50,000-token context costs about USD 0.0005, so 40 probes add about USD 0.02. That is small next to what an uncached prefix would cost, and not small next to a USD 0.07 question. The paper's cost formula is:

$$
\text{Cost}(q) = \frac{p_{\text{cache}} \cdot N_{\text{prompt}} + p_{\text{out}} \cdot N_{\text{out}}}{10^6}
$$

where $N_{\text{prompt}}$ and $N_{\text{out}}$ are input and output tokens summed over every call (turns, probes and summaries), and the two $p$ values are prices per million tokens. It bills all input at the cached rate, so check it against your provider's cache behaviour.

## Critique

**Strong.** The method is cheap to try, needs no training, and leads on overall search accuracy. The paper says plainly that only open-weight models were tested.

**Weak.** Nothing here tests coding agents, where state lives in files and test output.

**Missing.** A baseline that uses the same gates and cap with no rubric: compact at the first probe point that passes the code checks. Without it you cannot separate "the model judged well" from "these gates and a sparser compaction schedule are simply good". A cost-matched fixed schedule on search would also help, since math was budget-matched and search was not.

**What would change my mind.** If that gates-only baseline, at equal spend, came within noise of SelfCompact on the search benchmarks, I would conclude the rubric adds little beyond a sensible threshold. If SelfCompact stayed ahead by several points, the claim that a paragraph of guidance supplies the missing judgment would be much stronger.

## References

- Li, Zhang, Jurayj, Wang, Jin, Farajtabar, Nalisnick, Khashabi. *Self-Compacting Language Model Agents*. arXiv:2606.23525v2, 2026. https://arxiv.org/abs/2606.23525
- Apple Machine Learning Research page: https://machinelearning.apple.com/research/self-compacting-language-agents
- Code (search agent): https://github.com/tianjianl/selfcompact
- Related: [logs, notes, wiki and dreaming](/blog/paper-reading/ai-agent/the-components-of-agent-memory-logs-notes-wiki-dreaming), [useful memories become faulty under consolidation](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation)
- Related: [recursive language models](/blog/paper-reading/ai-agent/recursive-language-models-context-as-a-repl-variable), which keep the long text out of the window instead
