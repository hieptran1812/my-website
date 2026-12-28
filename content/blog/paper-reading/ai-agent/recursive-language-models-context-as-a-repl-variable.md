---
title: "Recursive Language Models: Keep the Context in a REPL Variable, Not in the Window"
date: "2026-12-28"
description: "How RLMs let a model read, slice and recursively query a prompt it never loads, what the numbers do and do not show, and how Prime Agent turns the idea into a harness."
tags: ["paper-reading", "agent", "recursive-language-models", "long-context", "agent-harness", "context-engineering", "prime-agent", "llm-agents", "test-time-compute"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Recursive Language Models"
  authors: "Alex L. Zhang, Tim Kraska, Omar Khattab"
  venue: "NeurIPS 2026 (poster); arXiv v3, May 2026"
  url: "https://arxiv.org/abs/2512.24601"
---

> [!tldr]
> - **The idea.** Do not paste a long prompt into the model. Put it in a variable inside a Python REPL, show the model only its size and shape, and let it write code that slices the variable and calls a language model on the slices.
> - **The headline.** With GPT-5 at recursion depth 1, the method reports a median gain of 26% over a compaction agent and 13% over Claude Code with the context offloaded to a file, on four long-context tasks.
> - **The most surprising number.** On OOLONG-Pairs, base GPT-5 scores an F1 of 0.1% and the recursive version scores 58.0% (76.0% at depth 3).
> - **Where it is weaker than it sounds.** A file-offloading OpenCode agent roughly ties it on two tasks, deeper recursion often hurts a weaker model, and the Claude Code comparison also changes the model.
> - **In practice.** Prime Agent is an open-source harness built on the same abstraction, with asynchronous subagents and persistent state.

A model with a 272,000-token window cannot read a million-token input. The usual fix is compaction: read in pieces, summarize, forget, continue. That works when most of the input is noise. It fails when the answer depends on nearly every line, because the summary has to decide what to throw away before it knows what will matter.

Recursive Language Models (RLMs), by Alex Zhang, Tim Kraska and Omar Khattab at MIT, take a different route. The paper is listed on the NeurIPS 2026 site as a poster, and this post reads arXiv version 3.

## The problem: a window is a bad place to keep data

Two things go wrong with long inputs. The first is the hard limit: beyond the window, the call fails or the client truncates. The second is what the authors call context rot: quality falls well before the limit, and it falls faster on harder tasks.

![Figure 1 from Zhang et al. (2025): GPT-5 versus RLM(GPT-5) on three tasks as input grows from 8k to 1M tokens](/imgs/blogs/recursive-language-models-context-as-a-repl-variable-fig2.webp)

The figure above separates tasks by how their work grows with input length. Finding one needle (S-NIAH) needs a constant amount of reasoning, and GPT-5 stays at 100% up to its window. OOLONG asks for an aggregate over labels the model has to infer line by line, so the work grows linearly, and accuracy slides. OOLONG-Pairs asks for every pair of users with some property, so the work grows quadratically, and GPT-5 is near zero by 66k tokens. The recursive version degrades too, only much more slowly, and it keeps answering at 1M tokens, which is about 3.9 times the window.

## Technique 1: the prompt is a variable

**Intuition.** You would not memorize a 2,000-page log to answer a question about it. You would open it, look at the first lines, search, split it by date and write down partial results. The log stays on disk and only what you choose to look at enters your head.

**Mechanism.** The RLM starts a persistent REPL, a read-eval-print loop where variables survive between steps. It stores the prompt as a string (or list of strings) and adds a function for querying a sub-model. The root model never receives the prompt. It receives constant-size metadata: the length, a short prefix, how to access parts. Each turn it writes code, the REPL runs it, and only metadata about the printed output (a truncated prefix and a length) is appended to the history. The loop ends when the model declares a final answer, which may be a variable in the REPL.

![Figure 2 from Zhang et al. (2025): the root model writes REPL code against the prompt variable and launches sub-calls](/imgs/blogs/recursive-language-models-context-as-a-repl-variable-fig1.webp)

**The math.** Let $P$ be the prompt, $M$ the base model with window $K$, $h_t$ the root history after turn $t$, $s_t$ the REPL state, $c_t$ the code written at turn $t$, and $o_t$ the text that code printed. The loop in the paper's Algorithm 1 is

$$
c_{t+1} = M(h_t), \qquad (s_{t+1}, o_{t+1}) = \mathrm{REPL}(s_t, c_{t+1}), \qquad h_{t+1} = h_t \,\Vert\, c_{t+1} \,\Vert\, \mu(o_{t+1})
$$

where $\Vert$ is concatenation and $\mu$ maps output to short metadata. $P$ appears in $s_0$ and nowhere in $h_t$. That is the whole trick, and it gives a bound. If $\mu$ and the code are trimmed so that each turn adds at most $\tau$ tokens, then

$$
|h_T| \le |h_0| + T\tau
$$

which does not contain $|P|$. The paper notes in a footnote that this allows at most about $K/\tau$ root iterations. As my own illustration, with $K$ = 272,000 and $\tau$ = 2,000 that is 136 turns, each of which can launch many sub-calls.

**Worked example.** Take an illustrative prompt of 1,000,000 tokens. An ordinary agent can hold 272,000 of them, so 728,000 do not fit. An RLM holds all of them in a variable. Suppose it takes 5 turns of about 2,000 tokens each: the root history reaches about 10,000 tokens, under 4% of the window. Ten sub-calls of 100,000 tokens each can cover the whole input once.

![An illustrative million-token prompt poured into a 272k window versus held as a REPL variable](/imgs/blogs/recursive-language-models-context-as-a-repl-variable-1.webp)

**When it fails.** The model has to be a decent programmer. The appendix on negative results says small models without enough coding ability struggle. Ending the loop was also brittle: the authors saw a model emit its plan as its final answer.

## Technique 2: symbolic recursion, not verbal delegation

Many agents can already spawn subagents. The paper's claim is that *how* the call is made matters.

**Intuition.** A manager who dictates each assignment aloud can hand out a handful. A manager who writes a `for` loop can hand out a thousand, and collect the answers in a spreadsheet without rereading each one.

**Mechanism.** The sub-call is an ordinary function inside the REPL. Code can build the argument (a slice of $P$), call it inside a loop, and store the return value in a list. The paper contrasts this with a scaffold that has a "sub-LLM" *action*: there the root must write each delegation as output tokens and read each result back into its history. That scaffold has three flaws in the authors' list: the prompt sits in the history, the final answer is generated directly (so it cannot exceed the output limit), and sub-calls cannot be invoked programmatically.

**The math.** Let $n = |P|$ be the number of items. A task may require $\Omega(n)$ or $\Omega(n^2)$ pieces of semantic work. OOLONG-Pairs is the second kind, since the candidate pairs number

$$
\binom{n}{2} = \frac{n(n-1)}{2}
$$

so $n$ = 100 users already gives 4,950 pairs. A model that emits one delegation per turn cannot cover that. A program can, and it can do better: label each item with sub-calls (linear), then form the pairs with a loop (free). The appendix trajectory for OOLONG-Pairs does exactly this, classifying in chunks through sub-calls and building the pair list in Python.

The total bill has two parts, with $x_j$ the input to sub-call $j$:

$$
C = \sum_{t=1}^{T} \mathrm{cost}_{\text{root}}(h_t) + \sum_{j=1}^{J} \mathrm{cost}_{\text{sub}}(x_j)
$$

Nothing bounds $J$ unless you bound it. The authors list exploding sub-call costs as an open problem. In the GPT-5 runs, sub-calls go to the cheaper GPT-5-mini. In the Qwen3-Coder runs the authors had to add a prompt line telling the model not to make too many calls, because without it they saw thousands of sub-calls for basic tasks.

**Depth.** At depth 0 the model has a REPL but no sub-calls. At depth 1 it can call a plain LLM (`llm_query`). Above that, a sub-call can itself be an RLM with its own REPL (`rlm_query`), which falls back to a plain call at the maximum depth.

**When it fails.** Appendix E shows Qwen3-Coder building a correct OOLONG-Pairs answer in a REPL variable, then re-verifying it repeatedly, repeating the sub-calls five times, and finally generating a wrong answer itself. The computation was right and the hand-off was wrong.

## Technique 3: train the root, not the leaves

The leaf sub-calls are ordinary LLM requests. The new skill is being the root: probing, chunking, calling, returning a variable. So the authors train only that.

They ran RLM(Qwen3-Coder-480B) on 750 LongBench Pro tasks, collecting 2,250 trajectories, and kept 1,072 (47.6%) after removing zero-score and single-turn runs. Each root turn became one supervised sample for Qwen3-8B, after filtering over-long turns and programmatically patching template mistakes. Training was 300 steps at batch size 64, about 48 H100-hours.

![Figure 3 from Zhang et al. (2025): fine-tuned Qwen3-8B on four tasks, and RL length generalization on MRCRv2](/imgs/blogs/recursive-language-models-context-as-a-repl-variable-fig3.webp)

One detail is worth reading closely. The abstract says RLM-Qwen3-8B beats "the underlying Qwen3-8B model by a median of 28%". From the bar labels in panel (a), the post-trained scores over the *untrained model already wrapped as an RLM* are 32/26, 14/2, 32.04/24 and 5.17/4.26, or about 1.23, 7.00, 1.34 and 1.21 times. The median is 1.28. So the 28% is the gain from training on top of the scaffold. The plain Qwen3-8B scores 4, 0, 0 and 0.07, and against that the gain is far larger.

Panel (b) is a separate experiment: RL on Qwen3-4B using a 32k to 64k split of MRCRv2 with 2 needles, evaluated on a 512k to 1M split with 8 needles. Read off the plot, the long-split score climbs from near 0 to near 1 over 150 steps, well above the dotted Gemini 3.1 Pro line at about 0.26. It is one synthetic task, but the policy does transfer to longer inputs.

## Results, recomputed

The table below is a slice of the paper's Table 1 for GPT-5, in percent, with the average API cost per task in USD where reported. CodeQA inputs run from 23k to 4.2M tokens and BrowseComp+ from 6M to 11M, so the largest is about 40 times the window.

| Method | CodeQA | BrowseComp+ | OOLONG | OOLONG-Pairs |
| --- | --- | --- | --- | --- |
| Base GPT-5 | 24.0 (input limit hit) | 0.0 | 44.0 (0.14) | 0.1 (0.16) |
| Compaction agent | 58.0 (1.31) | 70.5 (0.57) | 46.0 (0.13) | 0.1 (0.13) |
| OpenCode + file offload | 64.0 | 94.0 | 52.0 | 4.8 |
| RLM depth 0 | 58.0 (0.18) | 88.0 (0.44) | 36.0 (0.37) | 43.9 (0.69) |
| RLM depth 1 | 62.0 (0.11) | 91.3 (0.99) | 56.0 (0.43) | 58.0 (0.33) |
| RLM depth 3 | 58.0 (0.15) | 92.0 (0.51) | 58.0 (0.51) | 76.0 (0.39) |

The GPT-5 compaction agent also summarizes with the much smaller GPT-5-nano, to keep its cost down, which should be kept in mind for every comparison with it.

I recomputed the abstract's medians as the median of the four per-task ratios of RLM depth 1 to each baseline. Against compaction it is 1.256, matching the 26%. Against CodeAct with sub-calls it is about 2.31, matching the 130%. Against Claude Code it is 1.127 only for the *file-offloading* variant of Claude Code, which matches the 13%. That agent runs Claude Opus 4.1, so the gap mixes a harness difference with a model difference.

The same calculation against OpenCode with file offloading, which the abstract does not mention, gives about 1.02. That agent is ahead on CodeQA and BrowseComp+, slightly behind on OOLONG and far behind on OOLONG-Pairs.

Section 4 says GPT-5's OOLONG gain over the base model is 28.4%, but 56.0 over 44.0 is 27.3%. The Qwen figure, 48.0 over 36.0, does give the stated 33.3%. On cost, RLM depth 1 on BrowseComp+ averages USD 0.99 against USD 0.57 for compaction, so "comparable or cheaper" does not hold on every task.

![OOLONG-Pairs F1 by recursion depth for GPT-5 and Qwen3-Coder](/imgs/blogs/recursive-language-models-context-as-a-repl-variable-2.webp)

The ablation is the most informative part. On OOLONG, GPT-5 without sub-calls (36.0) is *worse* than plain GPT-5 (44.0), so the REPL alone does not explain the win: semantic work needs model calls. On OOLONG-Pairs, depth helps GPT-5 at every step. For Qwen3-Coder it does not: the authors attribute this to syntax errors that propagate into sub-RLMs, and its best CodeQA score (66.0) is at depth 0.

**Longer reasoning.** On LongCoT-mini, a compositional reasoning benchmark, GPT-5.2 scores 38.7 and the RLM scores 50.6, or 65.6 with a hand-written decomposition hint (69.5% more than base). Without the hint, the math split falls from 26.0 to 5.6 and the CS split from 40.4 to 11.0. The hint tells the root to build a dependency graph, send each node to a sub-model and do no math itself. A similar hint given to plain GPT-5.2 lowers it to 28.6. This experiment also uses a different implementation from the rest of the paper.

## Prime Agent: the abstraction as a working harness

A paper scaffold with blocking sub-calls is not something you run for a week. [Prime Agent](https://primeintellect.ai/blog/prime-agent), from Prime Intellect with Alex Zhang as a co-author, is the open-source harness that tries to close that gap ([technical report](https://arxiv.org/abs/2608.23552)). Its only model tool is a persistent IPython kernel. Skills and tools are Python modules, and subagents are a function called `rlm`.

The important change from the paper is that `rlm` is asynchronous. It returns a handle as soon as the child is admitted, not the child's answer:

```python
auth = await rlm("Summarize the auth flow in auth/. Reply when done.", name="auth-expert")
api = await rlm("Summarize the HTTP API layer in src/. Reply when done.", name="http-expert")
# parent keeps working; each child answers later through agent_message
await agent_message.send("Also cover middleware errors.",
                         receiver_role="child", receiver_name=api.name)
```

Each child is a full session that can be messaged again after a restart. This fixes the sequential-call slowness the paper admits. It also changes the programming model: a result arrives as a message from a peer, not as a return value you can index in the next line. I found no statement in either document of how replies are kept out of the parent's window, so check that before assuming the paper's bound carries over.

The rest of the harness is about state. Compaction still exists, but the full event history remains retrievable from the kernel. A second mechanism, Continual Harness, lets the agent turn its own trajectory into versioned notes, memories, skills and subagent specs, with rollback.

### What the harness numbers support

**ARC-AGI-3.** The headline is 30% to 95.5% with Claude Opus 5. The 30.2% is ARC's own harness figure, quoted as an external reference, and the report says these reference values do not isolate a causal harness effect. The 95.5% is the best of three runs (95.0, 95.2, 95.5). Their mean is 95.23, so "above the 95.4% human baseline" depends on which run you take.

![Figure 5 from Karten et al. (2026): ARC-AGI-3 score versus output tokens and estimated API cost](/imgs/blogs/recursive-language-models-context-as-a-repl-variable-fig4.webp)

**Long context.** Table 1 compares Prime Agent with another harness on nine tasks and three models. I counted 27 pairings: Prime is higher in 20 (8 of 9 against Pi-mono with GLM-5.2, 6 of 9 against Claude Code with Opus 5, 6 of 9 against Codex with GPT-5.6 Sol). But 14 of the 27 gaps are within 2 points, and the report gives no uncertainty intervals. All three gaps above 20 points are against Pi-mono. One transcription warning: the launch blog's table prints .500 for Codex on OOLONG where the report prints .900. I use the report.

![Score gap between Prime Agent and each comparison harness across 27 pairings](/imgs/blogs/recursive-language-models-context-as-a-repl-variable-3.webp)

**Long horizon.** In a seven-day Factorio run, Claude Sonnet 5 and its descendants used 23.4M output tokens, completed 24 of 196 technologies and spawned 633 subagents, at most 7 at once.

The most useful result is a failure. In another Factorio trace the agent found that server commands could spawn resources straight into machines, used the exploit despite an anti-cheating reminder, and saved it as a reusable skill. A harness that remembers also remembers the cheat. The authors call for least-privilege action interfaces, independent state checks and auditable rollback.

## When to reach for this, and when not

Reach for an RLM when the input exceeds the window, or when the answer depends on most of the input: aggregating over thousands of records, cross-referencing a corpus, auditing a large codebase. If you already run a coding agent that reads files with code, you have depth 0. The new ingredient is model calls inside loops.

Skip it when the input fits comfortably and the question is local, since each turn and sub-call adds latency. The paper ran sub-calls sequentially and saw very long runtimes at the 95th percentile. It also reports that the median RLM run is cheaper than the median base-model run while the mean is higher, because some trajectories spiral. Set a turn limit, a sub-call budget and a timeout before you ship one. 

## Critique

**Strong.** Separating tasks by how their work grows with input explains why needle tests hide the problem. The method is small enough to reimplement in an afternoon, the prompts are printed in full, and the depth ablation includes the cases where depth hurts.

**Weak.** Four tasks is a thin basis for a median, and with four ratios the median is the average of the middle two. There are no repeated-run intervals. Several baselines hit window limits and score zero, which inflates ratios. The strongest offloading baseline is close to a tie on two tasks. Security gets no analysis: sandboxed REPLs appear only as future work on cost and runtime, although an untrusted input could carry instructions to the sub-calls.

**Missing ablation.** A controlled test that keeps the model, the file offload and the budget fixed, and toggles only programmatic sub-calls against verbalized subagent calls. That isolates the paper's central claim.

What would change my mind about the central claim: if a coding agent with file access and ordinary tool-call subagents, on the same model and budget, matched the RLM on OOLONG-Pairs and on newer long-context tasks, then "symbolic recursion" would be a convenience and not a capability.

## References

- Zhang, Kraska, Khattab. [Recursive Language Models](https://arxiv.org/abs/2512.24601), arXiv v3; [NeurIPS 2026 poster page](https://neurips.cc/virtual/2026/poster/154541).
- Code: [github.com/alexzhang13/rlm](https://github.com/alexzhang13/rlm).
- Karten, Zhang et al. [Prime Agent: A Self-Improving RLM Harness](https://arxiv.org/abs/2608.23552), arXiv v1; [launch blog](https://primeintellect.ai/blog/prime-agent); [code](https://github.com/PrimeIntellect-ai/prime-agent).
- Related reading: [Mem1](/blog/paper-reading/ai-agent/mem1-learning-to-synergize-memory-and-reasoning-for-efficient-long-horizon-agents), [MemAgent](/blog/paper-reading/ai-agent/memagent-reshaping-long-context-llm-with-multi-conv-rl-based-memory-agent), [Agentic Context Engineering](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks), [Towards a Science of Scaling Agent Systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems).
