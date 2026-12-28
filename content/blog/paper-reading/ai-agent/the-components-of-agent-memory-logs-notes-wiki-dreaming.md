---
title: "The components of agent memory: logs, notes, wikis and dreaming"
date: "2026-12-28"
description: "A close reading of Anthropic's research post on agent memory: the four-layer hierarchy, what dreaming does to it, and which of the reported numbers can carry weight."
tags:
  [
    "paper-reading",
    "agent",
    "agent-memory",
    "dreaming",
    "context-engineering",
    "llm-agents",
    "anthropic",
    "knowledge-wiki",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "The components of agent memory"
  authors: "Lance Martin (Anthropic)"
  venue: "Anthropic research post, 2026 (company publication, not peer reviewed)"
  url: "https://www.anthropic.com/research/components-of-agent-memory"
---

> [!tldr]
> - **What it claims.** Agent memory has layers: raw transcripts, notes the model writes, representations such as wikis, and a small block of text injected into every session. An offline process called *dreaming* moves knowledge between them and fixes it.
> - **Why it matters.** It gives a shared vocabulary for design choices that most agent builders make by accident: when to write, what to load, what to verify later.
> - **Most surprising result.** Telling Claude Opus 5 to "record only failures" cut its benefit from memory from 0.264 to 0.030 in mean reward.
> - **Where it is weak.** This is a company post about the company's own models, not peer reviewed. Several results are single runs, and no method is released in enough detail to reproduce the headline figures.

An agent that works across many sessions loses whatever it learned unless something wrote it down, and writing it down means guessing now what a later session will need. Anthropic's post [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory), written by Lance Martin and dated November 6, 2026, is an engineering essay with evaluations, not a paper, and it has not been peer reviewed. Every number below comes from its text or figures, or is arithmetic on them. For the academic side, see [the survey of memory in AI agents](/blog/paper-reading/ai-agent/memory-in-the-age-of-ai-agents-a-survey).

## What counts as memory here

Memory, in the post, is knowledge the model gains from experience, keeps between sessions, and saves as context it can read later. Weight changes, in-context learning and compaction (summarizing older turns to continue one long task) are excluded. So memory is always something a later session reads, which makes it inspectable: you cannot diff a weight update against a transcript, but you can diff a note.

## The four layers

![Figure 1 from Anthropic (2026): the memory hierarchy, from transcripts at the bottom to injected context at the top, with dreaming moving information upward and between layers](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-fig1.webp)

Read the figure from the bottom. Each layer is smaller, more processed and more likely to be read than the one below it.

The post opens with a biological analogy: the hippocampus captures experience quickly, and during sleep it replays and distills it into the neocortex. It is a picture, not evidence.

The engineering idea is simpler. Writing during a task is immediate but made with partial information. Writing afterwards costs extra compute but can see how things turned out. The post credits researchers at Letta and UC Berkeley with *sleep-time compute*, using idle time to reorganize context, and calls this kind of process *dreaming*.

## Layer one and two: writing notes in the moment

Writing a note is a prediction that a pattern will recur, or that a later session can rely on a fact without rechecking it. Mechanically it is plain: Claude gets a folder it can read and write, and nothing else persists.

### The database task

The first test is one task from Continual Learning Bench (CL-Bench) 1.0: answer 30 questions by querying a database, see the correct answer after each one, and optionally write something down. Each question starts in a fresh session, so the folder is the only way question 12 can help question 13.

Define the gain from memory as the difference between two mean rewards, where reward is between 0 and 1:

$$
g = \bar{r}_{\text{memory}} - \bar{r}_{\text{stateless}}
$$

Here $\bar{r}_{\text{memory}}$ is the average score over the 30 questions with the persistent folder and $\bar{r}_{\text{stateless}}$ is the same without it. A second quantity, which the post does not report, is the share of the available headroom that memory captured:

$$
h = \frac{g}{1 - \bar{r}_{\text{stateless}}}
$$

The denominator is how many points were left to win.

![Figure 3 from Anthropic (2026): CL-Bench database task, mean reward with and without a memory store for six Claude models, plus running means over 30 questions](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-fig3.webp)

| Model | Stateless | With memory | $g$ | $h$ |
| --- | --- | --- | --- | --- |
| Opus 5.5 | 0.655 | 0.838 | 0.183 | 0.53 |
| Sonnet 5.5 | 0.644 | 0.833 | 0.189 | 0.53 |
| Opus 5 | 0.564 | 0.828 | 0.264 | 0.61 |
| Opus 4.7 | 0.383 | 0.700 | 0.317 | 0.51 |
| Sonnet 5 | 0.306 | 0.610 | 0.304 | 0.44 |
| Sonnet 4.6 | 0.330 | 0.364 | 0.034 | 0.05 |

The raw gain makes Opus 4.7 look like the best memory user. Headroom share puts Opus 5 first, and shows the two 5.5 models doing about as well as Opus 4.7 from a much higher starting point.

The folder contents are the more interesting part. Sonnet 4.6 left files of untested guesses. Opus 4.7 consolidated one reference document and marked facts checked or unconfirmed. Sonnet 5 marked answers confirmed after grading and corrected wrong ones. Opus 5 was the first to close the loop (failure, theory, test, validated rule): most entries held a rule, how it knew the rule was true, earlier answers and warnings about traps.

### The game: what is worth remembering

The second test is Pokémon Red, with a memory folder available from the start of each run. The post compares one run each of Claude Sonnet 3.7 and Claude Fable 5, both around 10,000 steps in (the figure says step 9,989).

![Figure 4 from Anthropic (2026): two treemaps of the Pokémon memory directories at the same scale, area showing characters of memory](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-fig4.webp)

Sonnet 3.7 had written 413 files and 977,930 characters in 225 folders, and held one badge. Fable 5 had 10 files and 43,406 characters, and held four. That is 41 times fewer files and about 22.5 times less text. The average file was also bigger for Fable 5, roughly 4,300 characters against 2,400.

The diagnosis: much of what Sonnet 3.7 stored, such as money or map position, is printed on the screen every turn and goes stale. Fable 5 stored goals, plans and tested rules, for example, after seven failed Poké Balls on a Magikarp, "If 3+ balls fail in a row, VARY the timing". My paraphrase of the rule: **do not store what you can re-read for free**.

These are single runs of two very different models. A better player earns more badges under almost any memory policy, so folder size is a symptom at least as much as a cause.

## Steering: say what memory is for, not how to use it

On CL-Bench the baseline instruction was only that a memory folder exists. The post then added one specific writing rule per experiment and measured how the gain changed.

![Figure 5 from Anthropic (2026): left, Sonnet 4.6 with a refined instruction; right, change in memory gain under a record-only-failures rule](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-fig5.webp)

The "record only failures" rule changed the gain by $-0.234$ for Opus 5, $-0.150$ for Opus 4.7 and $-0.020$ for Sonnet 4.6. Against the gains in the table above, this is what was left:

![Memory gain on the database task under the general instruction versus the record-only-failures rule, drawn to scale](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-1.webp)

Opus 5 kept $0.030$ of $0.264$, about 11%. Opus 4.7 kept $0.167$ of $0.317$, about 53%. Sonnet 4.6 went from $0.034$ to $0.014$, on a single run that had little to lose. A plausible reading, mine and not tested in the post, is that confirmed successes are half the knowledge base: a rule you verified is a success record.

The opposite intervention helped the weakest model. Sonnet 4.6 often did not read its own files and did not test its theories. Prompting it to read before answering and then test explicitly moved it from 0.364 to 0.641, a factor of 1.76 (the post says "nearly doubled"). The post also reports that Sonnet 5, unprompted, read memory before answering 9 times out of 10, and Sonnet 4.6 under half the time.

The figure's footnotes matter. The 0.641 comes from 3 runs with a standard deviation spanning roughly 0.50 to 0.78. The Opus 5 reference line is from 16 runs, most other arms from 3, and the Sonnet 4.6 failures-only arm from 1.

So explain the purpose to a strong model and let it choose, and spell out read and verify steps for a weak one. A rule about *what to write* hurt; a rule about *when to read and test* helped.

## Dreaming, job one: correcting notes

A note that is wrong at birth gets trusted forever, because a later session has no reason to doubt it. Dreaming checks notes against the transcripts, which record what actually happened.

The example is Mt. Moon, a cave entered from the west and exited to the east, with a one-way ledge near the entrance. Claude used the PokéCenter building as a landmark and wrote down, wrongly, that it was on the east side. Walking out, it announced that Mt. Moon was behind it and marked it done. It then walked off the ledge, and concluded it had merely overshot.

![One memory note's life: written wrongly in session, checked against the transcript during dreaming, rewritten before the next session](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-3.webp)

![Figure 7 from Anthropic (2026): the same ledge under the uncorrected note and under the note corrected by dreaming](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-fig7.webp)

With the corrected note, Claude went back into the cave and reached Cerulean City. The post's progress chart marks that at action 1,935. With the uncorrected note it fell back three times, wrote that it would stop rather than keep looping, was told to continue by an automatic reply, and walked back to Pewter City. A run with no memory also never got there.

This demonstrates a mechanism and barely estimates an effect: one scenario, chosen because the note was wrong, one run per arm. It does show the transcript held enough to catch the error. The claim was also checkable against positions; a note like "this customer prefers short replies" has no ledge to fall off.

## Dreaming, job two: building a wiki

A wiki, in the post's sense, is a set of pages Claude writes, one subject each, linked to each other and to other notes. The links act as a map, so a later session can walk to the relevant page instead of searching everything.

The scaling test uses internal documents from Stainless, a software company Anthropic acquired in May: about 350,000 files and roughly 420M tokens, so about 1,200 tokens per file on average. The evaluation is 25 questions with graded criteria. Opus 5 agents explored, wrote and corrected pages, merged duplicates and checked claims against sources, over 128 sessions that coordinated through a shared log.

![Figure 10 from Anthropic (2026): graded criteria met as the dreaming budget grows from 2M to 128M tokens, with example wikis after 2 and 128 sessions](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-fig10.webp)

The x axis is a log scale of dreaming *budget*, 1M tokens per session, and the figure says it is not measured spend. Wiki alone rises from 13% to 48%. From 2M to 128M is six doublings, so the average slope is

$$
\frac{48 - 13}{\log_2(128 / 2)} = \frac{35}{6} \approx 5.8 \text{ points per doubling}
$$

The points look close to a straight line, which means each extra 6 points cost twice as much dreaming as the previous 6. The curve has not flattened at 128M, and the post does not show what happens past it.

The comparison that matters for a builder is against plain search:

| Setup | 2 sessions | 128 sessions |
| --- | --- | --- |
| Wiki only | 13% | 48% |
| Search tool only (no wiki) | 53% | 53% |
| Search tool and wiki | 54% | 61% |

The wiki alone never catches search. Together they gain 8 points over search at 128M of budget, and 1 point at 2M. The post also reports that the combination saved about 20,000 tokens per question. If the build really cost its full 128M budget, recovering that in tokens alone takes

$$
N = \frac{128{,}000{,}000}{20{,}000} = 6{,}400 \text{ questions}
$$

That is a rough bound of my own. It ignores price differences between token types, the accuracy gain (which may be the real point), and maintenance. Still, a wiki is an investment that needs heavy reuse.

The two example graphs also grow denser: 103 pages and 766 links after 2 sessions (about 7 links per page), 222 pages and 12,893 links after 128 (about 58). The post does not say whether that density helps navigation.

## When a wiki helps and when it does not

![Figure 11 from Anthropic (2026): graded criteria linked to the source documents needed to meet them, for a task where the wiki helped and one where it did not](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-fig11.webp)

On a set of 24 questions about a merger, the post reports 87% with the wiki against 73% with search alone on the harder items, described as the red and orange lines. Counting the left panel, I get 15 criteria that need two or more documents and 16 red or orange rows (one needs arithmetic from a single document). The percentages happen to equal 13/15 and 11/15, but the post does not give the denominator or the number of runs, so treat that as an observation.

The counter-example is a legal brief task from the Harvey LAB benchmark. By the figure's own note, one deal overview memo satisfies 31 of the 57 criteria (54%), and only 6 rows need more than one document. The wiki showed no clear gain there. The figure also states that its class labels were assigned by a model, so trust the shape more than any single line.

The reading is intuitive: a precomputed synthesis pays off when answers require synthesis. If the answer sits in one file and text search finds it, a wiki is a detour. On a further LAB task the wiki grew to 68 pages, 255 links and 203 KB from a corpus of 10 documents and 115 KB, 1.77 times the source. It abstracted nothing.

### The overwrite failure

The most transferable lesson in the post is a concurrency bug. While building a wiki for a contracts task, several agents wrote into one shared table of terms. They overwrote each other, and the table summarized poorly. A brief generated from that wiki carried 41 of 57 graded facts (72%). Claude then ran a loop: reflect on the failures, propose an instruction change, rebuild. The new instructions gave each contract its own page with one writer, quoting terms word for word. The count went to 57 of 57.

![57 graded contract facts before and after the wiki-building instructions changed: 16 lost on the shared page, none lost with one page per contract](/imgs/blogs/the-components-of-agent-memory-logs-notes-wiki-dreaming-2.webp)

Two changes were made at once, single ownership and verbatim quoting, so their separate contributions are unknown. The instructions were also tuned against the same graded criteria used for the final score, which makes 100% a training result, not a held-out one. The engineering point survives both objections: parallel writers to one file need ownership or locking, exactly as they would if they were not language models.

A second dreaming pass, in another repair, repointed nine links that led to a missing page, taking one wiki from 38 entries and 225 links to 41 and 278.

## Dreaming, job three: promoting into injected context

The top layer is loaded into every session, so the model need not know to search for it. That is also the hazard: it spends tokens every time, a wrong line repeats everywhere, and the post cites Claude Code documentation that longer instruction files reduce adherence. So dreaming must keep this layer small by moving detail down and leaving links. The example is Claude Code's auto memory, which loads only the first 200 lines or 25 KB of `MEMORY.md` as an index. The post shows no evaluation of promotion, the job with the widest blast radius. For the user's side of this budget, see [the guide to working with AI](/blog/software-development/ai-assisted-development/the-expertise-multiplier).

## Critique

**What is strong.** The layering is a reusable frame, and the post reports where memory did not help, including a wiki larger than its corpus.

**What is weak.** Samples are small: one database task, one Pokémon run per arm, question sets of 24 and 25. Cost appears as a budget, not measured spend. And it may not transfer: every model is Claude, the dreaming budgets are large, and the CL-Bench grader returns the correct answer after each question, which most production agents never get.

**The missing ablation.** Spend the same 128M tokens on something simpler, such as a larger search budget, a retrieval index or one long summary, and compare at equal total cost.

**What would change my mind** about the wiki layer: an equal-cost comparison on held-out questions, over several independent wiki builds, where search plus wiki still wins by more than the run-to-run spread. I would upgrade "dreaming corrects memory" to established if it were run over many notes and reported both errors fixed and correct notes damaged. The post does not report the latter.

## What I would take into an agent build

Keep raw transcripts for later checking. Say what memory is for. Record confirmed successes as well as failures. Measure any wiki against plain search. Give every shared page one writer, and review the injected block like code.

Related approaches: [MemAgent](/blog/paper-reading/ai-agent/memagent-reshaping-long-context-llm-with-multi-conv-rl-based-memory-agent) and [MEM1](/blog/paper-reading/ai-agent/mem1-learning-to-synergize-memory-and-reasoning-for-efficient-long-horizon-agents) train what to carry forward, and [Agentic Context Engineering](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks) curates an evolving playbook.

## References

- Lance Martin, [The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory), Anthropic, November 6, 2026. Company research post, not peer reviewed. Figures 1, 3, 4, 5, 7, 10 and 11 above are Anthropic's, reproduced with attribution for commentary.
- [Sleep-time compute](https://arxiv.org/abs/2504.13171), the Letta and UC Berkeley work the post cites (not read for this article).
- [Continual Learning Bench 1.0](https://continual-learning-bench.com/news/cl-bench-1-0/) and [Harvey LAB](https://github.com/harveyai/harvey-labs), the benchmarks the post uses (not read for this article).
