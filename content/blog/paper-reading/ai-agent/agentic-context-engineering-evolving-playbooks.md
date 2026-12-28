---
title: "ACE: Agentic Context Engineering and the Case for Playbooks That Only Grow by Small Edits"
date: "2026-12-28"
description: "How ACE keeps an agent's memory from collapsing by splitting the work into Generator, Reflector and Curator, merging small deltas with plain code, and what its numbers do and do not show."
tags: ["paper-reading", "agent", "ace", "context-engineering", "agent-memory", "self-improving-agents", "prompt-optimization", "reflection", "llm"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models"
  authors: "Qizheng Zhang, Changran Hu, Shubhangi Upasani et al."
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2510.04618"
---

> [!tldr]
> - **What it claims.** An agent improves without weight updates if its context is an itemized *playbook* that grows through small edits, not a prompt that an LLM rewrites wholesale.
> - **Why it matters.** Full rewrites can destroy memory. In the paper's case study, one step took a context from 18,282 tokens to 122.
> - **Headline numbers.** On AppWorld with DeepSeek-V3.1, offline ACE averages 59.4 against 42.4 for plain ReAct, and 57.2 without ground-truth labels.
> - **Where it fails.** Without a trustworthy feedback signal the playbook can fill with bad advice: online FiNER without labels scores 67.3 against a base of 70.7.

This reading uses arXiv v3 (29 March 2026), whose page header says ICLR 2026. Numbers come from that PDF, and derived ones are marked as mine.

## The problem: two ways a context gets worse

**Context engineering** means improving a model by changing what goes into it (instructions, strategies, remembered facts) while leaving the weights alone. For an agent that calls APIs over many turns, this is where lessons such as "this endpoint is paginated" live.

The paper names two failure modes in existing methods.

**Brevity bias** is the pull of prompt optimizers toward short, generic instructions. A one-line instruction can score well on a validation set while dropping the tool-specific detail an agent needs on the next task.

**Context collapse** is what happens when an LLM is asked to rewrite its whole accumulated memory at every step. As the memory gets long, the model summarizes harder, and detail disappears. The paper shows this with Dynamic Cheatsheet, a method that maintains a memory of reusable strategies.

![Figure 2 from Zhang et al. (2026): context tokens over 80 adaptation steps with a sharp collapse after step 60](/imgs/blogs/agentic-context-engineering-evolving-playbooks-fig2.webp)

*Figure 2 of the paper. The context grows to 18,282 tokens at step 60, scoring 66.7, then falls to 122 tokens and 57.1 at the next step. The no-context baseline is 63.7.*

So the collapsed memory is not merely less useful than before. It scores 6.6 points below having no memory at all (my subtraction). The plot also shows a smaller drop around step 20, though this is one run of one method.

![A to-scale comparison of the context before and after one full rewrite, with an illustrative append-only alternative](/imgs/blogs/agentic-context-engineering-evolving-playbooks-2.webp)

The drop is 99.3% of the tokens (my arithmetic). The third bar is illustrative, not measured.

## The idea: a playbook and three roles

A good on-call runbook is not retyped from memory after each incident. Someone adds an entry, or marks an old one as wrong.

ACE (Agentic Context Engineering) does the same with three LLM roles around one shared document.

![Figure 4 from Zhang et al. (2026): the ACE loop of Generator, Reflector and Curator around the context playbook](/imgs/blogs/agentic-context-engineering-evolving-playbooks-fig1.webp)

*Figure 4 of Zhang et al. The Generator attempts a query using the playbook, the Reflector turns the trace into insights (optionally over several rounds), and the Curator emits delta items that are merged back.*

- The **Generator** solves the task with the playbook in its context and produces a **trajectory**: reasoning, code, tool calls.
- The **Reflector** reads the trajectory and whatever feedback exists, then says what went wrong or right and why.
- The **Curator** turns that diagnosis into a few new entries. It never regenerates the playbook.

The merge itself is ordinary non-LLM code. That is the load-bearing decision: the component that can forget things is never given write access to the whole memory.

In the main experiments all three roles are the same model, DeepSeek-V3.1 in non-thinking mode, so that no knowledge flows from a stronger teacher. The batch size is 1, and both Reflector rounds and offline epochs are capped at 5.

## Technique 1: itemized bullets and delta updates

### The structure

The playbook is a list of **bullets** grouped into sections. Each bullet has metadata (a unique ID and counters for how often it was marked helpful or harmful) and content (one strategy, domain concept or failure mode). In my notation:

$$
C_t = \{\, b_i = (\text{id}_i,\ h_i,\ m_i,\ s_i) \,\}_{i=1}^{n_t}
$$

Here $C_t$ is the playbook after $t$ adaptation steps, $n_t$ is the number of bullets, $h_i$ and $m_i$ are the helpful and harmful counts, and $s_i$ is the text.

![Figure 3 from Zhang et al. (2026): an excerpt of an ACE playbook for AppWorld with three sections](/imgs/blogs/agentic-context-engineering-evolving-playbooks-fig3.webp)

*Figure 3 of the paper, a partial AppWorld playbook. Entries are concrete: resolve identities from the phone contacts app, a `defaultdict` snippet for grouping songs, a checklist for failed logins.*

### The mechanism

One adaptation step runs like this.

1. The Generator answers the query and reports which bullet IDs it relied on.
2. The Reflector tags those bullets as `helpful`, `harmful` or `neutral` and writes a diagnosis with a "key insight".
3. The Curator returns JSON operations. In the appendix prompts, the only operation offered is `ADD`, with a section name and content.
4. Code assigns fresh IDs, appends the new bullets and updates counters on the old ones.

Writing $\Delta_t$ for the new bullets and $g_{t,i}, r_{t,i} \in \{0,1\}$ for whether bullet $i$ was tagged helpful or harmful at step $t$:

$$
C_{t+1} = \{\, (\text{id}_i,\ h_i + g_{t,i},\ m_i + r_{t,i},\ s_i) : b_i \in C_t \,\} \;\cup\; \Delta_t
$$

The text $s_i$ on the right is the same as on the left. No step in this equation can shorten an old entry.

### A worked example

The bullets below are invented for illustration, though they echo lessons in the paper's prompts. The agent has three. On the next task it uses the first correctly, and it follows the second into a bug: it fetched only ten pages.

![A three-bullet playbook before and after one delta merge: two counters change and one bullet is appended](/imgs/blogs/agentic-context-engineering-evolving-playbooks-1.webp)

The first bullet's helpful count goes from 2 to 3. The second gets a harmful mark. The Curator adds a fourth bullet saying to loop until the page comes back empty. Note what did *not* happen: the wrong `range(10)` advice is still there. It now carries a harmful count, and whether it is ever removed depends on the refinement step.

### Why it helps, and the cost argument

A rewrite must re-emit the whole memory every step. If each step adds about $d$ tokens, a rewriter outputs about $td$ tokens at step $t$, while a delta method outputs about $d$. Over $T$ steps:

$$
\underbrace{\sum_{t=1}^{T} t\,d = \frac{d\,T(T+1)}{2}}_{\text{full rewrite}} \qquad \text{versus} \qquad \underbrace{T\,d}_{\text{delta}}
$$

With an illustrative $d = 300$ and $T = 60$, that is 549,000 output tokens against 18,000. This is a toy model of mine, not a measurement, and it assumes the rewriter keeps everything, which is exactly what it fails to do.

The *reading* cost is not reduced: every Generator call still ingests the full playbook.

## Technique 2: grow-and-refine

A memory that only appends will fill with near-duplicates: five wordings of "paginate properly". **Grow-and-refine** is the housekeeping pass. New bullets are appended, existing ones are updated in place, and a de-duplication step compares bullets through **semantic embeddings** (vectors that sit close together when two texts mean similar things).

It can run proactively after each delta, or lazily only when the context window is exceeded. The paper does not give the similarity function, the merge rule or how counters drive pruning. A natural reading, and it is my assumption, is a threshold rule:

$$
\text{merge}(b_i, b_j) \quad \text{if} \quad \text{sim}\big(e(s_i), e(s_j)\big) \ge \tau
$$

where $e(\cdot)$ is the embedding model and $\tau$ a threshold. The appendix sweeps a "deduplication threshold" of 50%, 70% and 90% on FiNER, a financial tagging task, and gets 77.0, 73.9 and 78.6 against a base of 70.7. The paper calls this mild, but a 4.7 point, non-monotonic spread suggests noise or a more complex rule.

A second sweep varies the maximum context length that triggers pruning: 10K, 50K and 100K tokens give 78.6, 78.4 and 78.3. On this task, a playbook capped ten times tighter loses nothing.

## Technique 3: a separate Reflector, and repeated passes

Dynamic Cheatsheet already curates a memory. ACE's addition is to make diagnosis its own role. The reasoning is that one prompt asked to both judge a trace and edit a document does neither well. The Reflector may refine its insight over several rounds, and offline adaptation may visit the same training queries for several **epochs**.

The feedback the Reflector sees is the important part. Depending on the setting it gets ground-truth code or answers, unit test reports, or only execution signals such as whether the code ran. The paper reports both "with GT labels" and "without".

Reflection rounds have a sweet spot in the appendix sweep on AppWorld test-normal: 1, 3, 5 and 10 rounds average 61.3, 65.8, 67.6 and 65.2.

## Results

**AppWorld** is a benchmark of agent tasks over simulated apps (email, files, payments). TGC and SGC are task and scenario goal completion, reported on a normal and a challenge split. The "average" column is the mean of the four.

| Method (DeepSeek-V3.1) | Labels | Test-normal TGC / SGC | Test-challenge TGC / SGC | Average |
|---|---|---|---|---|
| ReAct | none | 63.7 / 42.9 | 41.5 / 21.6 | 42.4 |
| ReAct + ICL, offline | yes | 64.3 / 46.4 | 46.0 / 27.3 | 46.0 |
| ReAct + GEPA, offline | yes | 64.9 / 44.6 | 46.0 / 30.2 | 46.4 |
| ReAct + ACE, offline | yes | 76.2 / 64.3 | 57.3 / 39.6 | **59.4** |
| ReAct + ACE, offline | no | 75.0 / 64.3 | 54.4 / 35.2 | 57.2 |
| ReAct + Dynamic Cheatsheet, online | no | 65.5 / 58.9 | 52.3 / 30.8 | 51.9 |
| ReAct + ACE, online | no | 69.6 / 53.6 | 66.0 / 48.9 | **59.5** |

**Offline** playbooks are built on training tasks, then frozen. **Online** ones update after answering each test task.

**Domain benchmarks.** FiNER labels tokens in financial filings with one of 139 entity types. Formula asks for numerical reasoning over financial data.

| Method (DeepSeek-V3.1) | Labels | FiNER | Formula |
|---|---|---|---|
| Base model | none | 70.7 | 67.5 |
| MIPROv2, offline | yes | 72.4 | 69.5 |
| GEPA, offline | yes | 73.5 | 71.5 |
| ACE, offline | yes | **78.3** | **85.5** |
| ACE, offline | no | 71.1 | 83.0 |
| ACE, online | yes | 76.7 | 76.5 |
| ACE, online | no | 67.3 | 78.5 |

The appendix adds DDXPlus medical diagnosis, where ACE goes from 75.2 to 90.2 (GEPA reaches 76.4), and BIRD-SQL, where ACE scores 52.9 overall against a base of 47.8 and GEPA's 52.2.

### Where the headline averages come from

The abstract says +10.6% on agents. I could reproduce it, and the recipe is worth knowing. Offline ACE is first averaged over its labelled and unlabelled rows, giving 58.3. That sits 12.3 points above ICL and 11.9 above GEPA. Online ACE sits 7.6 above Dynamic Cheatsheet. Then:

$$
\frac{12.3 + 11.9 + 7.6}{3} = 10.6
$$

So "10.6%" is a mean of three gaps in **percentage points**, not a relative improvement. The finance figure of 8.6% matches the mean of the paper's offline gap (10.9) and online gap (6.2), which is 8.55.

Units are not uniform elsewhere. The appendix says removing delta updates costs 11.7% TGC and 27.8% SGC. Those are *relative* drops: 76.2 to 67.3 is 8.9 points, and 64.3 to 46.4 is 17.9 points.

### The leaderboard comparison

The paper compares against IBM CUGA, then first on the public AppWorld leaderboard (September 2025) with a 60.3 average using GPT-4.1. Offline ACE's 59.4 is close. On test-challenge, online ACE's 66.0 / 48.9 beats CUGA's 57.6 / 48.2 as shown in the paper's leaderboard snapshot. On test-normal it trails, 69.6 / 53.6 against 73.2 / 62.5. The paper's own footnote says CUGA is rough context, not a controlled baseline.

### What the ablations say

![Horizontal bars of AppWorld average score for ReAct, Dynamic Cheatsheet and ACE variants](/imgs/blogs/agentic-context-engineering-evolving-playbooks-3.webp)

Removing both the Reflector and multi-epoch training still gives 55.1. That is 12.7 of the 17.0 point offline gain, about three quarters (my division). Adding the Reflector with one epoch gives 56.8, and the full method 59.4. The Reflector is worth 1.7 points here, smaller than the spread in the dedup sweep.

The larger effect is the delta update itself. On test-normal, the average of TGC and SGC is 56.9 without incremental updates and 70.3 with them, against 53.3 for ReAct. It is the strongest ablation in the paper.

Online, warm-starting from an offline playbook lifts the average from 56.1 to 59.5.

### Cost

| Comparison | Latency (s) | Rollouts or dollars |
|---|---|---|
| AppWorld offline, GEPA | 53,898 | 1,434 rollouts |
| AppWorld offline, ACE | 9,517 | 357 rollouts |
| FiNER online, Dynamic Cheatsheet | 65,104 | \$17.7 |
| FiNER online, ACE | 5,503 | \$2.9 |

The reductions check out: 82.3% and 75.1% against GEPA, 91.5% and 83.6% against Dynamic Cheatsheet.

The appendix token accounting on AppWorld shows 39.3M input tokens for ACE adaptation against 204.1M for GEPA. About 68% of GEPA's total is validating candidate prompts (139.1M, my division). That appendix run uses 1 epoch and 1 reflection round for ACE, lighter than the 5-and-5 ceiling behind the accuracy tables.

One thing does not reconcile. The same appendix table lists 2,075 adaptation rollouts for ACE and 1,455 for GEPA, which is 42.6% *more*, while the main-text table says 357 against 1,434. The paper does not define the two counts in a way that explains the gap, so I would not quote "75% fewer rollouts" without that caveat.

At inference the playbook is not free. ACE uses 58.6M input tokens in evaluation against GEPA's 27.0M, 117% more. The paper's answer is prompt caching: in a GPT-5.1 study, 91.8% of input tokens were cache hits, cutting billed input cost by 82.6%. Those two figures are consistent with cached tokens costing a tenth of fresh ones:

$$
(1 - 0.918) + 0.918 \times 0.1 = 0.174 = 1 - 0.826
$$

That is a price argument. The playbook still occupies the context window.

## How sensitive is it to bad feedback?

The authors inject a deliberately harmful Reflector every $X$ steps during offline FiNER adaptation.

![FiNER accuracy when a harmful Reflector fires every X steps, against the base model line](/imgs/blogs/agentic-context-engineering-evolving-playbooks-4.webp)

At every fifth step the playbook still reaches 76.1. Only corruption at every step drops it to 66.7, below the 70.7 base. A weaker Reflector (GPT-OSS-120B) gives 76.6 against 78.3.

Read this narrowly: with labels, the other steps still carry correct signal. The harder case is no labels at all, and there the main tables already show damage: online FiNER falls to 67.3, and Dynamic Cheatsheet falls to 68.3 (FiNER) and 62.5 (Formula). Labels do not always help, though: online Formula scores 78.5 without them and 76.5 with them.

Gains also depend on the model: Llama-3.3-70B-Instruct on FiNER gains only 1.1 to 2.4 points.

## Critique

**What is strong.** The diagnosis is concrete and the fix is structural. Making old text immutable to the LLM is a guarantee, not a prompt instruction that a model may ignore. The ablation without incremental updates supports it, the harmful-Reflector stress test is more than most memory papers attempt, and the authors report the settings where ACE loses to the base model. The playbook is also plain text you can audit and delete from.

**What is weak.**

- **No variance.** I found no seeds, standard deviations or confidence intervals in the PDF. Run-to-run movement appears to be large: the 5-round row of the reflection sweep gives 72.6 / 62.5 on test-normal, while the headline offline run, also capped at 5 rounds, gives 76.2 / 64.3. The paper does not say what differs.
- **Refinement is under-specified.** The embedding model, merge rule and use of the counters in pruning are not stated in the text. The counters are the most distinctive part of the data structure and no ablation isolates them.
- **Brevity bias is not tested directly.** There is no experiment that holds the method fixed and varies only playbook length. GEPA and ACE differ in much more than length.
- **Online comparisons mix ingredients.** The best online AppWorld row includes an offline warmup, which Dynamic Cheatsheet's row does not mention. Without it ACE scores 56.1, a 4.2 point lead instead of 7.6.

**What would change my mind.** If a full-rewrite method with a hard rule against shrinking (reject any rewrite that loses entries) matched ACE on AppWorld across several seeds, then the gain would come from retaining text, and the three-role machinery would be mostly optional. Conversely, a run over thousands of tasks where accuracy stays flat or rises as the playbook passes 100K tokens would convince me that grow-and-refine holds up at scale. The collapse plot covers only 80 steps.

## What I would take from it

If you maintain an agent's memory today and an LLM rewrites it in place, change that first. Store entries with IDs, let the model propose operations, and apply them in code. That part is cheap, needs no new model, and is the best-supported idea in the paper.

Then decide where your feedback comes from. Unit tests and execution errors are what make the unlabelled AppWorld numbers work. If your only signal is the model's opinion of its own answer, the FiNER result says the playbook can make things worse, so log the counters and review what is being added.

For a neighbouring approach that evolves whole prompts instead, see [GEPA](/blog/paper-reading/large-language-model/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning).

## References

- Zhang, Hu, Upasani et al., [Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618), arXiv:2510.04618v3, ICLR 2026.
- Code: [github.com/ace-agent/ace](https://github.com/ace-agent/ace), as listed in the paper (I did not inspect it).
- [GEPA: reflective prompt evolution](/blog/paper-reading/large-language-model/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning)
- [DeepCode: open agentic coding](/blog/paper-reading/ai-agent/deepcode-open-agentic-coding)
