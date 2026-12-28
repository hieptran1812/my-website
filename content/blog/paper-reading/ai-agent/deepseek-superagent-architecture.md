---
title: "DeepSeek's dsh-superagent: a router that triages, workers that execute, and proactivity that starts as a log"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How DeepSeek's research prototype splits one long-lived router session from per-ticket workers, which of its limits are code and which are only prompts, and what an observe-mode log can and cannot tell you."
tags: ["paper-reading", "agent", "ai-agent", "proactive-agents", "multi-agent", "coding-agents", "agent-harness", "authorization", "deepseek", "system-design"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "007 Architecture (dsh-superagent repository documentation)"
  authors: "DeepSeek, deepseek-ai/dsh-superagent-prototype (MIT, DeepSeek Harness Team)"
  venue: "Repository documentation of a research prototype, 2026, not peer reviewed"
  url: "https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/007-architecture.md"
---

> [!tldr]
> - **What it is.** `dsh-superagent`, a proactive coding agent for one GitHub repository (optionally plus Feishu chat), published by DeepSeek as a research prototype. The source is developer documentation, not peer reviewed, and not an official DeepSeek product.
> - **The core split.** One long-lived *main Session* routes and triages. Each accepted job gets its own *Executor Session* and directory.
> - **The most useful idea.** Work nobody asked for is admitted only through written rules, and the default mode, `observe`, records "would accept" instead of acting.
> - **Where it is thin.** Several boundaries are prompt text rather than code, workers run shell commands without approval, and the documents I read report no measurement of any kind.

The repository's [philosophy document](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/000-philosophy.md) states the goal in one line: "Take as little human attention as possible, and give as much value as possible." The architecture tries to make that sentence enforceable.

A warning about provenance. The [README](https://github.com/deepseek-ai/dsh-superagent-prototype) calls this research code "for reference only" and says it differs from DeepSeek's internal version and from an article, *Exploring Super-agent Design*, that I have not read. I read the repository's documents and parts of the source, and did not run it.

## The problem: a proactive agent has two very different jobs

A *proactive* agent watches a stream of events (issue comments, CI results, chat messages) and sometimes decides one deserves work. Triage is frequent, short and mostly ends in "no"; it should be hard to trick and unable to do damage. Execution is rare, long and needs a checkout, a shell and the right to push. If one session does both, a long build blocks the inbox and every piece of chatter lands in the context of the agent editing code.

The design is a chain of named objects. A **Source** produces immutable **Triggers**, which group into **Threads**. An **Eval** judges a batch. If it accepts, it creates a **Ticket** with a **Mandate** (why the work is allowed and how far it may go), and an **Assignment** hands the Ticket to an Executor. Results return through a **Channel**.

![Domain flow from the repository's 001 document: a Source feeds Threads, Threads feed Eval and subscribed Tickets, and Tickets are assigned to an Executor that reports through a Channel](/imgs/blogs/deepseek-superagent-architecture-fig1.webp)

Above is the repository's own diagram from `docs/001-domain.md`, rendered to an image (MIT license). A *batch* leaving Thread goes to Eval, which may create work; a *subscription fan-out* goes straight to existing Tickets with no Eval. Much of the safety behaviour lives in that difference.

## Technique 1: a deterministic gate before any model

**The problem.** If a model decides who may give it orders, a persuasive comment can promote its own author. So put a doorman who checks names in front of the judge who reads the letter.

**The mechanism.** Eval has two layers. The first, the *gate*, is ordinary code over facts the Source supplies: who sent the message, whether it addresses the agent (a mention or a direct message), and where it arrived. The result is one of three values: `explicit` request, `inferred` candidate, or not admitted. For a human message that does not fall under the follow-up rules, it reads a small *admission table*.

Writing $s \in \{\text{listed}, \text{unlisted}\}$ for the sender and $a \in \{0,1\}$ for "addresses the agent", the default gate is:

$$
G(s,a)=\begin{cases}
\text{explicit} & s=\text{listed},\ a=1\\
\text{inferred} & s=\text{listed},\ a=0\\
\text{ignore} & s=\text{unlisted}
\end{cases}
$$

The first line is fixed. The other three cells are settings, per scope, and unaddressed messages are only receivable where the Source is configured to read everything. A team can, for a dedicated support chat, set "unlisted but addressed" to `explicit`, which lets anyone there request work.

![Two by two admission grid of sender listed or not by message addressing the agent or not, each cell showing its default of ignore, inferred or explicit and which other settings are offered](/imgs/blogs/deepseek-superagent-architecture-1.webp)

Two extra rules matter. Bots never make explicit requests: a bot on the Source's bot list can at most create an inferred candidate. And when a person's follow-up on a Thread that already has a Ticket does go through the gate (Technique 4 shows that many do not), it is treated as `explicit` if they are on the list and `inferred` if they are not (and inferred is dropped when the accept mode is `off`).

**When it breaks.** The gate trusts the Source's idea of identity; which Trigger fields to trust is listed as an open question.

## Technique 2: assessment, then log-only proactivity

**The problem.** An `inferred` candidate is a guess that someone wants something done. Acting on a wrong guess costs a pull request nobody asked for.

**The intuition.** A good new hire first tells you what they *would* have done.

**The mechanism.** The main Session itself assesses the candidate. There is no separate evaluator, and the prompt tells it not to delegate. It sees a bounded window: the first five thread messages and five on either side of the trigger, with long messages cut, and it can read more on demand. Its answer must include a judgement for every enabled rule, matched or not, plus a `direction` record. The source code turns that answer into an outcome. A candidate is accepted only if all of this holds:

$$
\text{accept} \iff \underbrace{I \land (B \neq \text{undetermined}) \land \lnot D}_{\text{direction settled}} \ \land\ |M| \ge 1 \ \land\ E \ \land\ (m = \text{auto})
$$

Here $I$ is `implementation_requested`, $B$ is `target_basis` (specified, existing standard, or undetermined), $D$ is `requires_design_decision`, $M$ is the matched rules, $E$ is quoted intent evidence and $m$ is the accept mode, which matters only for inferred candidates. Explicit requests skip this predicate and are routed directly.

The model supplies $I$, $B$, $D$ and $M$. The prompt calls these semantic judgments, "not proof supplied by the schema". The code enforces the *shape* of the argument and the mode, not its truth.

![Accept mode matrix: explicit requests work in off, observe and auto, while an inferred candidate stops at the start in off, is assessed and only logged as would accept in observe, and can create a Ticket in auto](/imgs/blogs/deepseek-superagent-architecture-2.webp)

**A worked example.** The admission prompt itself supplies one. In a thread about a screenshot of this project, someone writes "this button label is odd", and someone else replies "just 'Save' would do".

1. Suppose the sender is listed and nobody mentioned the agent. The gate admits the message as `inferred`.
2. The router reads the window. The thread targets this project, the second message gives a concrete replacement, and no design question is left. $I$ is true, $B$ is specified, $D$ is false.
3. Assume the router matches the default "Copy fixes" rule, so $|M| = 1$.
4. In `observe`, the Decision is recorded as ignore with `would_accept: true` and a proposal (title, scope, worktree name). Nothing is sent to anyone.
5. In `auto`, the same answer creates a Ticket, a worker, and a one-sentence acknowledgement.

The contrasting case from the same prompt: "maybe our app should show unread counts like theirs" is a preference about another product, not a request, so it is ignored.

![Two chat messages about a button label are admitted as inferred, pass three checks, then only produce a would accept log entry in observe mode or a Ticket, worker and acknowledgement in auto mode, while a wish about another app is ignored](/imgs/blogs/deepseek-superagent-architecture-3.webp)

Out of the box, proactivity is very narrow. The two default rules cover copy fixes (typos, punctuation, translations) and local visual fixes with a specified target or existing standard. The assessment prompt adds a ceiling rules can only narrow: a small internal change, with no new behaviour or cross-module redesign.

**When it breaks.** Observe mode is a log of decisions, not an evaluation. Three gaps follow from the documented behaviour.

- **It is not a dry run of the system.** Explicit requests execute for real in every mode. Observe says nothing about how workers behave on inferred work, because no inferred work runs.
- **The negatives are uneven.** A candidate whose card obviously touches no rule may be ignored straight from the card. That Decision is marked `ignoredFromCard` and carries no per-rule judgement.
- **There are no labels.** The documents describe no field where a person marks a "would accept" as right or wrong, and no threshold for switching to `auto`. The advice is to review the recorded Decisions and switch when they look right. You can estimate precision by hand from the log. Recall is harder, because you would have to re-read everything that was ignored.

## Technique 3: a router that stays free, workers that do the work

**The problem.** The triage loop must keep responding while code is being written, so it works like a dispatcher who never climbs the pole.

**The mechanism.** The main Session uses a preset called `dsh-superagent-router` and has 14 application tools for reading, routing, managing Tickets, assessing, replying and saving settings. Each Executor Session, named after its Ticket, has 6: read, acknowledge, report, mark a thread unrelated, follow a thread for context, and hand a message back, on top of its file, shell and web tools.

Responsiveness is engineered rather than hoped for. In the router, shell commands and job waits return after 5 seconds, and a guard refuses `sleep`, shell timeouts above 30 seconds and job waits above 5. Reports arrive on their own, so waiting only delays incoming candidates. A worker's foreground commands also move to the background after 5 seconds, so new messages reach it at its next step.

Concurrency is counted in *worker slots*, 3 by default (1 to 16 configurable). There is one extra slot reserved for a person's message or a status request, so a queue of new launches cannot lock a human out of continuing existing work.

![Floor plan with one router room holding 14 application tools on the left and per-Ticket worker rooms with 6 application tools each on the right, three normal slots and a dashed extra slot for people, with short reports flowing back](/imgs/blogs/deepseek-superagent-architecture-4.webp)

What flows back is deliberately small: report summaries are capped at 600 characters, ordinary progress stays on the Ticket, and the router is told not to turn a short request into a work plan.

**When it breaks.** The router is one context and one failure domain, and its restraint is partly voluntary: it still has `bash` and `read`, and the architecture document says "avoiding code reads is a prompt rule, not a tool restriction". Read-only assessment is likewise an instruction, not a sandbox.

## Technique 4: authority as a record, and subscriptions that carry none

**The problem.** Once a job exists, more messages arrive on its thread. Which of them may change what the agent does?

**The mechanism.** A Mandate is immutable and records the policy version, scope, strength, matched rules, sender and how the message arrived. A wider scope needs a new Ticket. Only three operations change a Mandate: accept creates it, a person's stop withdraws it, and failed revalidation revokes it.

A Ticket *subscribes* to threads, and every message there, including from bots and CI, reaches its worker as context without passing the gate and without granting authority. A person's message on the Ticket's own thread belongs to that worker to decide: handle it within scope, or hand it back once for fresh routing.

An ended Ticket keeps its Mandate. A person's comment on its thread resumes the same work with no new Eval, "regardless of who sent it" (a Ticket that a person stopped receives nothing). Before resuming, the Mandate is revalidated against today's policy. For example, a proactive Mandate dies if the mode is no longer `auto` or its rule was disabled. An explicit follow-up Mandate passes.

Policy changes are gentle with running work: they notify affected Tickets but do not immediately revoke Mandates. Flipping `auto` back to `observe` is therefore not a kill switch. Stop withdraws a Mandate; pause halts dispatch and replies but not a running turn.

**When it breaks.** "Context grants no authority" is true in the data model, yet the context still enters a model that holds a shell. A comment from any account on a subscribed thread is delivered to the worker. Whether it is obeyed depends on the worker reading its prompt and Mandate correctly. This is the classic prompt injection surface, and I found no measurement of it in the repository documents I read.

## Technique 5: one writer per state, and side effects as stored rows

**The problem.** A restart mid-job must not send a reply twice or forget a queued job, so the design writes to the ledger first and acts second.

**The mechanism.** The `Engine` class is the only writer of Triggers, Threads, Decisions, Tickets and Assignments, and its methods are synchronous transactions over one SQLite file. External work (assessment, launch, input delivery, relays, replies) is queued as an *effect* row inside the same transaction and runs only after commit, with one row per kind and key.

![Class dependency graph from the repository's architecture document: the Engine sits between Source plugins, session tools, HTTP routes, the Store, Policy, the assessor, the executor and the outbox, with Effects writing to the Store](/imgs/blogs/deepseek-superagent-architecture-fig2.webp)

Above is the repository's diagram from `docs/007-architecture.md`. A failed relay or input delivery is retried after

$$
d_k = \min\left(2^{k},\, 60\right)\ \text{seconds}
$$

for attempt $k$, while replies and transiently failed launches start at 5 s and cap at 300 s, with three such retries for a launch.

Eval has its own clock. It starts when the candidate *reaches* the router, so queueing time does not count, and it defaults to $T = 120$ s (30 to 600 configurable). Two expiries requeue the triggers and the third records `unavailable`, so a candidate that never gets answered consumes

$$
3T = 360\ \text{s}
$$

of deadline time at the default, plus delivery waits. A pause moves deadlines later by its length.

![Three Eval attempts whose 120 second clock starts only after delivery, the third expiry recorded as unavailable, with smaller bars showing a pause extending the deadline and the 30 to 600 second range](/imgs/blogs/deepseek-superagent-architecture-6.webp)

**When it breaks.** A restarted worker gets a note telling it to check git history and GitHub before repeating an outside action, so that safeguard is the model reading a note. Nothing deletes old records yet either.

## What is enforced, and what is only asked

The most transferable exercise here is to sort every "the agent will not" into code or prompt.

| Limit | Where it lives |
| --- | --- |
| Allowed lists, admission table, rules, Mandates | Code (host) |
| `observe` mode cannot create inferred work | Code |
| Worker tool calls refused after the Ticket ends | Code |
| Router wait and `sleep` limits | Code (tool guard) |
| Router does not read code | Prompt |
| Assessment stays read-only | Prompt |
| Auto-merge only under 200 changed lines with required approvals | Prompt (no merge logic in the host) |
| Blocked commands | Wrapper, defeated by calling an absolute path |
| Ticket directory isolation | Convention, not a security boundary |

![Four solid bricks for code-enforced limits such as the gate and Mandates stop arrows, while four dashed planks for prompt or convenience limits such as read-only assessment and blocked commands let arrows pass](/imgs/blogs/deepseek-superagent-architecture-5.webp)

Executor Sessions run commands without approval as the operator's OS user, so assume the machine and its credentials are reachable by whatever text reaches a worker, and add isolation. An independent action reviewer is one layer, with [limits of its own](/blog/paper-reading/ai-agent/action-monitors-for-coding-agents).

## Results: there are none, and that matters

The documents give no benchmark, deployment statistics, proactive precision, token cost or single-session comparison. The architecture document lists tests for domain rules, queues, sources and panel, which check the behaviour of the code, not the quality of the router's judgement. I did not run them.

So what you can take away is *structure*, not performance. The split and the `observe` default are visible in the source. Whether the split saves attention or tokens, whether assessment reliably rejects unsettled requests, and whether the system resists injected instructions are all unmeasured.

## Critique

**What is strong.** *Context* and *authority* are cleanly separated: anything may inform a job, only a recorded Mandate authorizes it. `observe` with a structured "would accept" record is a sensible rollout pattern, and the document names its own soft spots.

**What is weak.** The router is traffic controller and judge at once, with no second opinion and no measured error rate. Enabling `auto` rests on someone reading logs. Unsandboxed workers make every softer boundary matter more. And the published code was adapted, so it may not reflect what DeepSeek runs.

**The missing ablation** is one session against the split, on the same event stream, counting wrong acceptances, missed requests, latency and tokens. Multi-agent splits add their own coordination failures, which [MAST](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast) catalogues; [ProAgent](/blog/paper-reading/ai-agent/proagent-harnessing-on-demand-sensory-contexts-for-proactive-llm-agent-systems) covers another proactive design.

**What would change my mind** about calling this a pattern sketch rather than a proven design: a few weeks of observe-mode Decisions from a real repository, labelled by maintainers, with precision and missed-request rates, plus an injection test that posts hostile comments on subscribed threads and records what workers do.

If you build something similar, copy three things: a gate that never reads the argument, an immutable record of why each job is allowed, and a log-only mode for unrequested work. Then add the sandbox.

## References

- [007 Architecture](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/007-architecture.md), deepseek-ai/dsh-superagent-prototype (research prototype documentation, not peer reviewed; MIT license, Copyright 2026 DeepSeek Harness Team).
- Companion documents in the same repository: [001 Domain model](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/001-domain.md), [002 Authorization](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/002-authorization.md), [003 Execution](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/003-execution.md), and `prompts/admission.md`, `prompts/dispatch.md`, `src/policy.ts`.
- Related on this blog: [Action monitors for coding agents](/blog/paper-reading/ai-agent/action-monitors-for-coding-agents), [Why do multi-agent LLM systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast), [ProAgent](/blog/paper-reading/ai-agent/proagent-harnessing-on-demand-sensory-contexts-for-proactive-llm-agent-systems).
