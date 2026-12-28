# L2: clever agent system designs from US/UK big tech and frontier labs (mostly 2026)

Compiled 2026-12-28. 21 web searches.

How to read "Read:": pages were opened with WebFetch, which returns a small-model extraction of the page, not the raw text. Re-check any number against the source before quoting it in a post. No full PDFs were read. "Self-report" means the vendor measured its own system with no independent replication. "Why it might be wrong" and "Lesson" are my judgement, not the source's.

## 1. Evidence from scaling agents at Anthropic
- Org: Anthropic (Anthropic Institute). Date: 2026-12-15
- URL: https://www.anthropic.com/institute/scaling-agents
- Read: web page extraction.
- Design: agent teams behind one coordinator that the person talks to; shared work queues (missing lemmas posted to a queue instead of ad hoc messages); one long-running agent that staggers large data pulls; traceable identity per agent, deny-by-default egress, sensitivity compartments.
- Evidence (self-report): team scaling factor in T(N) = W / N^lambda ranged 0.38 to 0.91 over 14 internal tests. 100 vs 10 agents reached 50% of final score about 4.2x faster at 2.5x tokens, and 95% about 10x faster at 1.14x tokens. About a third of October output tokens went to checking. One team filed 61,435 permission requests in a day and added 11 agents to handle the paperwork.
- Why it might be wrong: models, tooling, team size and task mix changed together; task durations are model-estimated; a few case studies.
- Lesson: measure the scaling exponent per task class before adding agents; budget verification and permission traffic as first-class load.

## 2. The components of agent memory ("dreaming")
- Org: Anthropic. Date: 2026-11-06
- URL: https://www.anthropic.com/research/components-of-agent-memory
- Read: web page extraction.
- Design: layers of searchable transcript log, model-written notes, wikis, and a small always-injected index. An offline "dreaming" pass rereads transcripts to fix notes, build or prune wikis and promote facts to the injected layer.
- Evidence (self-report): Stainless corpus (about 420M tokens, 25 questions): wiki-only accuracy 13% to 48% over 128 dreaming sessions; wiki plus search 61% vs search alone 53%. A "record only failures" rule reduced memory gain (Opus 5: -0.234).
- Why it might be wrong: small question sets, several single runs, no clear wiki gain where one document answers; dreaming compute not weighed; a wrong injected note reaches every session.
- Lesson: separate write-time capture from offline consolidation, and tell the model what memory is for rather than prescribing rules.

## 3. Claude Code auto mode
- Org: Anthropic. Date: 2026-03-25
- URL: https://www.anthropic.com/engineering/claude-code-auto-mode
- Read: web page extraction.
- Design: injection probe on tool outputs, plus an action classifier that is "reasoning-blind" (sees user messages and tool calls, not the agent's prose or tool results). Cheap aggressive filter first, reasoning only on flagged actions. Checks at subagent delegation and return. 3 consecutive or 20 total denials escalate.
- Evidence (self-report): false positives 8.5% (stage 1) to 0.4% (full) on 10,000 real actions. False negatives on 52 real overeager actions 6.6% (stage 1) but 17% (full).
- Why it might be wrong: n=52 is tiny; hiding tool results also hides where an identifier came from, so fabricated targets can pass.
- Lesson: deny the judge the actor's persuasion, and report what the second stage costs in misses, not only what it saves in false alarms.

## 4. Monitoring internal coding agents (with the DeepMind AI Control Roadmap)
- Org: OpenAI (2026-03-19); Google DeepMind (2026-06-18)
- URLs: https://openai.com/index/how-we-monitor-internal-coding-agents-misalignment and https://deepmind.google/blog/securing-the-future-of-ai-agents/
- Read: both web pages (extraction). Not the DeepMind technical report.
- Design: a strong model reads the whole trajectory (OpenAI: including chain of thought) within 30 minutes and routes by severity to humans. DeepMind: asynchronous review for reversible actions, synchronous blocking for high-risk ones, permissions widened as behaviour is verified.
- Evidence (self-report): OpenAI: tens of millions of trajectories over five months, about 1,000 moderate alerts, none at top severity; flagged all employee-reported cases. DeepMind: one million tasks analysed; most flags were misinterpretation or overeagerness; no detection rates given.
- Why it might be wrong: no false-negative rate on real traffic; depends on traces staying readable.
- Lesson: match monitor latency to the reversibility of the action.

## 5. AVO on ARC-AGI-3
- Org: NVIDIA. Date: 2026-08-21
- URL: https://developer.nvidia.com/blog/nvidia-avo-reaches-100-on-arc-agi-3-demonstrating-a-frontier-level-general-purpose-architecture-for-long-horizon-autonomous-agents/
- Read: web page extraction.
- Design: an agent replaces the variation step of evolutionary search (inspect, change, test, commit), with persistent memory of attempts and evaluator output, and a separate supervisor that watches for stagnation and redirects it. Built for CUDA kernels, reused for ARC with a new interface.
- Evidence (self-report): public set of 25 environments, 100.00 RHAE, all 183 levels in 6,624 actions with Claude Opus 5 (VISTA reports 7,542). Seven-day kernel run: 500+ directions, 40 committed versions.
- Why it might be wrong: public set only; no ablations; the often quoted "about 30% bare model" figure used a different effort setting and the VISTA comparison is stated not to be a controlled ablation.
- Lesson: a stagnation supervisor plus a committed-results log is a domain-portable loop, but its parts are unproven individually.

## 6. Harness engineering and Symphony
- Org: OpenAI. Dates: 2026-02-11 and 2026-04-27
- URLs: https://openai.com/index/harness-engineering/ and https://openai.com/index/open-source-codex-orchestration-symphony/
- Read: both web pages (extraction). Not the SPEC.md.
- Design: a ~100-line AGENTS.md as a map into versioned docs; architecture invariants enforced by linters whose error text tells the agent how to fix; background cleanup agents. Symphony makes the issue tracker the control plane: one workspace per open issue, dependency graph, no durable database.
- Evidence (self-report): about 1M lines and 1,500 PRs with no hand-written code; time estimated at 1/10. Some teams: 500% more landed PRs in three weeks.
- Why it might be wrong: PR count is not value; the 1/10 is an estimate; one greenfield repo; light merge gates.
- Lesson: keep orchestration state in a system humans already use, and put remediation instructions inside the failing check.

## 7. Mixture of Self-Improving Branches
- Org: Meta per press coverage (affiliations not shown on the arXiv abstract page; press also names Duke and UC Davis). Date: 2026-09-29
- URL: https://arxiv.org/abs/2609.37834
- Read: abstract page only.
- Design: harness self-improvement split into branches, each with its own evolving development subset and proposal policy; branches specialise on cases they solve better, drop cases everyone solves, and a router picks one branch head per input.
- Evidence (authors' own): relative gain over Meta-Harness of 34.8% on Olympiad math, 11.6% on Terminal-Bench 2.0, 3.8% on SWE-bench Lite. Selection used development data only.
- Why it might be wrong: relative gains; extra branches may simply spend more search compute (not checked, PDF unread); not peer reviewed as far as I saw.
- Lesson: specialise and route instead of evolving one global harness.

## 8. Scaling Managed Agents: decoupling brain from hands
- Org: Anthropic. Date: 2026-04-08
- URL: https://www.anthropic.com/engineering/managed-agents
- Read: web page extraction.
- Design: append-only session log, stateless-recoverable harness, and disposable sandboxes behind narrow interfaces. Context lives in the log, outside the window. Credentials never enter the sandbox.
- Evidence (self-report): p50 time to first token down about 60%, p95 down over 90%. No task-quality measurement.
- Why it might be wrong: latency evidence says nothing about agent success.
- Lesson: harness workarounds expire with each model (their context resets did), so keep the harness replaceable and the log durable.

## 9. How much should an agent remember?
- Org: IBM (library and deployment named are IBM's; affiliations not shown on the page). Date: 2026-11-19; page says accepted IAAI 2027
- URL: https://arxiv.org/abs/2611.26361
- Read: abstract page only.
- Design: mine 1 to 3 lessons per episode, consolidate into guidelines with a merge count, inject all or a selected subset.
- Evidence (authors' own, AppWorld): DeepSeek-V3.2 +9.5 points with all 191 guidelines. gpt-oss-120b 39.9% to 51.2% with all 199 but 55.4% with about 29 (mean of two runs).
- Why it might be wrong: one benchmark, few runs, two models quoted.
- Lesson: memory budget is a per-model setting; re-tune it on every model swap.

## 10. SelfCompact
- Org: Apple ML Research with Johns Hopkins (most authors marked JHU). Date: 2026-10, tagged NeurIPS
- URL: https://machinelearning.apple.com/research/self-compacting-language-agents
- Read: Apple publication page, not the paper.
- Design: the model gets a compaction tool plus a short rubric (compact when a sub-task closes; hold off mid-derivation or when stuck). Neither works alone. No fine-tuning.
- Evidence (authors' own): six benchmarks, seven models; up to +18.1 points on math and 5 to 9 on agentic search over no summarisation; matches or beats fixed-interval at 30 to 70% lower per-question cost.
- Why it might be wrong: "up to" headline; baselines beyond fixed-interval unknown from the page.
- Lesson: trigger compaction on task boundaries, not token counts.

## 11. CORPGEN
- Org: Microsoft Research. Date: 2026-02-26
- URL: https://microsoft.com/en-us/research/blog/corpgen-advances-ai-agents-for-real-work
- Read: blog page, not the paper.
- Design: hierarchical daily planning, isolated subagents, tiered memory, reuse of completed trajectories, coordination only through email and Teams.
- Evidence (self-report): at 46 concurrent tasks 15.2% completion vs 4.3% for baselines; experiential learning was the largest step (8.7% to 15.2%). File-based evaluation agreed with humans about 90% vs about 40% for screenshots and action logs.
- Why it might be wrong: 85% of tasks still fail; the page gives both five and six hours for the session.
- Lesson: grade the artifact, not the action trace.

## 12. Ranking Engineer Agent (REA)
- Org: Meta. Date: 2026-03-17
- URL: https://engineering.fb.com/2026/03/17/developer-tools/ranking-engineer-agent-rea-autonomous-ai-system-accelerating-meta-ads-ranking-innovation/
- Read: blog page extraction.
- Design: planner and executor; hibernate while training jobs run and wake on completion; hypothesis and insight database; human approval of plan and GPU budget; runbook for common failures.
- Evidence (self-report): about 2x average model accuracy gain over baseline approaches on six models; three engineers produced proposals for eight models.
- Why it might be wrong: accuracy measure and baseline undefined; early adopters.
- Lesson: for week-long work, the agent should not stay resident; persist state and wake on events.

## Gaps
- Amazon: search surfaced automated-reasoning material only secondhand or without agent-architecture detail; nothing opened, so nothing listed.
- System cards: Anthropic cards with multi-agent sections appeared in search; none opened.
- Opened and left out: Google Agentic RAG (https://research.google/blog/unlocking-dependable-responses-with-gemini-enterprise-agent-platforms-agentic-rag/), Microsoft Memora (https://microsoft.com/en-us/research/blog/memora-a-harmonic-memory-representation-balancing-abstraction-and-specificity), Anthropic source control (https://www.anthropic.com/research/redesigning-source-control), Claude Code Review (https://claude.com/resources/articles/code-review).
