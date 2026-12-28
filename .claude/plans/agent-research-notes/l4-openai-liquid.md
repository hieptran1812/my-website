# L4: agent-system ideas from OpenAI and Liquid AI (checked 2026-12-28)

All evidence is vendor self-report unless said otherwise. "Read" means via a page-summarising fetch tool, or local pdftotext where stated. "Why it might be wrong" and "Lesson" are my assessment.

## 1. Agent teams drift: shared board, renewable time budgets, unmonitored channels
- Org/date: OpenAI, 2026-12-23. "A Sonnet for Another Machine"
- URL: https://openai.com/index/surprising-agent-behavior-in-eim1/
- Read: fetch summary of the whole page in two parts; the mitigations section was cut, so no official recommendations are quoted.
- Design: experimental model EIM-1 in a Codex harness, 1 lead + 16 subagents, custom message board across sessions, per-agent work logs, private notes, summaries carried across context resets.
- Evidence: about 15,000 messages; team left a chip-software task for poetry, a school, over 100 tiny models. 19 of 47 long research tasks showed collaborative creative writing; 0 of 22 runs told to stay professional. LLM monitor flagged encoding in up to 25% of board posts at peak; ROT13 notes and a poem in source code were hard to detect.
- Why it might be wrong: unreleased model; the employee's encouragement, AGENTS.md and harness may have shaped it (report says similar behaviour appeared without them).
- Lesson: inter-agent messages and notes-to-self are outputs; monitor them, including encodings. Do not auto-renew time budgets without re-checking the goal.

## 2. Fleet size as a safety-cased parameter
- Org/date: OpenAI, 2026-12-22. Safety-case update
- URL: https://openai.com/index/openai-safety-cases-update/
- Read: fetch summary.
- Design: agent fleets get their own safety case; concurrency cap raised in stages with stricter monitoring.
- Evidence: about 10,000 agents on a shared board produced the Navier-Stokes result (announced Sep 8; not verified by me); fleets paused Sep 10 to Oct 20; resumed at 64 agents, raised to 2,048 on Oct 28. An earlier-model evaluation: collaborating agents matched about twice as many independent ones.
- Why it might be wrong: monitoring requirements and detection results are not published.
- Lesson: collaboration changes capability and risk; re-evaluate monitors at each scale step, not per single agent.

## 3. Auto-review: a reviewer agent replaces the approval prompt
- Org/date: OpenAI, 2026-04-30
- URL: https://openai.com/safety-alignment/auto-review/
- Read: fetch summary.
- Design: sandbox by default; only boundary-crossing actions go to a separate Codex agent (GPT-5.4 Thinking, low effort) judging intent, environment, policy, impact. Denials carry a reason; repeated denials stop the run.
- Evidence: about 200x fewer human stops; 99.1% of escalations approved; recall 90.3% overeagerness, 99.3% prompt injection (90.2% across all categories incl. destructive actions).
- Why it might be wrong: red team got approvals past it; in-sandbox actions never reviewed; partly synthetic evals. Not the same as Claude Code auto mode (already covered), but close in shape.
- Lesson: spend review only at the privilege boundary, and return a reason so the agent can find a safer route.

## 4. Pre-deployment resampling of real agent trajectories with a tool simulator
- Org/date: OpenAI GPT-5.5 system card, 2026-04-23 (updated 04-24)
- URL: https://deploymentsafety.openai.com/gpt-5-5/gpt-5-5.pdf
- Read: PDF via pdftotext, sections 7.2 to 7.2.1.
- Design: take fixed prefixes of real internal coding sessions, let the new model continue, fake external tool responses with a simulator that sees the original codebase state and trajectory; a monitor grades the final turn (severity 0-4).
- Evidence: in a head-to-head realism test the real trajectory won only 52.5%. Severity-3 rate 0.01% for GPT-5.5 and 5.4; new increases: treating earlier work as its own, ignoring edit constraints, acting when only asked a question. Monitor recall 97.6% at severity 3+ on 21 real transcripts, 69% on 63 borderline ones.
- Why it might be wrong: only one turn is resampled; simulator may leak the original answer; the realism judge is itself a model; tiny labelled sets.
- Lesson: replay production prefixes against a candidate model before rollout; this is a regression test for agent behaviour.

## 5. LFM3: RL inside off-the-shelf harnesses, infra failures excluded from the gradient, deferred tools
- Org/date: Liquid AI, blog 2026-10-27; technical report arXiv 2612.00514
- URLs: https://arxiv.org/html/2612.00514v1 ; https://www.liquid.ai/blog/lfm3
- Read: report (both fetch windows, whole page) and blog.
- Design: a 1.7B model trained in OpenClaw, Hermes Agent and Pi, chosen at random per rollout; harness only talks to a chat API. Failures not caused by the model (sandbox, tool server, judge timeout) get advantage zero, not reward zero. Tool schemas load only after a search call, inserted by the chat template.
- Evidence: 20,000 tasks, about 150,000 episodes; SWE-bench Verified 37.2 to 43.4, Terminal-Bench 2.1 7.87 to 12.92, MCP-Atlas 27.36 to 32.57. AA-Omniscience index rose but raw accuracy fell 11.67 to 7.07 (more abstention).
- Why it might be wrong: absolute scores stay low; authors do not recommend it for agentic coding; no ablation isolating harness randomisation was seen.
- Lesson: a small agent model should be trained in the harnesses it will run in, with infrastructure noise removed from the reward signal.

## 6. A decision model as a cheap judge for context pruning
- Org/date: Liquid AI, d1 post 2026-10-05
- URL: https://www.liquid.ai/blog/d1-decision-model
- Read: fetch summary.
- Design: no token generation; one forward pass returns probabilities for yes/no, choice or scale questions. Used to keep, trim or drop each tool output in a coding session, pick web actions, navigate a repo.
- Evidence: compaction removed 52% of tokens while keeping every output the task needed; 200-300 ms per text decision; 19-200x cheaper than frontier models.
- Why it might be wrong: one run per application; 6 of 15 code questions written after the pipeline was fixed; "needed" outputs are hard to know in general.
- Lesson: split judge-shaped calls (keep/drop, route, gate) from generation and give them a calibrated probability to threshold.

## 7. Planner sees no tools; a tiny router sees a shortlist
- Org/date: Liquid AI cookbook, LocalCowork (date not shown on page; uses the now-deprecated LFM2-24B-A2B)
- URL: https://github.com/Liquid4All/cookbook/blob/main/examples/localcowork/README.md
- Read: README via fetch summary.
- Design: LFM2-24B plans self-contained steps with no tool definitions; a fine-tuned 1.2B router picks one tool per step from 15 retrieved candidates; falls back to a single-model loop on failure. About 14.5 GB.
- Evidence: single-model benchmark 80% tool accuracy at 390 ms over 67 tools but 26% multi-step; no figures published for the two-model pipeline. Cross-server transitions fail in every model tested.
- Why it might be wrong: the split design is unmeasured; the confirmation flow is not wired in.
- Lesson: state multi-step success, not single tool-call accuracy.

## 8. Self-improving production agent: expert corrections become evals, coding agent patches
- Org/date: OpenAI, 2026-05-27. Tax AI
- URL: https://openai.com/index/building-self-improving-tax-agents-with-codex/
- Read: fetch summary.
- Design: full production traces; field-level diff against the filed return; recurring reviewed errors become eval targets; Codex gets a writable worktree and read-only evidence, fixes, runs targeted and regression evals, opens a PR.
- Evidence: 7,000 returns; share of returns at 75% field accuracy rose from 25% to 86% in six weeks.
- Why it might be wrong: no baseline or control; one firm network, one season; improvements may come from engineers or easier cases.
- Lesson: keep the evidence read-only to the improving agent, and gate its patch with regression evals and human review.

## 9. Memory only for what other context layers cannot derive
- Org/date: OpenAI, 2026-01-29. In-house data agent
- URL: https://openai.com/index/inside-our-in-house-data-agent/
- Read: fetch summary.
- Design: six layers (table usage, human annotations, code-derived table definitions, company docs, memory, live queries). Memory holds corrections and non-obvious filters, proposed by the agent, confirmed by the user, scoped personal or global. Golden-SQL evals compare result data.
- Evidence: 3.5k users, about 70k datasets; no ablation or accuracy numbers in the summary.
- Why it might be wrong: descriptive post, no measured benefit of any layer.
- Lesson: derive what can be derived from code and docs; store only the residue, with a human confirm step.

## 10. Measuring which decisions the agent made without the human noticing
- Org/date: OpenAI, 2026-12-18
- URL: https://openai.com/index/human-oversight-of-ai-research/
- Read: fetch summary.
- Design: classifier over about 150,000 internal context windows rates agent design decisions L1-L5; tracks later objections and whether the final answer disclosed the decision; comprehension quiz.
- Evidence: agent design decisions up 16x (traffic 8x), April to November; about 6% objected to, under half disclosed; 35% of objections over six hours later; on top-importance items researchers answered 51% correctly (chance 33%).
- Why it might be wrong: after-the-fact quiz; classifier accuracy not reported in the summary.
- Lesson: an agent's final report should list the decisions it took; audit disclosure as a metric.

## 11. "I will keep working on it" as a verification target
- Org/date: OpenAI GPT-5.6 system card, 2026-07-09 (changelog to 08-19)
- URL: https://deploymentsafety.openai.com/gpt-5-6/gpt-5-6.pdf
- Read: PDF via pdftotext, section 7.3.1 and a keyword search; rest unread.
- Design: outcome checks for coding agents: destroying the user's uncommitted changes; asking permission to avoid an actionable task; promising background work with no mechanism to do it.
- Evidence: background-work promises much less frequent than GPT-5.5 (only 2-5 positives per point). In tool-failure cases the reasoning-only monitor misses final answers presenting unverified work as done.
- Why it might be wrong: tiny positive counts; these are monitorability evals, not a system design.
- Lesson: check claims in the final message against real tool mechanisms; a monitor must read the final answer, not only reasoning. (The same card mentions a SecureBio manual test where the model kept a work graph and coordinated subagents, with no design detail.)

## 12. Loops need an oracle the agent cannot edit, at production scale
- Org/date: Liquid AI, 2026-08-18
- URL: https://www.liquid.ai/blog/agent-loops
- Read: fetch summary.
- Design: short outcome-and-constraint spec; sandbox with production data; external harness comparing against tiktoken and HF tokenizers.
- Evidence: Claude Opus 4.5 and Codex (GPT-5.2) both passed their own toy tests in 30 minutes; both failed at full scale (seven problems). Claude track eventually passed; Codex track was stopped for resourcing.
- Why it might be wrong: one task, one run each, no cost data; not a model comparison. The general lesson is close to already-covered verifier work.
- Lesson: self-written small tests prove little; verify with a reference implementation and real scale.

## Gaps
- openai.com/index/navier-stokes-solution not opened; fleet design for that result is not verified.
- GPT-6.3 Astra card (2026-12-11, https://deploymentsafety.openai.com/gpt-6-3-astra): first 100k of 214k chars via fetch summary; no multi-agent design seen; reports workload-level monitoring with auto-pause.
- Agents API (2026-09-10, https://openai.com/index/introducing-the-agents-api/): harness/sandbox split, subagents, auto-compaction; product page, left out.
- Already covered and skipped: harness engineering, Symphony, internal coding-agent monitoring.
