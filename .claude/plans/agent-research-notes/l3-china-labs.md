# Agent system designs from Chinese labs and big tech (checked 2026-12-28)

Method: each URL below was opened with a fetch tool that returns a small-model summary of the page, so numbers and wording need a check against the page before publication. Exception: Kimi K3 was read as extracted PDF text (agent sections only). "Self-report" means the builder measured its own system. None of these is independently replicated as far as I saw.

## 1. DeepSeek "Super-agent": an always-on router that never does the work
- Org: DeepSeek Harness team
- URL: https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/docs/007-architecture.md ; secondary: https://redreamality.com/blog/deepseek-super-agent-router-worker-architecture/ ; https://www.scmp.com/tech/article/3372884/deepseek-unveils-ai-super-agent-coding-race-openai-anthropic
- Date: 2026-10-31 / 11-01
- Read: architecture doc, README summary, SCMP, one explainer. NOT the original DeepSeek essay.
- Design: the main session triages events and replies; one executor session per Ticket does the work and cannot contact people or spawn sessions. The Engine is the only writer of work-item state. Proactive accepts must cite evidence of intent; outside auto mode they are recorded only. The stated bottleneck is human attention (about 3-5 sessions).
- Evidence: per the secondary explainer, a synthetic stream (~300 messages, ~20 requests, fake coding tool): p50 completion 12.4 min, p95 15.7 vs 29.5 for a single session with a neutral subagent prompt; ~3.8x cache-read tokens. Self-report.
- Why it might be wrong: measures latency and delegation, not work quality; labelled a research prototype, "not an official DeepSeek product"; public comments can inject instructions into a fully privileged worker (open problem).
- Lesson: separate the thing that listens from the thing that works, give each only its own tools, and run proactivity in log-only mode first.

## 2. Kimi K3 "Autonomous Execution Tasks": reward from a hidden verifier
- Org: Moonshot AI
- URL: https://arxiv.org/pdf/2607.24653
- Date: July 2026
- Design: training environments with goal, budget, tools and an independent verifier; no reference trajectory. Reward is the verifier's view of final state, not the agent's claim. Anti-hacking: agents isolated from verifiers, public diagnostic verifiers paired with hidden held-out ones, penalties under a limited submission budget.
- Evidence: self-report. In-house Swarm Bench 76.3 (vs 73.2 for the next listed); in-house KAET 83.5 (behind 85.4). One black-box replication curve (Figure 10). No ablation of AET seen.
- Why it might be wrong: benchmarks are the vendor's own, harnesses differ per model, and the contribution of verifier isolation is not isolated.
- Lesson: give the agent a cheap diagnostic check and keep a second check it cannot see; meter submissions.

## 3. MiMo Code: memory written by a side agent, early, then context rebuilt
- Org: Xiaomi MiMo
- URL: https://mimo.xiaomi.com/blog/mimo-code-long-horizon
- Date: 2026 (date not captured)
- Design: sessions are bounded cycles. At ~20/45/70% of budget a separate writer subagent updates structured state files; a new context is seeded from them. Four layers (checkpoint, project, global, SQLite history). A "Goal" verifier runs when the agent tries to stop. "Max Mode": 5 candidate plans, one judge. Periodic Dream (7 days, dedupe) and Distill (30 days, make skills).
- Evidence: self-report. Internal blind A/B, 1,213 pairs: win rate vs Claude Code near 50% under 200 steps, above 65% beyond. Max Mode +10-20% on SWE-Bench Pro at 4-5x tokens. Verifier: false blocks more common than false passes; loops under 0.5%.
- Why it might be wrong: the A/B is bundled (different model and harness); no per-component ablation in the post.
- Lesson: checkpoint before the context degrades, keep the bookkeeping out of the worker's loop, and verify at the stop signal.

## 4. Qwen3.7-Max: Task / Harness / Verifier as swappable parts, and an agent that hunts reward hacks
- Org: Alibaba Qwen
- URL: https://www.alibabacloud.com/blog/qwen3-7-the-agent-frontier_603154
- Date: 2026-05-21
- Design: each training instance is split into Task, Harness, Verifier and recombined to stop harness-specific shortcuts. The model also monitored RL runs, replaying trajectories and adding heuristic rules.
- Evidence: self-report. Over 80+ hours it added 13 rules and flagged 1,618 hacking cases. Separate 35-hour kernel run: 432 evaluations, 1,158 tool calls, 10.0x geomean speedup over Triton reference; rivals 1.1-7.3x.
- Why it might be wrong: no precision/recall for the flagged cases; rivals stopped early, so the comparison is persistence under Alibaba's setup, on Alibaba's chip.
- Lesson: vary harness and verifier independently so behaviour cannot overfit either.

## 5. Qwen3.8-Max: issue tracker as the orchestration state machine
- Org: Alibaba Qwen
- URL: https://www.alibabacloud.com/blog/qwen3-8-max-a-new-bar-for-coding-and-cowork_603421
- Date: 2026-08-03
- Design: requirements become GitHub Issues moving ready -> leased -> active; dispatcher, monitor and watchdog keep it going; merge only after build, unit, E2E and lifecycle checks pass.
- Evidence: self-report. 265 commits, 127 PRs, 151 issues (about 16 days of AI operation; public trace linked). Paper reproduction ~125 hours, AIME24 49.58 -> 52.29.
- Why it might be wrong: activity counts are not quality; "no human help" is unaudited; I did not open the trace.
- Lesson: leases plus a watchdog on an existing tracker give restartable long runs without a custom scheduler.

## 6. MiniMax M2.7: keep-or-revert loop on its own scaffold
- Org: MiniMax
- URL: https://www.minimax.io/news/minimax-m27-en (also https://arxiv.org/abs/2605.26494, abstract only)
- Date: 2026-03-18
- Design: analyse failures, plan, edit harness code, evaluate, compare, keep or revert; round-level memory file plus self-critique.
- Evidence: self-report. 100+ iterations, ~30% gain on an internal eval set. MLE-Bench Lite average medal rate 66.6% (below the cited Opus-4.6 75.7 and GPT-5.4 71.2).
- Why it might be wrong: internal eval, no held-out split or keep/revert criterion stated.
- Lesson: keep/revert is the minimum; without a held-out set it measures fit to the eval.

## 7. Yunque DeepResearch: memory keyed by sub-goal, supervisor triggered by failure
- Org: Tencent (BAC)
- URL: https://arxiv.org/html/2601.19578
- Date: 2026-01-27
- Design: finished sub-goals fold into (rounds, goal, tool log, summary) units; only the active one keeps raw traces. The supervisor acts on detected failures (malformed calls, loops), prunes the bad trace and replans, instead of reflecting on a schedule.
- Evidence: self-report with ablations. No memory: BrowseComp -10.4 (to 52.1), GAIA -0.9. No supervisor: GAIA -8.7, BrowseComp-ZH -10.5.
- Why it might be wrong: incomplete ablation table; no token or latency analysis; with Kimi K2 Thinking one score drops slightly.
- Lesson: compress at task boundaries, and delete failed traces rather than summarising them.

## 8. SearchSwarm: delegation has to be trained, and briefs need structure
- Org: Tsinghua, Peking U, Ant Group, Renmin U
- URL: https://arxiv.org/html/2606.09730
- Date: June 2026 (v2 2026-08-09)
- Design: depth-1 subagents; each brief states purpose, what is established, uncertain, ruled out; main agent keeps all direction decisions; reports carry inline URLs it can re-visit.
- Evidence: authors' own. 200-question BrowseComp subset with DeepSeek V3.2: 47.7 baseline, 50.0 tool only, 57.7 full harness. Harness without fine-tuning on Tongyi DeepResearch never called the subagent tool. 30B model 68.1 BrowseComp.
- Why it might be wrong: subsets, LLM judge, small margins over prior 30B work (68.1 vs 67.9). I read the first 100k of 144k characters.
- Lesson: the brief is the interface; require checkable citations in the return.

## 9. HarnessX / AEGIS: typed harness parts evolved behind a no-regression gate
- Org: "Darwin Agent Team"; Xiaomi attribution comes from VentureBeat, not from the arXiv text I read
- URL: https://arxiv.org/html/2606.14249
- Date: 2026-06-12
- Design: Digester -> Planner -> Evolver -> Critic propose typed edits with change manifests; only deterministic checks ship them, including a "seesaw" check rejecting edits that break previously solved tasks.
- Evidence: authors' own. +14.5% average over 15 model-benchmark pairs, 14 improved; up to +44% (weakest model).
- Why it might be wrong: the paper states held-out generalisation was not evaluated. Gains still dipped mid-run (SWE-bench 63.6 -> 50.9 by round 5).
- Lesson: let LLMs propose, let deterministic checks decide; still hold tasks out.

## 10. InternAgent-1.5: procedural memory distilled from failures
- Org: Shanghai AI Laboratory
- URL: https://arxiv.org/html/2602.08990
- Date: 2026-02-09
- Design: generation, verification and evolution subsystems; three memories (procedural lessons, per-experiment episodes, idea graph with novelty score).
- Evidence: authors' own. GAIA ablation of procedural memory only: 82.42 -> 86.06, tool calls 22.69 -> 18.52.
- Why it might be wrong: other two memories have only qualitative evidence; discovery claims not checked by me; read first 100k of 163k characters.
- Lesson: store distilled procedures, not raw trajectories.

## 11. GLM-5.3: replacing pattern-matching anti-cheat with an inspecting LLM
- Org: Z.ai
- URL: https://huggingface.co/zai-org/glm-5.3
- Date: 2026-08-14 (per press coverage)
- Design (evaluation hygiene, not an agent architecture): LLM inspection for external API use where pattern checks gave false positives; rules plus LLM judge on NL2Repo; Git metadata removed and domain whitelist on CyberGym.
- Evidence: self-report. SWE-Marathon 19.4 -> 42.5, Terminal-Bench 3.0 4.6 -> 28.3, same base model. These gains are from post-training; they do not show the anti-cheat design works.
- Why it might be wrong: an LLM inspector can be persuaded; no error rates given.
- Lesson: cut information channels first (git history, network), then judge what is left.

## 12. Self-Managing Agent Teams: every member may recruit, retire, wait, wake
- Org: HUST, Microsoft Research Asia, Fudan (not a Chinese company lab)
- URL: https://arxiv.org/html/2612.34628
- Date: 2026-12-21
- Design: equal authority over team structure; recruits inherit context or start fresh via a handoff note; editable shared board, where searches return the latest version of notes.
- Evidence: authors' own. ProgramBench +8.91 points over a 32-agent orchestrator-free baseline ("Agensh") at $1,731 vs $3,051; Terminal-Bench 4.1 +2.98 over pass@k; SMT solver with up to 147 active agents.
- Why it might be wrong: one model family; on SWE-sweep it cost more than baselines ($232 vs $154-171), against the "no greater cost" claim; solver comparison is local, not competition conditions.
- Lesson: shared memory should be editable and versioned so stale claims can be fixed.

## Gaps and leads not used
- Already covered elsewhere, skipped: Kimi K2.5 Agent Swarm, AgentFold, DeepSeekMath-V2, M3-Agent, MemAgent.
- ByteDance Seed: found no agent-architecture paper; EdgeBench (https://seed.bytedance.com/en/blog/edgebench-measuring-real-world-environment-learning-and-discovering-a-new-scaling-law) is an evaluation of 12h+ learning (134 tasks, self-reported); partial read.
- Baidu: nothing found. StepFun: only Step-DeepResearch (Dec 2025, single agent, search summary only).
- Not opened: SciForge body (abstract only), DeepSeek Cordis paper, original DeepSeek Super-agent essay ("Exploring Super-agent Design: Towards a More Autonomous Agent System"), GLM-5.2 blog (page returned no text).
- OneDayAgent (https://arxiv.org/abs/2608.05013), abstract only, affiliation not shown.
