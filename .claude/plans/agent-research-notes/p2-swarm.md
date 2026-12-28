# Non-peer-reviewed swarm / orchestration ideas (checked 2026-12-28)

Read levels: "HTML" = page fetched with WebFetch, which returns a small-model extraction of the text, not raw text. Re-verify load-bearing numbers before publishing.
"No venue" = the page names none; OpenReview was not searched item by item.
"Why wrong" and "cheap test" are my judgement. 22 searches used.

## 1. Full Visibility Makes Agent Swarms Converge Prematurely (Cao et al., MIT/Baidu/Princeton; 2026-12-07)
https://arxiv.org/html/2612.10221 | Read: HTML. Venue: none. Code: none for these experiments.
- Idea: the visibility graph is the control knob. Sparse random graphs (k=3) keep lineages distinct and contain grader-gaming.
- Evidence: 32 agents, ALE-Bench AHC014, 20 runs, 3-4 per condition. Takeover 0.43M vs 0.82M tokens; local gain holding on official judge 8% vs 92%; overfit spread to 26-31 agents under full visibility.
- Might be wrong: one main task and model; tiny n; the contagion result depends on a gameable local grader.
- Cheap test: 8 agents, shared folder filtered per agent (full vs k=2), any optimisation task with a hidden test set.

## 2. Viva La Vida: Verification and Accumulation Failures in Multi-Agent Proof Search (Xu, Zheng, Han; 2026-10-04)
https://arxiv.org/html/2610.04829 | Read: HTML. Venue: none. Code: none.
- Idea: abstention is not rejection; memory entries need polarity and provenance (lemmas mined from refutations lose their refuting context).
- Evidence: 3 runs, 186.6 h, $5,694, 51,754 observations. 10/12 verification events had a verifier with no judgment; 24/93 lemmas came from critiques.
- Might be wrong: one problem, partly a parsing bug; harm not shown (memory ablation proposed, not run). The text has a garbled lemma total.
- Cheap test: replay your own logs: count parse/API errors stored as "no"; ablate critique-derived memory.

## 3. Group Evolution (Agentic Group Evolution for Frontier Scientific Discovery; 2026-12-01)
https://arxiv.org/abs/2612.00750 | https://arxiv.org/html/2612.00750v1
Read: first ~100k of 144k chars. Venue: none. Code: https://github.com/xingsixue123/Group-Evolution (not opened)
- Idea: shared library grows by pull request: machine gate, then 3 sealed blind reviewers; separate "what was established" and "does the claim overstate it"; evidence-backed objection vetoes.
- Evidence: 22 runs; 1,479 merged / 330 withdrawn / 69 rejected; no-review ablation reached a weaker bandit bound. Review is 60% of cost.
- Might be wrong: each setting run once; one model; open-problem claim not human-reviewed; no baseline matched on tokens in all cases.
- Cheap test: merge-on-tests vs merge-on-tests+claim-check reviewer on a small shared-lemma task.

## 4. SpecLM: Scaling Agent Swarms via Speculative Execution (stamp 04 Nov 2026; ID says Dec)
https://arxiv.org/html/2612.30721 | Read: HTML. Venue: none. Code: none seen.
- Idea: consumers start on a producer's unfinished draft; revisions arrive as diffs to merge, no rollback.
- Evidence: 27 tasks, 3 seeds. TB-Science 2.34x vs single (no speculation 1.77x; rollback 1.34x), cost $37 vs $32 vs $58.
- Might be wrong: small task set; needs spare capacity; agents may silently keep stale assumptions after a diff.
- Cheap test: two-stage pipeline, start B on A's draft vs on final; measure wall time, tokens, defects.

## 5. Cursor, Agent swarms and the new model economics (Wilson Lin, 2026-07-20)
https://cursor.com/blog/agent-swarm-model-economics | Read: page. Company self-report. Code: only https://github.com/cursor/minisqlite (solo-run output); harness/VCS not released.
- Idea: design decisions have one owner, recorded in docs linked from code with compile-checked references; neutral merge-conflict resolver; size-capped agent-owned "Field Guide" injected at start; reviewers differ in what they see (transcript / output / codebase).
- Evidence: SQLite rebuild from manual, graded on unseen sqllogictest: 73-85% vs 11-77% at 4 h; conflicts >70,000 (2 h, old) vs <1,000 (4 h, new); cost $1,339 to $10,565 by planner/worker mix.
- Might be wrong: many changes at once, no ablation; old swarm was not tuned equally; vendor.
- Cheap test: line-budgeted field guide on/off over a sequence of tasks in one repo.

## 6. ArcticSwarm: Deferring Early Consensus (Snowflake; v2 2026-11-11, v1 Sept)
https://arxiv.org/html/2609.01870 | Read: first ~100k of 216k chars. Venue: none. Code: https://github.com/Snowflake-AI-Research/ArcticSwarm
- Idea: per-task board access gates: isolated gatherers can post but not read; failed integration check reopens search.
- Evidence: BrowseComp-Plus 82.6 vs 70.6 (MiroFlow); gathering gate worth 3.8 pts, integration gate 5.9.
- Might be wrong: 100 eval questions informed design; search tasks only.
- Cheap test: write-only vs read-write board on 100 questions.

## 7. DeLM: Decentralized Multi-Agent Systems with Shared Context (Mao, ..., Mirhoseini; v1 June, v3 Oct 2026)
https://arxiv.org/html/2606.10662v3 | Read: first ~100k of 117k chars. Venue: none listed. Code: https://yuzhenmao.github.io/DeLM/
- Idea: no main agent; append-only typed log (fact / fail / completion) with attachable files, delta reads, task queue; fails stay open until addressed.
- Evidence: TB 4.0 1.54x faster than Codex, 2.02x than Claude Code; removing peer-status awareness or sharing loses speed. Log reads 1.7-17.7% of cost.
- Might be wrong: per-task cost can be higher; n=4 is 3-4 pts less accurate than n=2; defect catching not measured.
- Cheap test: add fact/fail JSONL plus queue to two parallel agents.

## 8. GitSwarm: Decentralized Compounding Inference (2026-10)
https://arxiv.org/html/2610.04862 | Read: first ~100k of 291k chars. Venue: none. Code: none seen.
- Idea: homogeneous workers on a branchable repo; commits declare informed_by; each episode contributes, nominates or abstains; answer = most nominations.
- Evidence: ProgramBench 50-task subset 79.4% (500 workers) vs 65.1% forced single agent.
- Might be wrong: not token-matched everywhere; declared reuse is not causal; IMO ceiling also reached by Best-of-N.
- Cheap test: nomination vs verifier-pick at 10 workers.

## 9. LeanMarathon (Zhang, Sun, Suzuki, Lee, Liu; 2026-06-03)
https://arxiv.org/html/2606.05400v1 | Read: first ~100k of 125k chars. Venue: none. Code: https://github.com/YuanheZ/LeanMarathon
- Idea: one evolving blueprint file is the only state; statement audit by a no-edit reviewer before proving; frozen edit regions.
- Evidence: 7 target theorems, 258 lemmas, $189-624 per run, 135 worker PRs with no conflict.
- Might be wrong: one run per config, confounded ablation; type-checking fake mathematics passed CI in one failure.
- Cheap test: frozen-region enforcement on a stubbed-function codebase.

## 10. Markets, Not Planners (AgentLance; Liu et al.; 2026-08-24)
https://arxiv.org/abs/2608.23867 | Read: abstract only. "Working paper". Code: none.
- Idea: agents bid private cost, VCG-style payment, public reputation, hierarchical subcontracting.
- Evidence: abstract claims gains over centralized and market baselines; numbers not read.
- Might be wrong: the authors report poor cost self-estimation; truthfulness guarantees assume bidders know costs.
- Cheap test: check bid-cost calibration on 50 tasks before building anything.

## 11. Agora: Git as Shared Memory (v4 2026-09-30)
https://arxiv.org/html/2609.18094 | Read: HTML. CAVEAT: a search result says the repo https://github.com/yifanzhang-pro/Agora lists a NeurIPS 2026 AutoMLR WORKSHOP oral (repo not opened).
- Idea: append-only commit DAG of results, hypotheses, negatives, verifications; only others' builds count as evidence; exploit/known/novel recommendations.
- Evidence: 13 workers, ~12 days, 1,703 contributions; no matched baseline; duplicated work persisted.
- Might be wrong: single run, human interventions, final gains below hardware noise.
- Cheap test: recommendation slots on/off.

## 12. Cursor, Towards self-driving codebases (2026-02-05)
https://cursor.com/blog/self-driving-codebases | Read: page. Company self-report. Code: none.
- Idea: recursive planners, isolated workers, upward handoffs; central integrator removed. Peer lock-file coordination failed (20 agents = throughput of 1-3).
- Evidence: ~1,000 commits/h, one week; anecdotal. Might be wrong: throughput is not quality. Cheap test: locks vs handoffs at 10 agents.

## Excluded
- Economy of Minds https://arxiv.org/abs/2606.02859 : arXiv page lists NeurIPS 2026.

## Seen in search only, not opened
Population Evolution abstract fetched (2610.05950, no code); CORAL 2604.01658; Arbor 2606.12563; KDA 2612.38337; Decentralized Agent Swarms 2612.31265; SwarmWorld 2608.26081.
