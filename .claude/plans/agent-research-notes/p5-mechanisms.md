# Design mechanisms for agents on complex problems: further papers (checked 2026-12-28)
Read depth: every page was opened through WebFetch, which returns a small-model summary of the page, not raw text. "Abstract" = abstract/poster page. "Partial full text" = HTML version, first ~100k chars at most, summarised. Numbers are authors' own; recheck before quoting.
"Weakness" marked (mine) is my judgement, not a statement in the paper.

## Peer reviewed

### 1. Budget-Aware Tool Use Enables Effective Agent Scaling (BATS)
- https://arxiv.org/abs/2511.17006 | COLM 2026 (arXiv comment) | abstract
- Mechanism: Budget Tracker shows remaining tool budget; BATS adapts planning and verification to it.
- Evidence: better cost-performance Pareto curves under explicit tool-call budgets.
- Weakness (mine): web search only; no numbers read.
- Reusable: put remaining budget in context at every step; make dig-deeper vs pivot depend on it.

### 2. Learning to Orchestrate Agents in Natural Language with the Conductor
- https://iclr.cc/virtual/2026/poster/10009267 ; https://arxiv.org/html/2512.04388 | ICLR 2026 poster | partial full text
- Mechanism: 7B orchestrator trained with GRPO writes up to 5 steps (subtask, worker, which earlier outputs it sees); may call itself.
- Evidence: average 77.27 vs 74.78 GPT-5; ~1,820 vs 11,203 tokens per sample vs MoA; reward 1 correct / 0.5 well-formed wrong / 0 unparseable.
- Weakness: workers run sequentially; reasoning benchmarks, not long agentic work (mine); baselines may use undisclosed sampling.
- Reusable: learn the context access list per step, not only the routing.

### 3. MAS-Orchestra
- https://arxiv.org/abs/2601.14652 | ICML 2026 (arXiv comment) | abstract
- Mechanism: RL orchestrator emits the whole multi-agent system in one function-calling decision; MASBench varies depth, horizon, breadth, parallel, robustness.
- Evidence: claims gains on math, multi-hop and search QA with >10x efficiency; benefits depend on task structure and verifiers.
- Weakness (mine): plan fixed up front may not adapt mid-run; QA/math only.
- Reusable: characterise a task on those axes before deciding to go multi-agent.

### 4. Flash-Searcher
- https://iclr.cc/virtual/2026/poster/10009545 | ICLR 2026 poster | abstract
- Mechanism: decompose into a dependency DAG, run independent nodes concurrently, revise graph from intermediate results.
- Evidence: 67.7% BrowseComp, 83% xbench-DeepSearch, up to 35% fewer steps.
- Weakness (mine): read-only web search; says nothing on concurrent writes. Fewer steps is not fewer tokens.
- Reusable: explicit, revisable dependency DAG as the scheduling object.

### 5. ToolTree
- https://iclr.cc/virtual/2026/poster/10010656 | ICLR 2026 poster | abstract
- Mechanism: MCTS over tool sequences, LLM scoring before and after execution, pruning on both sides.
- Evidence: about 10% gain over prior state of the art on four benchmarks.
- Weakness (mine): tree search assumes actions can be retried; side effects not addressed in abstract.
- Reusable: cheap pre-execution gate plus post-execution gate on each branch.

### 6. ReCAP: Recursive Context-Aware Reasoning and Planning
- https://arxiv.org/abs/2510.23822 | NeurIPS 2025 (arXiv journal ref) | abstract
- Mechanism: plan ahead, execute first item, refine rest; re-inject parent plan on recursive return; bounded prompt.
- Evidence: +32% sync and +29% async Robotouille (pass@1).
- Weakness (mine): headline evidence from a simulated cooking domain.
- Reusable: restore the parent's plan when a child returns.

### 7. LLM-Based Multi-Agent Blackboard System for Information Discovery
- https://neurips.cc/virtual/2026/poster/151426 | NeurIPS 2026 poster | abstract
- Mechanism: central agent posts requests; subagents volunteer according to their data partition.
- Evidence: 13-57% relative gain in end-to-end success; up to 9% discovery F1.
- Weakness (mine): a request board, not a verified knowledge store; data-lake setting.
- Reusable: pull-based assignment so the controller need not model each worker.

### 8. Ambig-SWE
- https://iclr.cc/virtual/2026/poster/10009007 | ICLR 2026 poster | abstract
- Mechanism: separates detecting underspecification, asking, and using the answer.
- Evidence: interaction recovers up to 74% improvement over non-interactive; models struggle to detect underspecification.
- Weakness: diagnostic, not a solved ask policy; user replies presumably simulated (not confirmed on the page).
- Reusable: evaluate detect / ask / use separately.

### 9. Runaway is Ashamed, But Helpful (early exit)
- https://aclanthology.org/2025.findings-emnlp.1304/ | Findings of EMNLP 2025 | abstract
- Mechanism: exit instructions during generation, or external completion check ending the trial.
- Evidence: 4 LLMs, 5 embodied environments; big efficiency gain, minor performance drop; a stronger agent taking over can do better at equal steps.
- Weakness (mine): embodied toy environments.
- Reusable: early exit plus handoff to a stronger agent on the remaining budget.

### 10. WebWorld
- https://icml.cc/virtual/2026/poster/65352 | ICML 2026 poster | abstract
- Mechanism: learned web simulator (1M+ interactions) for training data and inference-time search.
- Evidence: Qwen3-14B +9.2% on WebArena; claims to beat GPT-5 as world model for search.
- Weakness (mine): simulator benchmark is the authors' own; fidelity drift over 30+ steps unchecked here.
- Reusable: simulate candidate actions where real ones are irreversible.

## Preprints (not peer reviewed)

### 11. AgentRewind
- https://arxiv.org/html/2608.14380 | arXiv preprint | partial full text
- Mechanism: checkpoint (context + workspace) at each LLM decision; agent lists checkpoints and commits a rewind, carrying a "rewind memory" of failed hypotheses.
- Evidence: success 62.2% to 87.8% (GPT-5.4, mini-SWE-agent); ablations: no env rewind 43.9%, no context rewind 65.9%, no memory 51.2%.
- Weakness: workspace files only, external effects not undone; needs external validation to notice stalls; mostly one model, 3 runs; own benchmark with LLM-written checklists.
- Reusable: rewind as an agent-callable tool that restores state AND context and keeps lessons.

### 12. Rollback the World, Keep the Reflection
- https://arxiv.org/abs/2609.18304 | arXiv preprint | abstract
- Mechanism: recovery as choosing when to intervene, rollback depth, and what memory to keep.
- Evidence: consistent average gains on three long-horizon benchmarks (no numbers read).
- Weakness (mine): cannot judge effect size from abstract.
- Reusable: make rollback depth and retained memory two separate controls.

### 13. STORM: Multi-agent Collaboration with State Management
- https://arxiv.org/html/2605.20563 | arXiv preprint | full text via summary
- Mechanism: shared workspace with optimistic concurrency: write rejected if any file the agent read has changed; diff returned; intent comments.
- Evidence: Commit0-Lite weighted 46.2 vs 24.6 git worktree vs 20.7 single; PaperBench 74.1 vs 72.7; without intent notes 26.6.
- Weakness: bash writes bypass it; file-level false conflicts; no variance reported; one model (DeepSeek V4 Pro) slightly below single agent on macro.
- Reusable: validate the read set at write time.

### 14. CAID: Effective Strategies for Asynchronous SWE Agents (Geng, Neubig)
- https://arxiv.org/html/2603.21489 | arXiv preprint | partial full text
- Mechanism: manager builds dependency graph; engineers in separate worktrees self-test; manager merges and reassigns.
- Evidence: PaperBench Sonnet 4.5 57.2 to 63.3 at ~2x cost; MiniMax 10.5 to 36.1; worktrees beat instruction-level isolation.
- Weakness: slower and costlier; 8 engineers worse than 4; prompt-heuristic delegation; two benchmarks.
- Reusable: physical isolation plus test-gated merge; start delegated rather than escalate after a solo attempt.
- Note: conflicts with STORM (13) on worktrees; different models and setups.

### 15. CoAgent: Concurrency Control for Multi-Agent Systems
- https://arxiv.org/abs/2606.15376 (v2 Dec 2026) | arXiv preprint | abstract
- Mechanism: ordering protocol with LLM-driven repair, compensations and multiversion reads over live systems.
- Evidence: matches serial correctness on three workloads; 1.2-2.3x (low) and 1.9-4.3x (high concurrency) speedup, ~7% extra tokens.
- Weakness (mine): three workloads; relies on generated compensations being correct.
- Reusable: repair with compensating actions instead of abort-and-restart.

### 16. LeanMarathon
- https://arxiv.org/abs/2606.05400 | arXiv preprint | abstract
- Mechanism: one Lean "blueprint" file is skeleton, proof DAG and shared record; build/audit/prove/repair agents; statement fidelity first, then parallel CI-gated rounds.
- Evidence: 7 target theorems with no sorry across three runs on four Erdős problems; 258 lemmas/theorems.
- Weakness (mine): tiny problem set; depends on a mechanical checker; no baseline in abstract.
- Reusable: the verified artifact is the blackboard; audit the spec before parallel work.

### 17. Knowing When to Ask for Help: Bayesian Self-Escalation
- https://arxiv.org/abs/2608.24087 | arXiv preprint | abstract
- Mechanism: optimal stopping on a learned competence estimate during generation; hand off to stronger model.
- Evidence: theory with regret bound; 1.5B to 7B cascade on MBPP (257 tasks), 2 of 3 pre-registered predictions confirmed; beat post-hoc routing at equal cost.
- Weakness (mine): tiny scale, escalates to a model not a human.
- Reusable: escalation threshold from expected cost of continuing vs deferring.

### 18. WebDreamer: Is Your LLM Secretly a World Model of the Internet?
- https://arxiv.org/abs/2411.06559 | no venue on the page (treat as preprint) | abstract
- Mechanism: LLM imagines each candidate action's outcome, scores it, then commits.
- Evidence: beats reactive baselines; matches tree search on VisualWebArena at 4-5x efficiency.
- Weakness (mine): one-step imagination errors are unchecked before real execution.
- Reusable: imagine instead of backtrack when actions are irreversible.

## Gaps
- Deciding when to ask a HUMAN: little beyond Ambig-SWE.
- No peer-reviewed checkpoint/rollback or concurrency-control paper confirmed in this pass.
