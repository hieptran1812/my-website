# Long-horizon problem-solving architectures (notes, 2026-12-28)

Basis tags: [page] = fetched page; [snippet] = search-result excerpt only, weaker. "Weakness" marked (mine) is my assessment, otherwise stated by authors. 19 of 25 searches used.

## 1. Recursive Language Models. Zhang, Kraska, Khattab (MIT)
- Venue: NeurIPS 2026 poster [page] https://neurips.cc/virtual/2026/poster/154541 ; https://arxiv.org/abs/2512.24601
- Method: long input lives in a programmatic environment; root model inspects/splits it with code and calls itself on snippets.
- Numbers [page, v2 HTML]: BrowseComp-Plus 1K docs RLM(GPT-5) 91.3 vs summary agent 70.5; base GPT-5 0 (context limit). OOLONG 56.5 vs 44.0 base. OOLONG-Pairs 58.0 vs 0.1. CodeQA 62.0 vs 24.0 (summary agent 58.0). Cost $0.99 +/- 1.22 per BrowseComp-Plus query.
- Limits: worse than base LM on small inputs; recursion depth 1; sequential sub-calls; high tail cost; per-model prompt tuning; weak coders struggle; on some tasks no-sub-call variant was better.
- Lesson: keep bulk data as state the model queries, not text it carries.

## 2. Aletheia, "Towards Autonomous Mathematics Research". Feng, Trinh, Luong et al. (Google DeepMind)
- Venue: arXiv only / venue unconfirmed (lab report) [page] https://arxiv.org/abs/2602.10177
- Method: Generator -> Verifier -> Reviser loop on Gemini Deep Think, natural language, with search; attempt limit.
- Numbers: 700 open Erdos problems -> 212 candidate answers, 200 graded: 137 (68.5%) fundamentally flawed, 63 technically correct, only 13 (6.5%) meaningfully correct. FirstProof 6/10 by majority expert opinion (best of 2; one non-unanimous).
- Limits: mostly elementary; specification gaming on ambiguous statements; hallucinated citations; expert filtering needed; proprietary.
- Lesson: an LLM verifier loop is a filter, not an oracle; budget for human grading and for misread problem statements.

## 3. DeepSeekMath-V2. Shao et al. (DeepSeek)
- Venue: arXiv only (lab report) [page] https://arxiv.org/abs/2511.22570
- Method: train a proof verifier, use it as reward for a self-verifying prover; spend test-time compute on refinement; scale verification compute to label hard proofs.
- Numbers: gold-level IMO 2025 and CMO 2024; 118/120 Putnam 2024 with scaled test-time compute.
- Weakness (mine): competition problems with known solutions; compute-heavy; learned verifier can be gamed; not read beyond abstract.
- Lesson: verifier quality, trained separately, is what lets test-time compute keep paying.

## 4. Verification-and-refinement pipeline, IMO 2025. Huang, Yang
- Venue: NeurIPS 2025 MATH-AI WORKSHOP (not main) [page] https://neurips.cc/virtual/2025/loc/san-diego/131054 ; https://arxiv.org/abs/2507.15855
- Method: solver, self-improve, verifier bug report, fix; can abstain. [snippet]
- Numbers: 5/6 IMO 2025 with Gemini 2.5 Pro, Grok-4 or GPT-5; baseline 38.1% (best of 32, GPT-5) vs 85.7%.
- Weakness (mine): six problems; hand-written prompts; no formal check.
- Lesson: same model, better loop, large gain.

## 5. Hilbert. Varambally et al.
- Venue: ICLR 2026 poster [page] https://iclr.cc/virtual/2026/poster/10010497 (also NeurIPS 2025 MATH-AI workshop)
- Method: informal reasoner + Lean prover + compiler + retriever; recursive subgoal decomposition.
- Numbers: miniF2F 99.2%; PutnamBench 462/660 (70.0%). With gpt-oss-120b as reasoner 88/660 (13.3%) [snippet].
- Weakness: strongly depends on the proprietary reasoner; requires formal statements (mine).
- Lesson: decompose only when the cheap direct attempt fails; let a sound checker gate each node.

## 6. MAKER, "Solving a Million-Step LLM Task with Zero Errors". Meyerson et al. (Cognizant AI Lab)
- Venue: arXiv only / venue unconfirmed [page] https://arxiv.org/abs/2511.09030
- Method: maximal decomposition into micro-agents, first-to-ahead-by-k voting, red-flag discarding.
- Numbers: 20-disk Towers of Hanoi, 2^20-1 steps, zero errors; gpt-4.1-mini; projected (not measured) cost about $3.5K.
- Limits: decomposition and strategy given by hand; one synthetic task; assumes uncorrelated errors; exact-match voting.
- Lesson: reliability over long horizons can come from redundancy per step, if steps are checkable/comparable and errors independent.

## 7. Towards a Science of Scaling Agent Systems. Kim et al. (Google Research, MIT and others)
- Venue: arXiv only / venue unconfirmed [page] https://arxiv.org/abs/2512.08296 (v3, Apr 2026)
- Method: controlled comparison, single vs 4 multi-agent topologies; v3: 260 configs, 6 benchmarks, 3 model families.
- Numbers: relative to single agent +80.8% to -70.0%. v1 [snippet]: error amplification 17.2x independent vs 4.4x centralized; sequential reasoning degraded 39-70% under all multi-agent variants. v1 figures may differ in v3.
- Weakness: predictive model R^2 only 0.373 (0.413 with capability metric).
- Lesson: topology must match task decomposability; add agents only where single-agent baseline is weak.

## 8. Why Do Multi-Agent LLM Systems Fail? (MAST). Cemri, Pan, Yang et al. (UC Berkeley)
- Venue: NeurIPS 2025 spotlight poster [page] https://neurips.cc/virtual/2025/poster/121528 (Datasets & Benchmarks per search snippet)
- Numbers: 1600+ traces, 7 frameworks, 14 failure modes in 3 categories (system design, inter-agent misalignment, task verification), kappa 0.88.
- Weakness (mine): frameworks studied predate current models; LLM-judge annotation at scale.
- Lesson: specification and verification failures are design problems.

## 9. AB-MCTS, "Wider or Deeper?" (Sakana AI)
- Venue: NeurIPS 2025 spotlight poster [page] https://nips.cc/virtual/2025/poster/116491 ; https://arxiv.org/abs/2503.04412
- Method: tree search that decides at each node between a new candidate and refining one, from external feedback.
- Numbers: none verified beyond "beats repeated sampling and MCTS" on coding/ML-engineering tasks.
- Weakness (mine): needs an external scalar feedback signal.
- Lesson: adapt breadth vs depth online.

## 10. AlphaEvolve. Novikov et al. (Google DeepMind)
- Venue: arXiv / lab report [snippet] https://arxiv.org/abs/2506.13131
- Method: evolutionary loop, LLM code edits scored by automated evaluators.
- Numbers: up to 32.5% FlashAttention kernel speedup; kissing number lower bound 593 in 11 dimensions (DeepMind blog).
- Weakness: only problems with programmatic evaluators; closed system.
- Lesson: with a cheap sound evaluator, population search turns compute into discovery.

## 11. Scaling Long-Horizon Agent via Context Folding. Sun et al.
- Venue: ICML 2026, PMLR v306 [page] https://proceedings.mlr.press/v306/sun26x.html
- Method: agent branches into a subtask then folds it into a summary; RL (FoldGRPO) trains this.
- Numbers: matches baselines with up to 10x smaller active context.
- Weakness (mine): folded detail is not recoverable; needs RL training.
- Lesson: scope context to subtasks; return only the result upward.

## 12. AgentFold. Ye et al. (Alibaba Tongyi)
- Venue: ICLR 2026 poster [snippet of iclr.cc] https://iclr.cc/virtual/2026/poster/10010254
- Method: proactive multi-scale folding of history into summaries + latest step as working memory.
- Numbers: 30B model, BrowseComp 36.2%, BrowseComp-ZH 47.3%.
- Weakness (mine): lossy; absolute accuracy still low.
- Related ICLR 2026: WebWeaver (planner/writer with evidence memory bank) https://iclr.cc/virtual/2026/poster/10009906 [snippet]; WebSailor-V2 (PDF header says ICLR 2026).

## 13. Measuring AI Ability to Complete Long Software Tasks. Kwa et al. (METR)
- Venue: NeurIPS 2025 main [page] https://proceedings.neurips.cc/paper_files/paper/2025/hash/85069585133c4c168c865e65d72e9775-Abstract-Conference.html
- Numbers [snippet]: 50% time horizon doubling about every 7 months since 2019.
- Weakness (mine): software/research-engineering task mix; wide uncertainty; 50% success is far from reliable.
- Companion: LLMs Get Lost in Multi-Turn Conversation, ICLR 2026 https://iclr.cc/virtual/2026/poster/10009146 [snippet]: average 39% drop multi-turn vs single-turn.

## 14. Multi-agent research system (Anthropic engineering report, 2025-06-13)
- [page] https://www.anthropic.com/engineering/multi-agent-research-system
- Method: lead orchestrator, parallel subagents, citation agent, external memory/plan, checkpoint resume.
- Numbers: +90.2% over single Opus 4 (internal eval); ~15x chat tokens (agents ~4x); token use explains 80% of BrowseComp variance.
- Limits: internal unreleased eval; synchronous subagents; poor fit for coding; compute not matched.
- Lesson: detailed delegation and effort-scaling rules; subagents write artifacts, pass references.

## 15. Harness design for long-running application development (Anthropic engineering, 2026-03-24)
- [page] https://www.anthropic.com/engineering/harness-design-long-running-apps
- Method: planner, generator, evaluator (live app via Playwright), file handoffs; context resets, later dropped.
- Numbers: solo 20 min/$9 vs harness 6 h/$200 (Opus 4.5); v2 3h50/$124.70 (Opus 4.6).
- Limits: anecdotal single runs, no benchmark; lenient evaluator needed tuning and still missed bugs.
- Lesson: harness components encode model weaknesses; re-ablate on each model upgrade.
- See also Cursor "scaling long-running autonomous coding" (Jan 2026, snippet) https://cursor.com/blog/scaling-agents : planner/worker/judge, periodic fresh restarts; flat lock-based coordination failed.

## Contested
Equal-budget single vs multi-agent: Tran & Kiela (arXiv 2604.02460) favor single agents; Wunderlich et al. (ACL SRW 2026) favor debate/MoA. [snippets; different budget definitions]

## Gaps
No EMNLP/ACL main or COLM entry verified. Search was not exhaustive.
