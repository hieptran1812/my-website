# Designing multi-agent / swarm LLM systems: literature notes (checked 2026-12-28)

How to read: "page fetched" = I opened the page (via a summarising fetch tool, so re-check exact figures before quoting them in print). "search only" = seen only in search-result text. "Weakness" is my assessment unless marked as the authors' own.

## Peer reviewed

### 1. Why Do Multi-Agent LLM Systems Fail? (MAST)
- Cemri, Pan, Yang et al., UC Berkeley. NeurIPS 2025 Datasets & Benchmarks, Spotlight (page fetched: https://neurips.cc/virtual/2025/poster/121528; D&B track from search). Text: https://arxiv.org/html/2503.13657v3
- Method: 14 failure modes in 3 categories, derived from 150+ traces; dataset of 1642 annotated traces (v3); LLM annotator, kappa 0.77 vs humans.
- Numbers: system design ~44.2%, inter-agent misalignment ~32.4%, verification ~23.5% (category totals were summed from per-mode shares). Top modes: step repetition 15.7%, reasoning-action mismatch 13.2%, unaware of termination 12.4%, disobeys task spec 11.8%. ChatDev fixes: +9.4% (role specs), +15.6% (added objective-level verification); completion stayed low.
- Weakness: authors say not exhaustive; correlated modes may conflate root causes; shares depend on which frameworks and tasks were sampled; labels are mostly LLM-judged.
- Lesson: most failures are design and specification faults. Add explicit termination conditions and objective-level verification.

### 2. Debate or Vote
- Choi, Zhu, Li (Wisconsin-Madison code org). NeurIPS 2025 Spotlight (arXiv page fetched says so; poster https://neurips.cc/virtual/2025/poster/116557). https://arxiv.org/abs/2508.17536
- Method: splits multi-agent debate into majority voting and inter-agent exchange, 7 NLP benchmarks, martingale analysis.
- Finding (negative): voting alone accounts for most of the gain; debate by itself does not raise expected correctness under their model. Updates biased toward correction help.
- Weakness: theory rests on the belief-martingale assumption; NLP QA only, not tool-using agents.
- Lesson: benchmark any communication against plain independent voting.

### 3. Information propagation effects of communication topologies
- Shen, Liu, Dai, Wang, Miao, Tan, Pan, Wang. EMNLP 2025 main (search: https://aclanthology.org/2025.emnlp-main.623 ; abstract page fetched https://arxiv.org/abs/2505.23352).
- Method: causal framework tracing correct and wrong outputs across graphs of different sparsity; proposes EIB-learner.
- Finding: moderately sparse topologies usually best; they limit error spread while keeping useful information flow.
- Weakness: I read the abstract only, so no effect sizes; small-graph QA-style settings likely (not verified).
- Lesson: neither full mesh nor isolation; choose moderate density.

### 4. Resilience of LLM-based multi-agent collaboration with faulty agents
- Huang, Wang, Sap et al. ICML 2025 (PMLR 267:26202; page fetched https://proceedings.mlr.press/v267/huang25ay.html).
- Method: injects faulty agents (AutoTransform, AutoInject) into linear, flat and hierarchical structures; 6 systems, 4 tasks.
- Numbers: hierarchical A->(B<->C) drops 5.5%, other two 10.5% and 23.7%. Inspector agent recovers up to 96.4% of faulty-agent errors.
- Weakness: injected faults may not look like natural ones; very small structures; 96.4% is a best case.
- Lesson: put a reviewer above peers; a hierarchy with an inspector degrades least.

### 5. MacNet: scaling multi-agent collaboration
- Qian et al. (OpenBMB/ChatDev). ICLR 2025 (search: https://iclr.cc/virtual/2025/poster/30077). Text fetched https://arxiv.org/html/2406.07155v3
- Method: agents on DAGs, only final artifacts passed along edges; scaled to 1000+ agents.
- Numbers: logistic quality curve; most topologies saturate around 100 agents, suggested size ~2^4. Quality: random 0.6522, mesh 0.6316, chain 0.6078; random ~51.92% faster than mesh. Token cost n^2 without memory control, linear with it. Majority voting plateaued around 8 agents (+0.9%).
- Weakness: mostly GPT-3.5; small absolute quality gaps; not matched on token budget against a strong single agent.
- Lesson: pass artifacts, not transcripts; irregular sparse DAGs beat dense mesh.

### 6. Mass: Multi-Agent System Search
- Zhou, Wan, Sun, Palangi, Iqbal, Vulić, Korhonen, Arik (Google, Cambridge). ICLR 2026 (search: https://proceedings.iclr.cc/paper_files/paper/2026/hash/1ab4e0e8f35078109bc78d7b465d306f-Abstract-Conference.html). Text fetched https://arxiv.org/html/2502.02533
- Method: staged search: per-block prompts, then topology, then whole-workflow prompts.
- Numbers (Gemini 1.5 Pro, 8 tasks): base 63.54; single-agent prompt opt 67.44; block prompts 74.56; topology 77.55; workflow prompts 78.40. Most topology blocks did not help or hurt. Search ~$5.09.
- Weakness: small validation/test subsets, older models, AFlow comparison not like-for-like (authors).
- Lesson: optimise each agent's prompt first; add only topology blocks that earn their place.

### 7. AFlow
- Zhang, Xiang, Yu et al. (MetaGPT/FoundationAgents group). ICLR 2025 (proceedings page fetched https://proceedings.iclr.cc/paper_files/paper/2025/hash/5492ecbce4439401798dcd2c90be94cd-Abstract-Conference.html ; oral per search).
- Method: workflow as code graph, searched with MCTS from execution feedback.
- Numbers: +5.7% average over baselines on 6 benchmarks; smaller models beat GPT-4o on some tasks at 4.55% of its inference cost.
- Weakness: search cost and per-benchmark tuning; needs an executable evaluator; "4.55%" is inference only.
- Lesson: if you have a cheap evaluator, search the workflow instead of hand-designing it.

### 8. MaAS: agentic supernet
- Zhang, Niu, Fang, Wang, Bai, Wang. ICML 2025 oral (search: https://proceedings.mlr.press/v267/zhang25bi.html ; https://icml.cc/virtual/2025/oral/47201).
- Method: learns a distribution over architectures and samples one per query.
- Numbers (search only): 6 benchmarks, gains ~0.5 to ~12 points at a fraction of inference cost.
- Weakness: abstract-level check only; needs training per domain.
- Lesson: size the system per query, not once globally.

### 9. Which Agent Causes Task Failures and When? (Who&When)
- Zhang, Yin et al. ICML 2025 (PMLR page fetched https://proceedings.mlr.press/v267/zhang25cq.html).
- Numbers: logs from 127 systems; best attribution method 53.5% on responsible agent, 14.2% on failing step; some below random.
- Weakness: modest dataset size; attribution labels are partly subjective.
- Lesson (negative): do not count on an LLM to debug the swarm after the fact; log structured checkpoints.

## Influential, NOT peer reviewed (arXiv)

### 10. Towards a Science of Scaling Agent Systems
- Kim, Gu, Park et al. (Google Research, Google DeepMind, MIT per search). arXiv only, v3 April 2026. https://arxiv.org/abs/2512.08296 ; blog https://research.google/blog/towards-a-science-of-scaling-agent-systems-when-and-why-agent-systems-work/
- Method (v3): 260 configurations, 6 benchmarks, single-agent + 4 multi-agent designs, 3 model families.
- Numbers: relative performance +81% to -70%. PlanCraft (sequential) -39% to -70% for all multi-agent designs; Finance-Agent (decomposable) +57% to +80.8%. Token overhead: independent 58%, decentralised 263%, centralised 285%, hybrid 515%. Turns ~2.72*(n+0.5)^1.724. Above ~0.45 single-agent baseline, extra agents tend to hurt (beta -0.236, p=0.004). Architecture picked correctly in 87% of held-out configs.
- CAUTION on "17.2x error amplification": in v3 this is a trace-level measure estimated from token analysis (independent 17.2, decentralised 7.8, hybrid 5.1, centralised 4.4). The task-level error ratio was reported by my fetch as about 1.1 to 1.3, and amplification was not a significant predictor (p=0.658). Read the section before quoting 17.2x. Blog/v1 figures (180 configs, 4 benchmarks) differ from v3.
- Weakness: few benchmarks drive the regression; n of agents had no significant main effect (p=0.487); limitations section not read.
- Lesson: check task decomposability and single-agent baseline before adding agents.

### 11. Single-agent beats multi-agent on multi-hop reasoning at equal thinking budgets
- Dat Tran, Douwe Kiela. arXiv only (page fetched https://arxiv.org/abs/2604.02460).
- Method: matched thinking-token caps; FRAMES and MuSiQue 4-hop; Qwen3-30B, R1-Distill-70B, Gemini 2.5; five multi-agent designs.
- Numbers (avg accuracy, single vs best multi): 100 tok .290/.370 (multi wins); 500 .390/.380; 1k .418/.379; 2k .421/.389; 5k .427/.417; 10k .426/.423. Multi-agent catches up under heavy context corruption. Gemini budget-control artefacts can inflate multi-agent results.
- Weakness: text multi-hop only, no tools; caps not forced to be used; gaps shrink to ~0 at large budgets. A public critique of its Table 1 exists (search only, not verified).
- Lesson: compare at matched tokens; split only when one context degrades.
- Counter-evidence (search only): Wunderlich et al., ACL 2026 SRW https://aclanthology.org/2026.acl-srw.1/ reports debate and mixture-of-agents beating self-consistency by 1.3 and 2.7 points at equal compute. A meta-analysis, PACE https://arxiv.org/pdf/2611.17610 (search only, arXiv), reports multi-agent equal or worse in 74% of comparable contrasts.

## Engineering reports (not peer reviewed; company self-reports)

### 12. Anthropic: How we built our multi-agent research system
- https://www.anthropic.com/engineering/multi-agent-research-system (page fetched).
- Orchestrator with parallel subagents. Opus 4 lead + Sonnet 4 subagents beat single Opus 4 by 90.2% on an internal eval; multi-agent ~15x chat tokens (agents ~4x); token use explains 80% of BrowseComp variance. 3-5 parallel subagents; effort rules 1 agent / 2-4 / 10+.
- Failures: 50 subagents for simple queries, duplicated work from vague briefs, endless search.
- Weakness: internal eval, small (~20 queries at start), not token-matched; says poor fit for most coding.
- Lesson: brief each worker with objective, output format, tools/sources, boundaries.

### 13. Cursor: Scaling long-running autonomous coding
- Wilson Lin, 14 Jan 2026. https://cursor.com/blog/scaling-agents (page fetched).
- Flat peers with locks failed ("twenty agents ... throughput of two or three"); optimistic concurrency led to risk-averse churn; an integrator role bottlenecked. Planners/sub-planners + isolated workers + judge + fresh restarts worked. Hundreds of workers, >1M lines browser in about a week.
- Weakness: no baseline, no cost per outcome; lines of code is not quality.
- Lesson: hierarchy with owned tasks; restart to counter drift.

### 14. Anthropic: Building a C compiler with parallel Claudes
- Nicholas Carlini, Feb 2026. https://www.anthropic.com/engineering/building-c-compiler (page fetched).
- No orchestrator: git repo plus lock files. 16 agents, ~2,000 sessions, 2B input / 140M output tokens, just under $20,000, ~100k lines of Rust, builds Linux 6.9.
- Negative: on the single Linux-kernel task all agents hit the same bug and overwrote each other; fixed by using GCC as oracle to split the work.
- Weakness: one project, no single-agent control; output incomplete and inefficient.
- Lesson: parallelism needs independently failing units; build an oracle that creates them.

### 15. Kimi K2.5 Agent Swarm (Moonshot AI technical report)
- https://arxiv.org/abs/2602.02276 (HTML fetched).
- Orchestrator trained with RL (PARL); subagents frozen; rewards against "serial collapse" and "spurious parallelism".
- Numbers, single vs swarm: BrowseComp 60.6 -> 78.4; WideSearch item-F1 72.7 -> 79.0; in-house bench 41.6 -> 58.3; latency up to 4.5x lower. Vendor blog: up to 100 subagents.
- Weakness: token cost of the swarm not reported in the text read, so not budget-matched.
- Lesson: whether and when to spawn can be learned; measure critical-path latency.

## Also seen, not written up
- ADAS (Hu, Lu, Clune), ICLR 2025: https://iclr.cc/virtual/2025/poster/28073
- MultiAgentBench, ACL 2025: https://aclanthology.org/2025.acl-long.421 (graph topology best in research scenario)
- AgentsNet: https://arxiv.org/abs/2507.08616 (up to 100 agents; performance falls with size; venue unconfirmed, a search showed an icml.cc listing of unclear type)
- "From Spark to Fire", error cascades: https://arxiv.org/abs/2603.04474 (arXiv only, search only)
