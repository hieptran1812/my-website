# P4: agent system designs by hard problem class (compiled 2026-12-28)
Read level: "abs" = abstract page only; "full" = HTML/report page, via a fetch tool that summarises (not line by line). Weakness marked [mine] is my inference, not the authors'. Numbers are author-reported unless said otherwise. 15 searches used.

## Math / theorem proving
1. LEAP (Google) | https://arxiv.org/abs/2606.03303 | arXiv only (v3 Nov 2026) | abs
- Architecture: general LLMs; decompose problem, informal blueprint linked to Lean compiler feedback, iterative refinement.
- Verified: Lean-checked 12/12 Putnam 2025; Lean-IMO-Bench one-shot <10% -> 70% (authors' own benchmark); verified subproblem of Knuth Hamiltonian-decomposition question.
- Weakness [mine]: post-hoc benchmark year, own benchmark, cost not in abstract.
- Idea: keep an informal blueprint and a formal proof in lockstep; compiler is the judge of each sub-lemma.

2. Numina-Lean-Agent | https://arxiv.org/html/2601.14027v1 | arXiv only, code released | full
- Architecture: Claude Code + MCP tools (Lean LSP, theorem search, Gemini informal generator-verifier, consult-another-model), evolving dependency blueprint.
- Verified: 12/12 Putnam 2025 in Lean; >8,000-line Brascamp-Lieb formalisation with a mathematician.
- Weakness: ~$50/problem but ~$1000 for A5 (~2,040 min); verbose, sub-Mathlib-quality proofs.
- Idea: do not build a bespoke agent; give a general coding agent domain tools.

3. Seed-Prover 1.5 (ByteDance) | https://arxiv.org/abs/2512.17260 | arXiv lab report | abs
- Architecture: model trained by agentic RL with Lean and tools; test-time scaling workflow joining informal and formal reasoning.
- Verified: 88% PutnamBench, 80% Fate-H, 33% Fate-X; 11/12 Putnam 2025 in 9 h.
- Weakness [mine]: needs large-scale RL; not reproducible from the abstract.
- Idea: train on interaction traces with the checker, not only on finished proofs.

## Competitive programming / optimisation
4. ALE-Agent, AHC058 (Sakana) | https://sakana.ai/ahc058/ | company blog, externally scored live contest | full
- Architecture: parallel GPT-5.2 and Gemini 3 Pro candidates, pick best, summarise trials into insights that steer the next round.
- Verified: 1st of 804 humans, 4 h contest, 14 Dec 2025.
- Weakness: ~$1,300; ~4,800 LLM calls; one contest; virtual rating = 66th among active users.
- Idea: fast objective scorer + written insight log between generations.

## ARC-style abstract reasoning
5. SOAR | https://proceedings.mlr.press/v267/pourcel25a.html | ICML 2025 | abs
- Architecture: evolutionary sample-and-refine program search; hindsight relabelling of attempts into training data; fine-tune; repeat.
- Verified: 52% of ARC-AGI public test set.
- Weakness: public set only. [mine]
- Idea: failed programs are correct solutions to some other task; relabel and train.

6. ARC Prize 2025 Technical Report | https://arxiv.org/html/2601.10904v1 | organisers' arXiv report | full
- Architecture class: "refinement loop" (evolutionary synthesis, test-time training, app-layer harnesses).
- Verified: Poetiq Gemini 3 Pro harness 31% -> 54% on ARC-AGI-2, ARC Prize verified, $0.81 -> $31/task; Kaggle top NVARC 24.03% private.
- Weakness: organisers warn ARC-AGI-1/2 are being overfit (Gemini used ARC colour mapping unprompted).
- Idea: a per-task verifier loop buys large gains at a stated cost multiple.

7. No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents | https://arxiv.org/abs/2612.07885 | arXiv only (Dec 2026) | abs
- Architecture: open 176B model offline on Codex runtime; ARC-2: independent solvers in separate workspaces + refiner; ARC-3: short action batches, files hold confirmed and ruled-out hypotheses; heavy quantisation/serving work.
- Verified: public Kaggle leaderboard 87.22 (ARC-AGI-2), 75.56 (ARC-AGI-3).
- Weakness: public leaderboard only; authors say no single component explains the result.
- Idea: persist rejected hypotheses, not just accepted ones.
- Related: Rodionov, https://arxiv.org/abs/2607.15439 (arXiv only, abs): on 25 public ARC-AGI-3 games, model and effort mattered more than harness variant; exact replay verification ranked first in every setting but cost more.

## Large software engineering
8. RPG / ZeroRepo (Microsoft) | https://iclr.cc/virtual/2026/poster/10009170 ; https://arxiv.org/html/2509.16198v6 | ICLR 2026 poster | abs + first 100k of 171k chars
- Architecture: one typed graph of capabilities/files/functions/data flows, built in two planning stages, then topological test-driven generation.
- Verified: RepoCraft (6 projects, 1,052 tasks): 81.5% coverage, 69.7% pass vs Claude Code 54.2/33.9.
- Weakness: own benchmark, LLM judge (o3-mini), baselines on different backbones.
- Idea: the plan is a machine-traversable dependency graph, not prose.

9. ReCodeAgent | https://arxiv.org/abs/2604.07341 | ASE 2026 (stated on arXiv) | abs
- Architecture: multi-agent translate-and-validate for whole repos, language-agnostic.
- Verified: 118 real projects, 4 language pairs; ground-truth test pass +60.8% over baselines; $15.3/project; single-agent ablation -40.4%.
- Weakness: projects average ~1,975 LOC, so small.
- Idea: source tests as ground-truth oracle; separate translating from validating.

## Data science / Kaggle
10. MLE-STAR (Google) | https://neurips.cc/virtual/2025/poster/115409 | NeurIPS 2025 poster | abs
- Architecture: web search for initial models; ablation study picks the code block to refine; new ensembling.
- Verified: medals in 64% of MLE-bench competitions.
- Weakness [mine]: offline benchmark over past competitions, contamination/search leakage risk.
- Idea: ablate first, then spend effort on the component that matters.

## Deep research
11. WebThinker | https://arxiv.org/abs/2504.21776 | NeurIPS 2025 (arXiv comment) | abs
- Architecture: reasoning model with web explorer module; interleaved think-search-draft; iterative online DPO for tool use.
- Verified: beats baselines on GPQA, GAIA, WebWalkerQA, HLE (no numbers in what I read).
- Weakness [mine]: report quality judged by models.
- Idea: draft while researching.

12. TTD-DR (Google) | https://arxiv.org/abs/2507.16075 | arXiv only as far as page shows | abs
- Architecture: rough draft as skeleton, "denoised" by repeated retrieval; per-component self-evolution.
- Verified: claims SOTA on search/multi-hop benchmarks.
- Weakness [mine]: weak external checkability.
- Idea: the evolving draft is the state that drives the next query.

## Performance engineering / hardware
13. Astra | https://arxiv.org/abs/2509.07506 | arXiv only, code public | abs
- Architecture: code-gen, test, profile, plan agents iterate on existing production CUDA kernels (SGLang).
- Verified: average 1.32x speedup (o4-mini).
- Weakness [mine]: modest gain; correctness only as good as tests.
- Idea: start from production code and keep profiler in the loop.

14. CUDA Agent | https://arxiv.org/abs/2602.24286 | arXiv only | abs
- Architecture: synthetic data pipeline + CUDA env with automated verification/profiling + agentic RL.
- Verified: KernelBench faster than torch.compile on 100/100/92% (L1-L3).
- Weakness [mine]: KernelBench baselines/checks have been questioned (search result citing arXiv 2607.16241, not opened).
- Idea: profiler + verifier as reward.

15. ChipMATE | https://arxiv.org/abs/2605.12857 | arXiv only, code+weights | abs
- Architecture: Verilog agent and Python reference-model agent cross-check without golden testbench; backtracking; two-stage RL.
- Verified: VerilogEval V2 pass@1 75.0% (4B), 80.1% (9B).
- Weakness: small module-level benchmark [mine]; agreement can be jointly wrong [mine].
- Idea: independent second implementation as oracle.

## Security (defensive)
16. RepoAudit | https://proceedings.mlr.press/v267/guo25n.html | ICML 2025 | abs
- Architecture: agent with memory explores code on demand, follows data-flow facts along paths; validator checks path conditions.
- Verified: 185 new bugs in high-profile projects, 174 confirmed or fixed; 78.43% precision on 40 true bugs/15 projects; $2.54/project.
- Weakness [mine]: data-flow bug classes; roughly 1 in 5 reports false.
- Idea: separate cheap validator for feasibility before reporting.

17. CodeMender (Google DeepMind) | https://deepmind.google/blog/introducing-codemender-an-ai-agent-for-code-security/ | company blog, Oct 2025 | full
- Architecture: agent with static/dynamic analysis, differential testing, fuzzing, SMT; LLM critique agent; validation gates.
- Verified: 72 security fixes upstreamed (maintainer-accepted externally checkable).
- Weakness: every patch human-reviewed; no failure rate or baseline; not released.
- Idea: patch must pass root-cause, functional, regression and style gates.

18. SoK: DARPA AIxCC | https://www.usenix.org/conference/usenixsecurity26/presentation/zhang-cen ; https://arxiv.org/html/2602.07666v1 | USENIX Security 2026 | abs + first 100k of 170k chars
- Architecture: compares 7 finalist cyber reasoning systems; winner Atlantis is ensemble-first (shared fuzz seeds, 8 patch agents).
- Verified (competition-scored): fuzzing alone 34 of 63 planted vulns, CRSs added 22; 25 real zero-days, 12 patched; patch accuracy 23-100% by team.
- Weakness: stability failures; manual review rejected 37.7% / 45.6% of two baseline agents' patches that passed automated checks.
- Idea: ensemble over diverse strategies with shared artefacts; reliability engineering decides.
