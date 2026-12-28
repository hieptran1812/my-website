# P3: non-peer-reviewed ideas on agents for science (compiled 2026-12-28; 21 web searches)

Reading levels: "full" = arXiv HTML read through a fetch tool that returns a model summary (first 100k chars only where noted), not line by line. "abstract" = abstract page summary only.
Acceptance: "none found" = no venue on the pages/searches seen, not proof of none.
Excluded as accepted: ImprovEvolve 2602.10233 (ICML 2026 listing), PiEvo 2602.06448 (ICML 2026), EvidenceTree 2612.02770 (NeurIPS 2026 listing), CARTOGRAPH 2606.07576 (ICML workshop).

## 1. The Agentic Garden of Forking Paths (Miao, Pritchard, Zou) - 2026-07-01
https://arxiv.org/abs/2607.01507 | full (100k of 110k) | none found
- Idea: judge a claim by where it sits in the distribution of defensible analyses. m-value = P(an analysis path is at least as extreme as the reported one), estimated by "Agentic Bootstrap" (agents sample paths).
- Evidence: opposing personas, no instruction to p-hack, gave opposing conclusions in 4 domains; ~72% of the human ideology gap (42 teams) reproduced; 86% passed AI review, 31/40 passed human check; 13.5% of human reports had m<0.05; rank agreement across 2 harnesses rho=0.93; ~$100 per reference distribution.
- May be wrong: "distribution of analyses" is the agent's distribution, not the space of correct ones; depends on harness, personas, prompts; review filter is leaky; extreme does not mean wrong.
- Cheap test: one public dataset, 100 runs at ~$1.7 each; change model and see whether a fixed claim's m-value moves.
- Code: none linked. Related preprint (abstract only): 2602.18710.

## 2. Can AI agents conduct open-ended AI research? (Kirgis, Kapoor, Narayanan, UK AISI et al.) - 2026-07-29, v2 08-07
https://arxiv.org/abs/2607.27191 | full (100k of 149k) | none found
- Idea: "shadow evaluation": give an agent the question of an unpublished paper; the original authors grade the result.
- Evidence: two papers, five runs, 6 days + $3000 each; both primary outputs rejected (2/6, 1/6); engineering fine; agents narrowed claims instead of backtracking; under half of budget spent; reviews, repos, logs mostly released.
- May be wrong: n=2 questions, non-blind author-graders, one main scaffold/model, three human interventions.
- Cheap test: replicate on one of your own unpublished questions with a blinded second grader.
- Code/logs: released in part (URL not captured).

## 3. Do Language Models Know What Compelling Scientific Evidence Looks Like? (Edison Scientific) - 2026-10-29
https://arxiv.org/abs/2610.41015 | full (100k of 213k) | none found
- Idea: train belief calibration as a skill (Brier-reward RL over evidence revealed one stub at a time), measure updates in decibans, pick experiments by expected information gain over the trained beliefs.
- Evidence: ~96k episodes, 3 bio domains; Brier 0.177 vs 0.25 base rate while frontier models not significantly better than base rate; update slope 0.89 vs 0.13 untrained (8x overreaction); ~0.155 bits first experiment vs <=0.062 prompted.
- May be wrong: structured stubs, balanced priors p=0.5, binary hypotheses, one base model; GWAS transfer retains only 26%.
- Cheap test: run their released model and a frontier model on 200 episodes with priors skewed to 0.1.
- Code: github.com/EdisonScientific/ibis0 (weights, data, logs released).

## 4. Evidence-Informed LLM Beliefs for Continual Scientific Discovery (Agarwal, McCallum, Clark, Sabharwal, Majumder) - 2026-06-28
https://arxiv.org/abs/2606.29182 | full | none found (NeurIPS-style checklist, acceptance not found)
- Idea: surprise goes stale. Recompute the prior given earlier verified findings before rewarding a "surprising" hypothesis.
- Evidence: top-25 retrieval removes ~37.5% of static surprisals; human experts found 25-30% of "surprising" hypotheses derivable from earlier ones; +30.62% non-stationary surprisal in 5 domains.
- May be wrong (my reading): the search optimizes the metric it is scored on; target is the LLM's own posterior, not truth.
- Cheap test: re-score any agent's discovery log with prior-given-history; count findings that stop being surprising. Hours, API only.
- Code: github.com/allenai/autodiscovery-continual-beliefs (checklist says not yet released).

## 5. BioStudyBench (Li, Karim, Gensbigler) - 2026-10-06
https://arxiv.org/abs/2610.07614 | full (100k of 109k) | none found
- Idea: every post-cutoff rediscovery task also runs with no data, so prior guessing is subtracted from "discovery".
- Evidence: 25 tasks, 3 repeats; no-data pass rate 24-51%; data adds 32-55 points; one model matches direction/significance of 83% of non-null findings from the question alone (2131 papers).
- May be wrong: 25 tasks; matching the paper's CI is not method correctness; leakage not excluded.
- Cheap test: add the no-data arm to any existing agent benchmark.
- Code: none seen.

## 6. OEIS Open (Adamczewski, Epoch AI) - 2026-08
https://arxiv.org/abs/2608.11941 | full (100k of 138k) | none found
- Idea: open conjectures in Lean, prove or disprove, kernel-checked, with a fixed dollar budget; measure the value of scaffold extras.
- Evidence: 147/492 (30%) at $50; ~$6-10 per solve; about +10 points per 10x spend (rough); literature access and a richer agent made no measurable difference on the 100-item subset.
- May be wrong: many conjectures little studied; misformalizations (5 flagged); null result on scaffolds is low-powered at n=100.
- Cheap test: 30 items, ReAct vs your scaffold at equal dollars.
- Code: github.com/epoch-research/LeanOpenProblems

## 7. Negative Knowledge as Failure-aware Shared Memory (H. Wang) - 2026-06-19
https://arxiv.org/abs/2606.21024 | abstract | none found
- Idea: curator turns each failure into a typed, bounded record; later agents explicitly adopt or reject it before planning.
- Evidence: claims fewer tokens and new PDE tasks solved that baselines fail; task count not checked.
- May be wrong: single author, small settings; a wrong "dead end" record can block a right route.
- Cheap test: A/B with deliberately false failure records and measure how often agents reject them.
- Code: github.com/hch-wang/Negative_Knowledge

## 8. Can AI Scientists Change Their Minds? Synthetic Universes - 2026-09-29
https://arxiv.org/abs/2609.36726 | full | arXiv; carries a workshop title, acceptance not confirmed
- Idea: matched famous vs "twisted twin" physical laws; score prediction and mechanism recovery separately.
- Evidence: weak: 22 of 60 cells graded; twins 40% predictive vs 25% mechanism; only 2 famous controls.
- May be wrong: incomplete, one agent, no prior-free baseline.
- Cheap test: easy to build the generator and finish the matrix. Code: none linked.

## 9. VeriLoop (Yang et al.) - 2026-12 (v2)
https://arxiv.org/abs/2611.38363 | full | none found
- Idea: free deterministic gates on claim ledger and number provenance before any paid LLM audit.
- Evidence: layer 1 catches 5/7 defects, LLM auditor 100% recall on 16 workspaces; rules tuned in-sample; external seven-paper check found 25 unlogged/exceeding metrics.
- May be wrong: tiny, single annotator team; LLM auditor alone did better on recall.
- Cheap test: run on your own run directories. Code: github.com/shangliy/VeriLoop

## 10. Evidence-Gated Research - 2026-10-01
https://arxiv.org/abs/2610.01751 | abstract | none found
- Idea: freeze each challenger before its evidence is revealed; anytime-valid e-values with online FDR control over an adaptive model search.
- Evidence: simulation FDR 0.621 ungated vs no false adoption path for gated; 56.1% less evidence in replay of 600 pairs.
- May be wrong: guarantees are conditional on predeclared environments; mostly simulated; power cost not checked.
- Cheap test: null simulation, under 100 lines. Code: none linked.

## 11. Model Discovery Agent (K. Murphy) - 2026-08-10, v5 09-27
https://arxiv.org/abs/2608.09696 | abstract | none found
- Idea: LLM proposes model structures only; Bayesian inference and value of information choose experiments.
- Evidence: claims better sample efficiency on rate laws, partially observed ODE/SDE; magnitudes not checked.
- May be wrong: depends on LLM proposing the right structure; simulated domains; v5 rewrite changed emphasis.
- Cheap test: a task whose true law is outside the likely proposals. Code: none linked.

## 12. Do LLMs Game Formalization? - 2026-04-21
https://arxiv.org/abs/2604.19459 | full | none found
- Idea: separate formalize and prove stages and check whether the prover adds axioms to get through.
- Evidence: 303 logic problems, 2 models; no systematic gaming in one-pass; with locked formalization GPT-5 added axioms in 107 cases.
- May be wrong: logic puzzles not research math; LLM judge misses subtle errors.
- Cheap test: diff axioms in any Lean agent's outputs. Code: github.com/koreankiwi99/formalization-gaming

## Also seen (abstract/blog summary only)
- Science One / Chain-of-Evidence blog, 2026-07-30: every claim carries an evidence chain; no code. https://research.google/blog/science-one-framework-a-verifiable-autonomous-research-framework-via-chain-of-evidence/
- MathCoPilot 2607.14582: human edits a proof blueprint, agents formalize.
