# Non-peer-reviewed self-improving agents (checked 2026-12-28)

Reading depth: pages were opened with WebFetch, which returns a model-written summary of the page text, not the raw text.
"Paper body" = HTML version, first ~100k characters only (appendices/tail unread). "Abstract" = arXiv abs page only.
Acceptance: items 1-5 were also web-searched; items 6-12 rest on the arXiv page listing no venue (weaker check).
"Why wrong" and "cheap test" are my assessment, not the authors' claims (except where marked). Costs are rough guesses.

## 1. Waiting for Godel: Do Self-Improving Agents Improve at Improving?
https://arxiv.org/abs/2612.06167 (3 Dec 2026). Paper body (100k of 168k chars). No acceptance found.
- Idea: "editor advantage". The old and evolved editor edit the SAME target under equal budget; separates a better improver from a better starting point.
- Evidence: 3 benchmarks (Polyglot, Terminal-Bench 2.0, ARC-AGI-3 community), 5 editor models. Task reward always rose; editor advantage often not distinguishable from zero. In the Hyperagents ablation, adding log location + an explicit self-improvement objective to the starting prompt closed the gap.
- Why wrong: 3 targets x 3 edits is underpowered, so a null may be noise; harness-only edits, fixed control loop.
- Cheap test: take any evolved-harness lineage you have; swap editors on 3 targets x 5 edits. API cost only.
- Code: none found in the part read.

## 2. Verifiable Hidden Dynamics Play (Qwen technical report)
https://arxiv.org/abs/2609.27321 (23 Sep 2026). Paper body (100k of 144k). No acceptance found.
- Idea: sample and SOLVE an OR model first (inventory DP, routing, knapsack, LP), then render its dynamics as stateful tools. Reward is normalized utility against the solver optimum; no learned judge.
- Evidence: 3,300 environments at cents each; Qwen3.6-35B mean agentic score 0.204 -> 0.815 (GRPO, 34 steps); held on 8 unseen mechanism families; transfer to function calling, travel planning, E-Commerce Bench.
- Why wrong: in-family eval uses the same generator; external results on 5 runs per arm; authors and part of the eval are Alibaba; only OR-shaped worlds.
- Cheap test: 1 family (inventory), 7-9B model, a few hundred envs; measure transfer to tau2-bench. One GPU, days.
- Code: none found.

## 3. Selection Is Not Learning (HeirCommit / EvoHeir)
https://arxiv.org/abs/2610.22029 (15 Oct 2026). Paper body (100k of 125k). No acceptance found.
- Idea: a verified, learnable self-generated task does not imply a helpful update. Freeze the successor, test on fresh probes, commit only on paired gain; keep experience (data) even when weights are discarded.
- Evidence: harmful share of commits 47-77% -> 13-16% across R-Zero, Agent0, Skill-SP; keeps 78-87% of useful updates; 60/96 updates did not lower correct-answer NLL. 3 seeds; ~23.7% overhead (accounting units, not GPU-hours).
- Why wrong: zero threshold admits noise; repeated probing may overfit the probe distribution; trails Agent0 on 3 AIME cells.
- Cheap test: on a small R-Zero run, log paired probe gain per update and compare with random commits at the same rate.
- Code: no official repo found.

## 4. Beyond Gain: Measuring Skill Internalization for Agent Skill Retirement
https://arxiv.org/abs/2610.32322 (Oct 2026). Paper body (100k of 113k). No acceptance found.
- Idea: retire a skill by the UNAIDED score on a task synthesized from it, not by with/without gain (gain ~0 both when the model knows it and when nobody can do the task). Trust a high score only if a witness model gains from the skill.
- Evidence: 1,251 skills, 4 models; gain rules delete >half of uncovered skills; level-rule deletions cost -0.2 pts [-2.7, 2.4] on SkillsBench.
- Why wrong: parallel-forms reliability only 0.41 with one task per skill; target model judges itself; SkillsBench cannot separate the two rules.
- Cheap test: 50 skills, 3 tasks each, unaided vs aided. Under a day of API.
- Code: https://github.com/EverMind-AI/SkillCorpus/tree/main/skillcorpus/lifecycle ; data on HF EverMind-AI/skillcorpus-lifecycle

## 5. DAEDALUS: Bootstrapping Agent Memory from Self-Generated Tasks
https://arxiv.org/abs/2610.08048 (6 Oct 2026). Paper body (100k of 139k). No acceptance found.
- Idea: explorer invents tasks and tunes difficulty; a failure-derived heuristic is admitted only after the solver succeeds 3 times in a row with it. No seed tasks, no oracle.
- Evidence: +15.9 / +10.0 / +4.3 pts success on AppWorld / tau2 retail / AutomationBench; explorer-only memory HURT (35.7 vs 44.3 baseline); self-made tasks rank 9 models with Kendall tau 0.89. Not always above ACE/ExpeL.
- Why wrong: LLM judge (kappa 0.73-0.81) against self-written success conditions; 3 successes can reflect an easy task; one environment at a time.
- Cheap test: run on tau2 retail; ablate the 3-success gate against 0/1.
- Code: https://github.com/illuin-tech/daedalus

## 6. Self-Authored Verification Is Unreliable (SEAL loop)
https://arxiv.org/abs/2607.24300 (v2 Dec 2026). Paper body. No venue listed.
- Idea: agent keeps its self-written tests, but a hidden fixed audit returns only accept/reject against the incumbent.
- Evidence: Atari RAM policies, 6 models; better mean than unprotected on all; leaking audit numbers hurt (Doubao 35.1 -> 12.7). p=0.125, few seeds.
- Why wrong: toy domain; assumes a faithful audit exists. Cheap test: very cheap (ALE + API). Code: none found.
- Note: close in spirit to held-out gates already covered; the leak ablation is the new part.

## 7. Hindsight Meta-Experience Distillation (HMED)
https://arxiv.org/abs/2610.07979 (6 Oct 2026). Abstract. No venue listed.
- Idea: replay the same discovery state with old and new meta-skill; store the consequence, even for rejected revisions.
- Evidence: "consistently improves" on 3 benchmarks; no numbers seen. Why wrong: one paired replay is noisy. Cheap test: 10 paired replays, check sign stability. Code: none found.

## 8. AIDE^2: Recursive self-improvement of AI research agents
https://arxiv.org/abs/2609.26457 (22 Sep 2026). Abstract. No venue listed.
- Idea: outer loop rewrites the research agent, selected on hidden evals.
- Evidence: 7 successive improvements in 8 days, transfer to 4 held-out benchmarks, reward hacking 55% -> 32% without optimizing it.
- Why wrong: apparently one lineage; adaptive reuse of hidden evals. Cheap test: expensive. Code: none found.

## 9. SelfEvoSkill: Paired Execution Audits
https://arxiv.org/abs/2606.14239 (v2 Oct 2026). Abstract. No venue listed.
- Idea: diff matched runs with and without a skill, attribute the difference to passages, revise; no outcome labels.
- Evidence: 73.9% on 89 tasks, +17.2 pts over curated skill; matched pair ablation -4.6.
- Why wrong: behaviour difference is not quality; repeated revise/re-evaluate on the same task may fit it. Cheap test: 10 tasks. Code: none found.

## 10. Harness learning with a mistakes-withheld control
https://arxiv.org/abs/2611.11342 (Nov 2026). Abstract. No venue listed.
- Idea: compare notes from failures with the same process with failures withheld.
- Evidence: +4.0 pts from mistakes, but ~60% of the gain came from the search process; no gain in full conversations; 146/240 tool-use test items defective.
- Why wrong: 9B agent, small study. Cheap test: very cheap. Code: https://github.com/hopit-ai/harness-mistakes-artifacts

## 11. SPADE: Self-Play in Adaptive Synthetic Executable Environments
https://arxiv.org/abs/2608.19197 (v3 Aug 2026, "work in progress"). Abstract.
- Idea: one LLM writes Gym-style environments and acts in them; designer reward = solver's gap with vs without privileged hints.
- Evidence: 30B, +5.3 avg over fixed-env baseline on 8 benchmarks. Why wrong: hint gap can reward obscurity. Cheap test: moderate (RL). Code: https://github.com/spade-rl/spade

## 12. Unified Co-Evolution (UCoE)
https://arxiv.org/abs/2610.17609 (13 Oct 2026). Abstract. No venue listed.
- Idea: pick verifier programs by discrimination on their WEAKEST contrast family (response pairs differing in one declared property).
- Evidence: 57-59% preference over direct generation (modest); 36.06 -> 38.48 on verifiable sets. Why wrong: declared contrasts miss unlisted failures. Cheap test: cheap. Code: https://github.com/tianyi0216/Unified-Co-Evolution

## Excluded because accepted
- https://arxiv.org/abs/2612.36177 (verifier signals and spec violations): accepted, Findings of AAMAS 2027.
- https://arxiv.org/abs/2610.11464 (co-evolving inspectable graders): NeurIPS 2026 workshop per arXiv page/search.
