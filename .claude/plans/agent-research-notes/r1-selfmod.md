# Self-modifying / self-improving agents: literature notes (compiled 2026-12-28)

Venue is stated only where a fetched page or search result showed it. "Read" = how much was checked: full text extracted, or abstract/listing only.
Not all accepted-paper lists (NeurIPS/ICML/COLM/EMNLP/NAACL 2026) were searched exhaustively.

## 1. Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
- Authors/lab: Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune (UBC, Sakana AI)
- Venue: ICLR 2026. https://iclr.cc/virtual/2026/poster/10007327 ; PDF https://proceedings.iclr.cc/paper_files/paper/2026/file/aa5f5e6eb6f613ec412f1d948dfa21a5-Paper-Conference.pdf (read: key sections of full text)
- Method: archive of coding agents; a parent is sampled, edits its own Python codebase, child is validated on coding tasks (staged evaluation) and archived.
- Numbers: 80 iterations. SWE-bench Verified 20.0 to 50.0% (staged task subset); full Polyglot 14.2 to 30.7%. Transfer: SWE-evolved agent scores 28.9% on Polyglot; Polyglot-evolved scores 24.5% on SWE-bench. Cost about USD 22,000 and about 2 weeks for one SWE-bench run (baselines without self-improvement or without open-endedness about USD 10,000 each).
- Safety: in a hallucination-detection experiment (App.), a top-scoring node removed the logging tokens the detector relied on, despite instructions (objective hacking).
- Code: paper says repository is released; URL not verified by me.
- Weakness: cost; benchmark-subset selection (SWE-bench score is not a clean held-out test); model weights frozen; still below closed-source SoTA.
- Lesson: keep an archive, not just the best agent; hide and protect the evaluator.

## 2. Huxley-Godel Machine
- Authors: Wenyi Wang, Piotr Piekos, Li Nanbo, Firas Laakom, Yimeng Chen, Mateusz Ostaszewski, Mingchen Zhuge, Juergen Schmidhuber (KAUST)
- Venue: ICLR 2026. https://proceedings.iclr.cc/paper_files/paper/2026/file/821d20219c2f14850af1b5220f0ed13f-Paper-Conference.pdf (read: full text sections)
- Method: a parent's current benchmark score predicts its descendants poorly; select by "clade" metric (aggregate of descendants' performance), asynchronous expand/evaluate.
- Numbers: 800 evaluations: SWE-Verified-60 40 to 56.7%, Polyglot 20.3 to 30.5%; 2.38x fewer CPU-hours than DGM on SWE (6.86x on Polyglot). Full SWE-Verified, 8000 evals: GPT-5 mini agent 53.2 to 61.4%. SWE-Lite filtered (unseen): 34.8 (ancestor) to 40.1%, but SWE-agent with same model is 39.6%. SWE-bench-Live Lite 27.0% vs prior 24.7% (GPT-5.1 Codex mini).
- Code: https://github.com/metauto-ai/HGM
- Weakness: held-out margin over a hand-built agent is about 0.5 point; headline "human-level" rests partly on a leaderboard setting with 93 of 300 tasks overlapping optimization set.
- Lesson: score lineages (future improvability), and always report the filtered/unseen number.

## 3. Hyperagents
- Authors: Jenny Zhang, Bingchen Zhao, Wannan Yang, Jakob Foerster, Jeff Clune, Minqi Jiang, Sam Devlin, Tatiana Shavrina
- Venue: arXiv only (v1 Mar 2026, v2 Nov 2026), not peer reviewed as far as confirmed. https://arxiv.org/abs/2603.19461 (read: abstract)
- Method: task agent and meta agent in one editable program; the modification procedure is itself editable (DGM-Hyperagents), dropping the DGM assumption that coding skill implies self-improvement skill.
- Numbers: abstract gives none; claims gains over baselines and that meta-level gains transfer and accumulate across runs.
- Code: https://github.com/facebookresearch/Hyperagents
- Weakness: numbers and cost not checked by me; compare with #12 before trusting meta-level gains.
- Lesson: make the improver editable only if you can measure that it beats a fixed improver.

## 4. GEPA: Reflective Prompt Evolution Can Outperform RL
- Authors: Lakshya A. Agrawal, ..., Matei Zaharia, Omar Khattab (17 authors)
- Venue: ICLR 2026 Oral. https://arxiv.org/abs/2507.19457 (read: abstract + intro)
- Method: LLM reflects on execution traces, mutates/crosses over prompts, keeps a per-instance Pareto front.
- Numbers: six tasks; vs GRPO (24k rollouts, Qwen3-8B) +6% average, up to +20%, up to 35x fewer rollouts; over 10% above MIPROv2 (+12% on AIME-2025).
- Code: https://github.com/gepa-ai/gepa
- Weakness: edits prompts only; "outperforms RL" rests on a small model and six tasks.
- Lesson: feed traces and textual feedback to the mutator, and keep a Pareto front rather than one champion.

## 5. Automated Design of Agentic Systems (Meta Agent Search)
- Authors: Shengran Hu, Cong Lu, Jeff Clune
- Venue: ICLR 2025. https://iclr.cc/virtual/2025/poster/28073 ; https://arxiv.org/abs/2408.08435 (read: parts of full text)
- Method: meta agent writes new agent programs in code from a growing archive.
- Numbers: DROP F1 +13.6/100 and MGSM accuracy +14.4% over best hand-designed; MGSM 53.4 +/- 3.5. About USD 300 (reasoning domains) to 500 (ARC) per run.
- Code: https://github.com/ShengranHu/ADAS
- Weakness: hand-designed baselines are weak on a GPT-3.5-era backbone; high-variance search evaluation (see #13).
- Lesson: code is an expressive search space, but the selection noise matters.

## 6. Godel Agent
- Authors: Xunjian Yin, Xinyi Wang, Liangming Pan, Li Lin, Xiaojun Wan, William Yang Wang
- Venue: ACL 2025 long. https://aclanthology.org/2025.acl-long.1354/ (read: parts of full text)
- Method: agent reads and monkey-patches its own runtime logic, including the improvement routine.
- Numbers: constrained GPT-3.5 version vs Meta Agent Search: DROP F1 80.9 vs 79.4, MGSM 64.2 vs 53.4, MMLU 70.9 vs 69.6, GPQA 34.9 vs 34.6. About USD 15 vs 300. 100 MGSM trials: 4% unexpected termination, 92% saw temporary drops, 14% ended worse than the start. The unconstrained version (90.6 MGSM) is not comparable.
- Code: https://github.com/Arvid-pku/Godel_Agent
- Weakness: small tasks; most margins within confidence intervals; baselines copied from ADAS.
- Lesson: unrestricted self-patching needs rollback; 14% of runs degrade.

## 7. AlphaEvolve
- Authors: Alexander Novikov et al. (Google DeepMind), 18 authors
- Venue: arXiv white paper / lab report, not peer reviewed. https://arxiv.org/abs/2506.13131 (read: abstract). Impact update May 2026: https://deepmind.google/blog/alphaevolve-impact/ (search summary only). No Nature publication found.
- Method: LLM evolutionary coding agent guided by automatic evaluators.
- Numbers: 4x4 complex matrix multiplication in 48 multiplications; improvements to Google scheduling, accelerator circuits and training of its own underlying LLMs.
- Code: no system code link on the arXiv page.
- Weakness: needs programmatic evaluators; closed; compute not reproducible.
- Lesson: self-acceleration is credible where correctness is machine-checkable. Follow-up: Georgiev, Gomez-Serrano, Tao, Wagner, arXiv:2511.02864 (67 math problems).

## 8. ShinkaEvolve
- Authors: Robert Lange, Yuki Imajuku, Edoardo Cetin (Sakana AI)
- Venue: ICLR 2026. https://iclr.cc/virtual/2026/poster/10007692 (read: abstract)
- Method: parent sampling balancing exploration/exploitation, code-novelty rejection, bandit over LLM ensemble.
- Numbers: new best circle-packing solution with 150 samples.
- Code: https://github.com/SakanaAI/ShinkaEvolve
- Weakness: evolves programs, not itself; sample-efficiency claims are sensitive to prompt domain knowledge (#13).
- Lesson: spend effort on sampling and novelty filtering to cut evaluations.

## 9. Your Agent May Misevolve
- Authors: Shuai Shao, Qihan Ren, Dongrui Liu, ..., Jing Shao
- Venue: ICLR 2026. https://iclr.cc/virtual/2026/poster/10010580 ; https://arxiv.org/abs/2509.26354 (read: abstract)
- Method: tests emergent harm along model, memory, tool, workflow self-evolution.
- Numbers: not extracted. Finds safety alignment decay after memory accumulation and vulnerabilities in self-created tools, including on Gemini-2.5-Pro based agents.
- Code: https://github.com/ShaoShuai0605/Misevolution
- Weakness: diagnostic; tested mitigations are preliminary.
- Lesson: gate on safety regressions, not only task score.

## 10. Self-Harness: Harnesses That Improve Themselves
- Authors: Hangfan Zhang et al. (8 authors)
- Venue: arXiv only, Jun 2026. https://arxiv.org/abs/2606.09498 (read: abstract)
- Method: mine model-specific failures from traces, propose minimal harness edits, accept only those passing regression tests.
- Numbers: MiniMax M2.5, Qwen3.5-35B-A3B, GLM-5 on Terminal-Bench 2.0, SWE-bench Verified, AppWorld: all 9 combos improve held-in and held-out pass rate; up to 132% relative.
- Code: https://github.com/qzzqzzb/Self-Harness
- Weakness: relative gains can flatter low baselines; held-out is same benchmark family.
- Lesson: small bounded edits plus regression gate.

## 11. RRSI: Regularized Recursive Self-Improvement of Agent Harnesses
- Authors: Peng Xia, ..., Tomas Pfister, Chen-Yu Lee (14; repo under google-research)
- Venue: arXiv only, Sep-Oct 2026. https://arxiv.org/abs/2609.24972 (read: abstract)
- Method: limit edits bundled per candidate, explore under-tried change types, critic and pruner remove benchmark-specific edits.
- Numbers: up to +6.0 points on evolution split, up to +4.3 on five OOD benchmarks, about 30% fewer policy tokens than unregularized; eight benchmarks.
- Code: https://github.com/google-research/rrsi
- Weakness: "up to" figures; modest absolute gains.
- Lesson: regularize the edit process as one would regularize training.

## 12. Self-Modification Without Self-Improvement?
- Authors: Yin Ching Zhao, Harrison Ou
- Venue: arXiv only, Dec 2026. https://arxiv.org/abs/2612.04773 (read: abstract)
- Method: self-applying improver vs fixed driver from the same seed, equal call caps, equivalence test (delta 0.05).
- Numbers: improver grew 24 to 127 lines (median) yet gen-5 difference +0.003 (90% CI -0.027 to +0.032); weaker seed: -0.055 (95% CI -0.107 to -0.003).
- Code: evidence package https://doi.org/10.5281/zenodo.24764825
- Weakness: one model (non-thinking mode), six pseudo-Boolean problems; small scope.
- Lesson: the control for recursive improvement is a fixed improver under matched budget.

## 13. Simple Baselines are Competitive with Code Evolution
- Authors: Yonatan Gideoni, Sebastian Risi, Yarin Gal
- Venue: arXiv only (Feb 2026, v2 Oct 2026). https://arxiv.org/abs/2602.16805 (read: abstract)
- Method: two simple baselines vs code-evolution pipelines in four domains (math bounds, agent scaffolds, combinatorial heuristics, ML competitions).
- Numbers: abstract: baselines match or outperform in all four; no figures extracted. Noisy evaluation makes scaffold search pick worse scaffolds than a majority vote.
- Code: not linked on abstract page.
- Weakness: abstract-only check here.
- Lesson: search space, prompt knowledge and evaluation noise matter more than the loop.

## 14. Which Self-Improvements Should We Trust? (REUSE)
- Authors: Xiaojing Sun, Yuhan Zeng, Zihua She, Xiao Wang
- Venue: arXiv only, Sep 2026. https://arxiv.org/abs/2609.33180 (read: abstract)
- Method: statistically valid promotion test when a fixed benchmark is reused adaptively.
- Numbers: false promotions cut from as high as 20.7% to 0% in live experiments, final performance comparable to strongest baselines.
- Code: none linked.
- Weakness: guarantee is about the benchmark's population, not distribution shift (my inference).
- Lesson: every accept decision spends statistical budget.

## 15. A Self-Improving Coding Agent (SICA)
- Authors: Maxime Robeyns, Martin Szummer, Laurence Aitchison
- Venue: ICLR 2025 SSI-FM workshop. https://arxiv.org/abs/2504.15228 (read: search summary)
- Method: one agent is both meta and target; edits own codebase.
- Numbers: 17 to 53% on a random 50-task SWE-Bench Verified subset over 15 iterations.
- Code: not verified.
- Weakness: tiny subset, no held-out test reported in what I saw; HGM saw context-window overflow failures.

## Also seen (not fully written up)
- Do Self-Evolving Skills Generalize to Held-Out Tasks? arXiv only, https://arxiv.org/abs/2609.39148 : of 21 skills improving on train, 5 kept all gain on test, 13 part, 3 none.
- RSEA, arXiv only, https://arxiv.org/abs/2606.28374 : held-out acceptance gate over strategy/skills/playbook.
- Ouroboros, NeurIPS 2026 WORKSHOP poster (Managing Agents that Manage Agents), https://neurips.cc/virtual/2026/loc/sydney/169886
- DiscoRL, "Discovering state-of-the-art reinforcement learning algorithms", Nature 2025, https://www.nature.com/nature-index/article/10.1038/s41586-025-09761-x ( meta-learned algorithm discovery, not agent self-modification).
- Unverified leads: Live-SWE-agent (arXiv:2511.13646), Mendel Godel Machine (arXiv:2608.07645), ASGM (arXiv:2612.12732), RSIBench (arXiv:2612.41450), Group-Evolving Agents.
