# Agents that improve from experience without rewriting their own code (checked 2026-12-28)

Caveat on method: pages were read through a fetch summarizer; several long HTML papers were only read up to 100k characters. Numbers are author-reported.

## 1. ACE: Agentic Context Engineering
- Q. Zhang, C. Hu, ..., J. Zou, K. Olukotun. SambaNova, Stanford, UC Berkeley.
- ICLR 2026 (arXiv comments "ICLR 2026; 32 pages"). https://arxiv.org/abs/2510.04618
- Method: Generator / Reflector / Curator; itemized playbook with usage counters; non-LLM delta merges; embedding dedup.
- Numbers: AppWorld offline 59.4 vs 46.0 ICL, 46.4 GEPA (DeepSeek-V3.1); +10.6% agents, +8.6% domain avg. 82.3% lower adaptation latency vs GEPA on AppWorld.
- Code: https://github.com/ace-agent/ace
- Weakness: needs a capable Reflector and reliable feedback. Without labels, online FiNER falls to 67.3 vs 70.7 base.
- Lesson: append and edit small items; never regenerate the whole memory. Gate writes on a real signal.

## 2. ReasoningBank
- S. Ouyang et al. Google Cloud AI Research, UIUC, Yale.
- ICLR 2026 (proceedings). https://arxiv.org/abs/2509.25140 ; https://proceedings.iclr.cc/paper_files/paper/2026/hash/980ea04d23d1f6908964eba2a74afe45-Abstract-Conference.html
- Method: distills strategy items from successes and failures; LLM self-judge labels outcomes; embedding retrieval; MaTTS (parallel/sequential test-time scaling).
- Numbers: WebArena SR 40.5 -> 48.8 (51.8 with MaTTS), Gemini-2.5-flash; SWE-Bench-Verified 34.2 -> 38.8. Mind2Web absolute SR very low (e.g. cross-task 3.5 -> 5.1).
- Code: https://github.com/google-research/reasoning-bank
- Weakness: self-judge is unverified ground truth; append-only store with no pruning.
- Lesson: store transferable strategies, including from failures, not raw trajectories.

## 3. GEPA
- L. Agrawal et al. (incl. Stoica, Zaharia, Khattab). Affiliations not checked.
- ICLR 2026 Oral. https://arxiv.org/abs/2507.19457
- Method: reflection over traces proposes prompt mutations; Pareto frontier of candidates.
- Numbers: vs GRPO +6% avg (up to 20%), up to 35x fewer rollouts, six tasks; >10% over MIPROv2.
- Code: https://github.com/gepa-ai/gepa
- Weakness: it is an offline optimizer needing a metric and train examples, not online lifelong learning; ACE's AppWorld comparison has it barely above ICL. Versions report different headline figures.
- Lesson: rich textual feedback plus a frontier of diverse candidates beats collapsing to one best prompt.

## 4. MemRL
- S. Zhang, ..., M. Wen. SJTU, Shanghai Innovation Institute, Xidian, NUS, MemTensor.
- NeurIPS 2026 poster. https://neurips.cc/virtual/2026/poster/154245 ; https://arxiv.org/abs/2601.03192
- Method: frozen LLM; Intent-Experience-Utility triplets; two-phase retrieval (similarity, then learned Q-value).
- Numbers: average cumulative success 0.798 vs 0.760 for best baseline MemP (+3.8 pts); ALFWorld 0.981 vs 0.919.
- Code: https://github.com/MemTensor/MemRL
- Weakness: modest margin; noisy credit assignment with multiple retrieved memories; needs environment reward.
- Lesson: rank memories by measured usefulness, not similarity alone.

## 5. SkillRL
- P. Xia, ..., H. Yao. UNC, UCSD, NEC Labs, Berkeley and others.
- NeurIPS 2026 poster. https://neurips.cc/virtual/2026/poster/156011 ; https://arxiv.org/abs/2602.08234
- Method: hierarchical SkillBank distilled from successes and failures; SFT cold start then GRPO; skills refreshed from failed validation trajectories.
- Numbers: ALFWorld 89.9 vs 77.6 GRPO; WebShop 72.7 vs 66.1; search QA 47.1 vs 38.5 Search-R1.
- Code: https://github.com/aiming-lab/SkillRL
- Weakness: o3 teacher for distillation; Qwen2.5-7B below the self-distillation threshold; ~30h on 8 H100 per experiment. Not a pure "frozen model" method.
- Lesson: skill quality is bounded by the distiller.

## 6. Useful Memories Become Faulty When Continuously Updated by LLMs
- D. Zhang, Y. Lin, Z. Wu, Y. Sun, B. Li, D. Li, H. Peng. Affiliations not listed.
- arXiv only, NOT peer reviewed (v2 Aug 2026). https://arxiv.org/abs/2605.12978
- Method: compares LLM-consolidated memory with raw episodic control on ARC-AGI and a Retain/Delete/Consolidate stream.
- Numbers: GPT-5.4 fails 54% of problems it previously solved without memory, even consolidating ground-truth solutions; keeping raw episodes doubles accuracy vs forced consolidation.
- Code: none linked.
- Weakness: narrow (ARC-AGI; abstract only read); no peer review.
- Lesson: keep raw episodes as source of truth; make consolidation optional and evaluated.

## 7. How Memory Management Impacts LLM Agents (experience-following)
- Z. Xiong, Z. Xiang, et al. Harvard, Georgia, Michigan State, Minnesota.
- arXiv only / venue unconfirmed. https://arxiv.org/abs/2505.16067
- Method: controlled study of memory addition and deletion policies.
- Numbers: add-all worse than fixed memory (EHRAgent 16.75 fixed, 13.05 add-all, 38.50 strict evaluator).
- Code: https://github.com/yuplin2333/agent_memory_manage
- Weakness: mostly GPT-4o-mini; no merging/reflection studied; "strict" is human-level/oracle-like.
- Lesson: the evaluator that admits memories matters most; errors replicate through retrieval.

## 8. SkillsBench
- X. Li et al. (77 authors).
- arXiv only, NOT peer reviewed. https://arxiv.org/abs/2602.12670
- Numbers: v4: curated skills 33.9% -> 50.5% pass (87 tasks, 18 model-harness configs). Earlier version: self-generated skills gave negligible/negative gain (about -1.3 pts per a secondary survey); v4 abstract no longer mentions that condition, so verify before citing.
- Code: no link on arXiv page.
- Weakness: self-generated skills were written before attempting tasks or seeing feedback, so it does not test learning from experience.
- Lesson: unaided self-authoring is not experience.

## 9. R-Zero
- C. Huang, W. Yu, et al. Tencent AI Seattle Lab, WashU, UMD, UT Dallas.
- ICLR 2026 (proceedings). https://arxiv.org/abs/2508.05004
- Method: Challenger (rewarded for ~50% solver agreement) and Solver (majority-vote pseudo-labels) co-evolve with GRPO.
- Numbers: Qwen3-4B-Base math average 42.57 -> 49.93 (table); abstract says +6.49 (text/table inconsistencies). Pseudo-label accuracy 79% -> 63% over training.
- Code: https://github.com/Chengsong-Huang/R-Zero
- Weakness: label drift and later collapse; verifiable domains only. Weight training, not an agent loop.
- Lesson: self-consistency is not verification; monitor label accuracy against an external probe.

## 10. Absolute Zero
- A. Zhao et al. Tsinghua, BIGAI, Penn State.
- NeurIPS 2025 poster. https://neurips.cc/virtual/2025/poster/116121 ; https://arxiv.org/abs/2505.03335
- Method: one model proposes and solves code reasoning tasks (deduction/abduction/induction); Python executor verifies.
- Numbers: AZR-Coder-7B 50.4 overall vs 48.6 previous best zero-style.
- Code: https://github.com/LeapLabTHU/Absolute-Zero-Reasoner
- Weakness: executor-bound, deterministic programs only; reported concerning "uh-oh" reasoning traces.
- Lesson: an executable verifier is what makes self-curriculum safe to optimize against.

## 11. Agent Workflow Memory
- Z. Wang, J. Mao, D. Fried, G. Neubig (CMU/MIT; affiliations not checked).
- ICML 2025 (PMLR 267). https://proceedings.mlr.press/v267/wang25bx.html
- Method: induces reusable workflows from past trajectories, offline or online.
- Numbers: relative success +24.6% Mind2Web, +51.1% WebArena; online gains 8.9 to 14.0 pts as train-test gap widens.
- Code: https://github.com/zorazrw/agent-workflow-memory
- Weakness: relative figures; web tasks only; ReasoningBank reports AWM below no-memory on one backbone (Claude-3.7: 40.8 vs 41.7).
- Lesson: abstract away instance detail so memory transfers.

## 12. Self-Generated In-Context Examples Improve LLM Agents
- V. Sarukkai, Z. Xie, K. Fatahalian (Stanford; affiliation not checked).
- NeurIPS 2025 poster. https://neurips.cc/virtual/2025/poster/117579 ; https://arxiv.org/abs/2505.00234
- Method: database of own successful trajectories as exemplars; population-based and exemplar-level curation.
- Numbers: ALFWorld 73 -> 89 naive accumulation, up to 93 (venue abstract); Wordcraft 55 -> 64; InterCode-SQL 75 -> 79.
- Code: none linked on arXiv.
- Weakness: needs success signal; repetitive benchmarks favor exemplar reuse.
- Lesson: the plain "keep your successes" baseline is strong; compare against it.

## 13. SEAL: Self-Adapting Language Models
- A. Zweiger, J. Pari, H. Guo, E. Akyurek, Y. Kim, P. Agrawal (MIT; affiliation not checked).
- NeurIPS 2025 (proceedings). https://arxiv.org/abs/2506.10943
- Method: model writes self-edits (training data, hyperparameters); RL rewards post-update performance. Changes weights, not code.
- Numbers: SQuAD no-passage 33.5 -> 47.0 (GPT-4.1 synthetic data 46.3); few-shot ARC 72.5% vs 20% without RL.
- Code: https://jyopari.github.io/posts/seal
- Weakness: forgetting across sequential edits; 30-45 s per reward; loses to GPT-4.1 data in continued pretraining. Not learning from agent trajectories.
- Lesson: weight updates need explicit retention tests.

## 14. Evolving Verifiers (UCoE)
- T. Xu, H. Wang.
- NeurIPS 2026 WORKSHOP poster (Test-Time Continual Learning Agents). https://neurips.cc/virtual/2026/165587
- Method: generates candidate verifiers, selects by worst-group performance on controlled contrasts; re-proposes as agent behavior shifts.
- Numbers: Arena-Hard-v2 pairwise 57.2% (Qwen3-8B), 59.1% (GPT-5.4) vs direct generation.
- Code: none listed.
- Weakness: small margins over chance-level 50%; workshop only.
- Lesson: verifiers go stale as the agent changes; re-test them.

## Not verified / excluded
- A-MEM is confirmed NeurIPS 2025 (proceedings) but not analysed. SkillX has an ICML listing (https://icml.cc/virtual/2026/82632), not analysed. Dynamic Cheatsheet venue unconfirmed. Voyager itself not re-checked.
