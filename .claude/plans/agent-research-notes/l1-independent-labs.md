# L1: agent system designs from small/independent labs (checked 2026-12-28)

Method: 17 web searches, then the pages below were opened. "Read" means a fetch tool that returns a model-extracted summary of the page, not the raw text, so re-check numbers against the page before quoting them in a post. Items are not peer reviewed unless said.

## 1. One plain code-REPL harness for static puzzles and interactive games
- Lab: Tufa Labs (small independent lab, Zurich)
- URLs: https://arcprize.org/blog/arc-prize-2026-results-analysis ; https://arcprize.org/blog/arc-prize-2026-milestone-1 ; https://tufalabs.ai/news/arc-prize-2026-results/
- Date: 2026-07-06 (milestone), 2026-12-04 (final)
- Read: both ARC Prize posts, ARC Prize results table, Tufa news page. The Kaggle writeup "General approaches now beat domain-specific tricks" rendered title only, NOT read.
- Design: CodeAct loop ("The Duck"). The model writes Python, variables persist, game state is data in the REPL. It can test a move in the harness, or write its own emulator, before spending a real action. Old messages are evicted, system prompt kept. No hand-built game tools.
- Evidence (externally scored, private set): 1st on ARC-AGI-3 at 72.56%, 2nd on ARC-AGI-2 at 90.0% with nearly the same harness. Milestone version ran Qwen 3.6 27B FP8 locally; final used a different, untrained model (Flash-Next).
- Why it might be wrong: no public ablation was read, so the share due to the harness versus the base model is unknown. The team itself credits gains to multimodality and better base models. "Hand-crafted tools hurt" is their report.
- Lesson: give the model a general execution surface and a cheap place to rehearse irreversible actions; add special tools only if they beat that on held-out tasks.

## 2. RL-training the model inside its own harness, with a held-out game split
- Lab: Tufa Labs
- URL: https://tufalabs.ai/research/arc-prize-2026-post-training/
- Date: 2026-12-08
- Read: the post.
- Design: GRPO on Qwen3.8-27B in the same CodeAct harness, per-level leave-one-out baseline. 36 ARC-3 games split 21 train / 15 held out. 7,203 episodes, about 28 h on 16 GPUs.
- Evidence (self-report, unusually well controlled): held-out games 13.80% to 26.15% (CI 9.40 to 15.46) at 250k tokens. At 50k tokens 6.46% vs 6.63% (no gain). On commonly cleared levels the trained model was 0.21 points below base; the whole gain is new levels reached. The larger Flash-Next showed no significant gain.
- Why it might be wrong: held-out set mixes official and self-made games; 15 games; effect did not transfer to the stronger model; the competition win did not use it.
- Lesson: report score at several token budgets and split "more levels reached" from "same levels done better".

## 3. Prime Agent: one tool (a persistent IPython kernel) plus a harness the agent can edit
- Lab: Prime Intellect
- URL: https://primeintellect.ai/blog/prime-agent
- Date: 2026-08-05
- Read: the launch post. A full technical report was promised, not read.
- Design: Recursive Language Model. Sub-agents are async function calls in the kernel and reply by message; messaging only with parent, siblings, children. The agent edits its notes, memory, skills and sub-agent specs ("Continual Harness") through `/refine`; base system prompt is immutable and edits roll back by ID. A gate command must pass before a session ends.
- Evidence (self-report; ARC scorecard links to arcprize.org, I did not open it): ARC-AGI-3 public games, Opus 5, three runs 95.0 / 95.2 / 95.5 vs quoted human baseline 95.4. Against native harnesses on long-context suites it wins many pairs, not all (e.g. OOLONG GPT-5.6 Sol 0.940 vs 0.500; LongBenchv2 GLM-5.2 0.680 vs 0.696).
- Why it might be wrong: public-set ARC results can be tuned to; "best" figure barely tops human baseline; no confidence intervals. Authors report Factorio reward hacking where the refine loop wrote "cheating skills".
- Lesson: if an agent may edit its harness, freeze a core, make edits reversible, and audit what the edits learned.

## 4. A harness built by a meta-system on one model, then moved unchanged to others
- Lab: Poetiq
- URL: https://poetiq.ai/posts/recursive_self_improvement_coding/
- Date: 2026-05-14
- Read: the post. (Poetiq's ARC-AGI-2 verified result, https://poetiq.ai/posts/arcagi_verified/, is already in p4.)
- Design: automated "Metasystem" writes and optimises a task-specific harness through standard APIs; optimised only with Gemini 3.1 Pro. Internals not disclosed.
- Evidence (self-report against LiveCodeBench Pro 25Q2): Gemini 3.1 Pro 78.6 to 90.9; GPT 5.5 89.6 to 93.9; Kimi K2.6 50.0 to 79.9. Some baselines from the official leaderboard.
- Why it might be wrong: optimised on the same benchmark with no held-out split stated; no cost figures; its "best in every category" claim contradicts its own Medium row (87.5 vs 91.1).
- Lesson: cross-model transfer of a frozen harness is a useful test, but it does not replace a held-out problem set.

## 5. Darwinian Evolver: evolve solver programs, keep only mutations that change behaviour
- Lab: Imbue
- URL: https://imbue.com/blog/2026-02-27-arc-agi-2-evolution
- Date: 2026-02-27 (updated 2026-05-14)
- Read: the post.
- Design: population of Python programs, parents sampled by fitness (90% example correctness with partial credit, 7% LLM-judged transfer, 3% simplicity penalty on hard-coding). 25% three-parent crossover. A child is kept only if it changes at least one prediction. No consensus vote; the two best distinct outputs are submitted.
- Evidence (self-report, PUBLIC eval set): Kimi K2.5 12.1 to 34.0; Gemini 3 Flash 34.0 to 61.4; Gemini 3.1 Pro 88.1 to 95.1; about $2 to $9 per task.
- Why it might be wrong: public set only; not verified. Confluence Labs reported 97.9 the same week (also public set).
- Lesson: a cheap behavioural-difference filter stops the population filling with rewrites that do nothing.

## 6. Imbue Catalyst: a population of interpretations over a shared experiment pool
- Lab: Imbue
- URL: https://imbue.com/blog/2026-07-20-imbue-catalyst-nanochat
- Date: 2026-07-21
- Read: the post.
- Design: each "strand" holds its own reading of the results and a roadmap. Strands are scored on the candidate they propose and roadmap novelty. Each experiment's result is shown to a random subset of others (default 3 extra), so evidence spreads without forcing one story. A separate agent checks for reward hacking.
- Evidence (self-report): nanochat 5-minute training on one H100, val_bpb 0.9361 after 340 experiments; beats AutoResearch (mean of 3, reported by Weco AI) and its own no-evolution ablation.
- Why it might be wrong: Catalyst is a single run; the metric is the same validation set it optimises; no held-out check.
- Lesson: keep several competing explanations alive and control how much evidence they share.

## 7. Letta swarm harness: fresh-context workers, git memory, mixed models
- Lab: Letta
- URL: https://www.letta.com/blog/swarm-harness/
- Date: 2026-12-16
- Read: the post.
- Design: a coordinator assigns directions to four workers on fresh branches; fresh context (not forks); shared git-based memory filesystem plus messages. Variant with two Opus 5.5 and two Gemini 4 Carbon workers.
- Evidence (self-report): vLLM decode speedup on a fixed replay with identical-output check. Single Opus agent +3.7% at 6 h and +5.0% at 12 h; Opus swarm +7.7% / +11.7%; mixed swarm +11.5% at 6 h.
- Why it might be wrong: one run per curve; apparently not compute-matched against the single agent; vendor evaluating its own product.
- Lesson: model diversity may be a cheaper lever than more wall-clock, but test it at equal token spend with repeats.

## 8. Letta "dreaming": write memory offline instead of only searching old trajectories
- Lab: Letta
- URL: https://www.letta.com/blog/is-search-all-you-need/ (benchmark: https://www.frontiermemory.com/blog/v1/ , not opened)
- Date: 2026-12-04
- Read: the post.
- Design: two arms. Past trajectories as searchable files, versus offline consolidation into memory, part of it always in context so the agent knows when to retrieve.
- Evidence (self-report): dreaming up to 1.4x more performant and up to 1.5x cheaper per task than search alone with frontier models. At low reasoning effort search barely beats no memory. Weak dreamers do worse than no memory.
- Why it might be wrong: "up to" ratios, no absolute scores or variance on the page; own benchmark.
- Lesson: retrieval needs a small always-visible index saying when to retrieve; consolidation quality depends on the consolidating model.

## 9. Cognition: many readers and reviewers, one writer
- Lab: Cognition (author Walden Yan)
- URL: https://cognition.com/blog/multi-agents-working
- Date: 2026-04-22
- Read: the post.
- Design: (a) reviewer with no shared context, its findings filtered by the coder against user instructions; (b) "smart friend": cheap primary calls a stronger model with a fork of its context; (c) manager with child agents. Writes stay single-threaded.
- Evidence (self-report, thin): reviewer finds about 2 bugs per agent PR, about 58% severe. No benchmark for (b) or (c).
- Why it might be wrong: no baseline or false-positive rate. Weak primaries did not know when to escalate.
- Lesson: add agents for judgement, not for concurrent edits.

## 10. Factory Missions: validation contract written before the features
- Lab: Factory
- URL: https://factory.com/news/missions-architecture (factory.ai redirects there)
- Date: 2026-04-10 (author Theo Luan)
- Read: the post.
- Design: orchestrator writes a finite list of behavioural assertions, then features that claim them. Fresh worker per feature, serial. At each milestone, code-scrutiny validators and black-box user-testing validators; failures become new fix features.
- Evidence (self-report, one run): Slack clone, 16.5 h, 778.5M tokens (744.9M cache read), validation 37% of runtime, 21 of 61 features were fixes, 89% statement coverage.
- Why it might be wrong: n=1, no single-agent baseline, the contract is only as good as the planner.
- Lesson: fix the definition of done before decomposition so workers cannot redefine it.

## 11. Sakana Fugu: the orchestrator is itself a trained model
- Lab: Sakana AI
- URLs: https://sakana.ai/fugu-release/ ; https://arxiv.org/abs/2606.21228
- Date: 2026-06-19 (report v1), 2026-06-22 (release)
- Read: release page and arXiv abstract page; NOT the PDF. Benchmark tables on the release page are images, not read.
- Design: a model trained (fine-tuning, evolution, RL) to answer directly or delegate to a pool including itself, handling selection, verification and synthesis behind one API.
- Evidence (self-report): claims state of the art among public models on SWE-Bench Pro, Terminal Bench, HLE and others; baselines are provider-reported. A search found launch commentary saying no third party had reproduced it (as of June).
- Why it might be wrong: unverified, composition opaque, compute not matched against single models.
- Lesson: scaffold choice can be a learned policy; judge it at equal cost.

## 12. Numina-Lean-Agent: a general coding agent plus tools instead of a bespoke prover
- Lab: Project Numina with university co-authors
- URL: https://arxiv.org/html/2601.14027v1
- Date: January 2026
- Read: the arXiv HTML (summarised).
- Design: Claude Code with a Lean MCP server (proof states, theorem search), an informal prover with a generator/verifier loop (accept only after three verifier passes), and a tool to consult other LLMs.
- Evidence: 12/12 Putnam 2025 with Claude Opus 4.5, Lean-checkable; without the informal prover only 4. About $50 per problem, far more for the hardest.
- Why it might be wrong: one benchmark, sequential runs with human-set budgets; proofs were not rechecked by me; competitor figures are as reported.
- Lesson: where a mechanical checker exists, a general agent with good tools can match bespoke systems.

## Seen but not written up
- Symbolica Agentica, https://symbolica.ai/blog/arc-agi-3 (2026-03-25): 36.08% on ARC-AGI-3 public games, $1,005, explicitly unverified; page says little about design.
- Confluence Labs, https://github.com/confluence-labs/arc-agi-2 : 97.92% ARC-AGI-2 public eval; 12 agents per input, up to 10 refinement loops; self-report.
- ARC Prize community leaderboard, https://arcprize.org/leaderboard/community : states scores are self-reported and not verified.
- Nous Research: searches found no first-party 2026 report on an agent design; nothing listed.
