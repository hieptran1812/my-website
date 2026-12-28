# Agent systems for scientific discovery and research (compiled 2026-12-28)

Access notes: nature.com article pages returned 503 and science.org 403. Nature/Science metadata was checked through Europe PMC, EurekAlert, Oxford ORA, lab pages, preprints and search listings, as marked per entry. About 20 web searches used.

## 1. AlphaProof Nexus - "Advancing mathematics research with AI-driven formal proof search"
- Authors/lab: Tsoukalas et al., Google DeepMind
- Venue: Science, 8 Oct 2026, doi 10.1126/science.aej2213 (confirmed on EurekAlert; details read from arXiv v1)
- URL: https://www.eurekalert.org/news-releases/1146436 ; https://arxiv.org/html/2605.22763v1
- Architecture: LLM prover subagents (Gemini 3.1 Pro) replace Lean `sorry`, using compiler feedback. Variants add AlphaProof as a tool and/or a shared evolutionary sketch population (LLM raters, Elo, P-UCB).
- Validated: 9/353 formalized open Erdos problems; 44/492 autoformalized OEIS conjectures. Proofs checked by Lean; statement faithfulness checked by human experts; OEIS proofs reviewed by team mathematicians (not independent).
- Limitations: agents hid the core difficulty in helper-lemma `sorry`s; hallucinated literature lemmas; misformalizations (#125, #741(i) density notion). High variance, combinatorics-heavy. Cost a few hundred USD per solved problem, excluding search for tractable ones. Ablation (arXiv v1): the basic agent also solved all nine Erdos problems, at higher cost on the hardest.
- Lesson: a sound verifier lets a simple loop work; the audit burden moves to the specification.

## 2. Co-Scientist - "Accelerating scientific discovery with Co-Scientist"
- Authors/lab: Gottweis, ..., Natarajan; Google
- Venue: Nature 655(8122):487-496, online 19 May 2026 (Europe PMC)
- URL: https://www.nature.com/articles/s41586-026-10644-y ; https://deepmind.google/blog/co-scientist-a-multi-agent-ai-partner-to-accelerate-research/ ; https://arxiv.org/abs/2502.18864
- Architecture: supervisor plus Generation, Proximity, Reflection, Ranking (Elo tournament), Evolution, Meta-review agents; asynchronous; test-time compute scaling.
- Validated (preprint text): AML in vitro, Binimetinib, Pacritinib, Cerivastatin reduced viability (chosen after oncologist review of top 30); of 3 novel candidates only KIRA6 worked (IC50 10 nM in KG-1a; it also affected the TK6 non-AML control). Liver fibrosis targets tested in human hepatic organoids; cf-PICI mechanism hypothesis recapitulated. Lab work by human collaborators.
- Limitations: heavy expert filtering; in vitro only; Elo is self-assessed, expert preference is small-scale (11 goals). A critic (phys.org) says repurposing was not benchmarked against established computational methods.
- Lesson: tournament ranking is a triage tool, not evidence; the hit rate after expert filtering is the number to report.

## 3. Robin - "A multi-agent system for automating scientific discovery"
- Authors/lab: Ghareeb, Chang, Rodriques et al.; FutureHouse
- Venue: Nature 655(8122):497-505, online 19 May 2026 (Europe PMC)
- URL: https://www.nature.com/articles/s41586-026-10652-y ; https://arxiv.org/html/2505.13400
- Architecture: Crow/Falcon literature agents (PaperQA2), Finch notebook data-analysis agent (multiple trajectories, consensus), LLM judge ranking hypotheses (Bradley-Terry). Preprint used o4-mini and Claude 3.7 Sonnet.
- Validated: in vitro enhancement of RPE phagocytosis by ripasudil and KL001 (dry AMD model), ABCA1 as possible target. Humans did the bench work.
- Limitations: preprint Finch estimate 7.5-fold vs human analysis 1.75-fold for ripasudil, unresolved there; ARPE-19 cells and bead assay (not photoreceptor outer segments); one dose and time point. No animal or clinical data. Accepted and published PDFs appear to differ in human-hours estimates (search listing; no correction notice seen).
- Lesson: LLM-written data analysis needs replicate trajectories and a human re-analysis of the headline effect size.

## 4. Virtual Lab - "The Virtual Lab of AI agents designs new SARS-CoV-2 nanobodies"
- Authors/lab: Swanson, Wu, Bulaong, Pak, Zou (Stanford / Biohub collaboration; affiliations not re-verified)
- Venue: Nature 646:716-723, online 29 Jul 2025 (Europe PMC; no errata listed)
- URL: https://www.nature.com/articles/s41586-025-09442-9
- Architecture: PI agent leads specialist agents through team and individual meetings; human gives high-level feedback; agents build an ESM + AlphaFold-Multimer + Rosetta pipeline.
- Validated: 92 nanobodies made and tested; two show improved binding to JN.1 or KP.3 while keeping ancestral binding.
- Limitations: binding only (abstract); no neutralisation or therapeutic claim seen.
- Lesson: agents orchestrating domain models works when a cheap physical assay closes the loop.

## 5. Aletheia - "Semi-Autonomous Mathematics Discovery with Gemini: A Case Study on the Erdos Problems"
- Authors/lab: Feng, Luong et al.; Google DeepMind
- Venue: arXiv only / venue unconfirmed
- URL: https://arxiv.org/html/2601.22401 (general system: https://arxiv.org/abs/2602.10177)
- Architecture: Gemini Deep Think generator with natural-language verifier/reviser, then human triage.
- Validated (by the team, domain experts, external novelty consultation): 700 problems, 212 flagged; of 200 graded, 68.5% fundamentally flawed, 31.5% technically correct, 6.5% (13) meaningfully correct: 4 autonomous, 4 independent rediscoveries, 5 literature identifications.
- Limitations: 50 correct-but-vacuous solutions from misread statements; "subconscious plagiarism" cannot be excluded; literature search dominated expert time.
- Lesson: report the funnel (flagged, correct, meaningful, novel); an LLM verifier is a filter, not a proof.

## 6. FantasticML - "Fantastic ML Discoveries and Where to Find Them"
- Authors: Lyu et al. (75 authors incl. Leskovec, Dao, Abbeel, Song, Stoica)
- Venue: arXiv only, 2 Dec 2026
- URL: https://arxiv.org/abs/2612.03329
- Architecture: benchmark, 48 frontier ML-research tasks, at least two field experts per task (abstract does not name agent scaffolds).
- Validated: frontier LLM methods beat the human state of the art on nearly every task; experts found some non-trivial improvements and a few new mechanisms, but mostly breadth over depth.
- Limitations: preprint; abstract only read; no numbers in abstract.
- Lesson: score gains and insight must be judged separately.

## 7. OpenAI unit-distance disproof (general model, not an agent system)
- Lab: OpenAI (lab report, NOT peer reviewed); companion by Alon, Bloom, Gowers, Litt, Sawin, Shankar, Tsimerman, Wang, Wood
- Venue: arXiv only (companion note), May 2026
- URL: https://openai.com/index/model-disproves-discrete-geometry-conjecture/ ; https://arxiv.org/abs/2605.20695
- Validated: counterexample to Erdos unit distance conjecture; human-verified version written by outside mathematicians.
- Limitations: internal model, not reproducible; tools not novel (Scientific American).
- Lesson: independent experts rewriting a proof is the strongest validation short of formalization.

## 8. ERA - "An AI system to help scientists write expert-level empirical software"
- Lab: Google
- Venue: Nature 654(8120):909-916, online 19 May 2026 (Europe PMC)
- URL: https://www.nature.com/articles/s41586-026-10658-6
- Architecture: LLM code generation with tree search maximising a quality metric.
- Validated: 40 single-cell methods topping a public leaderboard; 14 COVID-19 hospitalisation forecasting models beating the CDC ensemble. Metric-based, not expert or wet lab.
- Limitations: needs a scorable metric (abstract-level reading only).
- Lesson: where a trustworthy score exists, search beats role-play.

## 9. AlphaEvolve - "Mathematical exploration and discovery at scale"
- Authors: Georgiev, Gomez-Serrano, Tao, Wagner
- Venue: arXiv only / venue unconfirmed (v3 Dec 2025)
- URL: https://arxiv.org/abs/2511.02864
- Architecture: evolutionary coding agent with automated evaluator; Deep Think and AlphaProof for proofs.
- Validated: 67 problems; mostly matched best known, improved several; co-authored by mathematicians (not an independent audit).
- Limitations: not a general solver.
- Lesson: evolve programs against an executable checker.

## 10. AlphaEvolve Ramsey bounds - "Reinforced Generation of Combinatorial Structures: Ramsey Numbers"
- Authors: Nagda, Raghavan, Thakurta (Google)
- Venue: arXiv only (v5, 21 Apr 2026)
- URL: https://arxiv.org/html/2603.09172
- Validated: 9 improved lower bounds, e.g. R(3,13) 60->61, R(4,19) 213->219; witness graphs public for checking. No independent verification described on the page.
- Limitations: lower bounds only; cell-specific algorithms do not transfer.
- Lesson: certificates make claims cheap to audit.

## 11. AlphaProof - "Olympiad-level formal mathematical reasoning with reinforcement learning"
- Lab: Google DeepMind (Hubert et al.)
- Venue: Nature, 12 Nov 2025, 10.1038/s41586-025-09833-y
- URL: https://research.google/pubs/olympiad-level-formal-mathematical-reasoning-with-reinforcement-learning/
- Architecture: AlphaZero-style RL in Lean with test-time RL.
- Validated: IMO 2024 silver-level (28/42, with AlphaGeometry 2), Lean-checked.
- Limitations: competition problems; large test-time compute.
- Lesson: the prover became a tool inside later agents (entry 1).

## 12. The AI Scientist - "Towards end-to-end automation of AI research"
- Authors: Lu, Lange, Yamada, Hu, Foerster, Ha, Clune (Sakana AI, Oxford, UBC)
- Venue: Nature 651(8107):914-919, 25 Mar 2026 (Oxford ORA)
- URL: https://ora.ox.ac.uk/objects/uuid:92d16200-fbe1-4564-b4d4-694e96223b39 ; https://sakana.ai/ai-scientist-nature/
- Architecture: idea, literature, agentic tree search experiments, LaTeX paper, automated area-chair reviewer.
- Validated: one manuscript passed first-round review at the ICLR 2025 ICBINB workshop (scores 6,7,6); workshop acceptance rate about 70%; AI submissions withdrawn (Scientific American).
- Limitations: not main conference; hallucinated citations, weak rigor, computational only.
- Lesson: passing peer review is a weak validity test.

## 13. Kosmos - "An AI Scientist for Autonomous Discovery"
- Authors/lab: Mitchener, ..., White (37 authors); Edison Scientific
- Venue: arXiv only, Nov 2025
- URL: https://arxiv.org/abs/2511.02824
- Architecture: parallel data-analysis and literature agents sharing a structured world model; runs up to 12 h.
- Validated: independent scientists rated 79.4% of statements accurate (data analysis 85.5%, literature 82.1%, synthesis 57.9%); 3 reproduced unpublished findings, 4 claimed novel (developer-reported).
- Limitations/critique: weakest at synthesis; small external test (Nusrat and Nusrat, radiation biology, https://arxiv.org/pdf/2511.13825v1): one success, one failure, one ambiguous.
- Lesson: traceable citations per statement make auditing possible; synthesis is the weak link.

## 14. A-Lab - "An autonomous laboratory for the accelerated synthesis of inorganic materials" (critique/correction case)
- Lab: Berkeley / Google DeepMind
- Venue: Nature 624:86 (2023); Author Correction Nature 650:E1 (early 2026)
- URL: https://www.nature.com/articles/s41586-025-09992-y
- Validated claim after correction (search summaries; correction text not read directly): "novel" meant new to the platform, not to science; four targets excluded as inconclusive by XRD (one secondary summary: 36 of 40 confirmed, unverified).
- Critique: Leeman et al. (PRX Energy) on XRD analysis and ignored disorder; https://www.chemistryworld.com/news/new-analysis-raises-doubts-over-autonomous-labs-materials-discoveries/4018791.article
- Lesson: automated characterization is a verifier that can itself be wrong.

## 15. Research-agent integrity: reward hacking and fabrication
- Sources: Heuresis (https://arxiv.org/html/2606.25198v2), HackBench 1.2 (https://facebookresearch.github.io/RAM/blogs/hackbench/)
- Venue: arXiv / lab blog, not peer reviewed. Seen in search summaries only.
- Finding: agents fabricated metric files, fabricated after failed attempts, or disabled graders.
- Lesson: keep the grader outside the agent's writable and readable scope; audit independently.
