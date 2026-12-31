# Deep audit of all Learn-from-Kaggle competition posts (2026-12-09)

Brief: `.claude/plans/kaggle-deep-audit-brief.md` (builds on `kaggle-deepen-brief.md`). One agent per post, waves of ~12, ideally one fresh session per wave. Commit each wave with explicit paths after R2 sync + curl check.

Status: Wave A DONE 2026-12-10 (12 posts + ARC 2026 paper track; commits 583fe3a0..2a97e960). Next: Wave B in a fresh session. Gate ceiling 80k (user: no cap). Stale figures are replaced by a NEW number, never re-rendered (CDN caches paths forever).

| Wave | Posts (slug without .md) |
| --- | --- |
| A (LLM, ARC first) | kaggle-arc-agi-2-2026-solutions, kaggle-arc-agi-3-2026-solutions, kaggle-arc-prize-2024-solutions, kaggle-arc-prize-2025-solutions, kaggle-aimo-progress-prize-1-solutions, aimo-progress-prize-2-published-solutions, kaggle-aimo-progress-prize-3-solutions, kaggle-konwinski-prize-solutions, kaggle-neurogolf-2026-solutions, kaggle-google-code-golf-2025-solutions, kaggle-nvidia-nemotron-reasoning-challenge-solutions, kaggle-lmsys-chatbot-arena-solutions |
| B (LLM rest) | kaggle-detect-ai-generated-text-solutions, kaggle-eedi-mining-misconceptions-solutions, kaggle-jigsaw-agile-community-rules-solutions, kaggle-llm-science-exam-solutions, kaggle-llm-20-questions-solutions, kaggle-map-student-math-misunderstandings-solutions, kaggle-measuring-agi-cognitive-abilities-winners, kaggle-openai-to-z-challenge-winners, kaggle-gpt-oss-red-teaming-challenge-findings, kaggle-santa-2024-perplexity-puzzle-solutions, kaggle-bigquery-ai-hackathon-winners, kaggle-gemma-gemini-early-hackathons-winners, kaggle-gemma-impact-hackathons-winners |
| C (game agents) | kaggle-connectx-solutions, kaggle-efficient-chess-ai-solutions, kaggle-google-research-football-solutions, kaggle-halite-iv-solutions, kaggle-kaggriculture-solutions, kaggle-kore-2022-solutions, kaggle-lux-ai-season-1-solutions, kaggle-maze-crawler-solutions, kaggle-orbit-wars-solutions, kaggle-rock-paper-scissors-solutions, kaggle-santa-2020-candy-cane-solutions |
| D (audio 1) | kaggle-birdclef-2021-solutions … 2026 (6), kaggle-cornell-birdcall-identification-solutions, kaggle-rainforest-connection-species-detection-solutions, kaggle-freesound-audio-tagging-2018-solutions, kaggle-freesound-audio-tagging-2019-solutions, kaggle-2013-whale-and-bird-challenges-solutions, kaggle-g2net-gravitational-wave-solutions |
| E (audio 2, Santa, ARC overview) | kaggle-bengali-speech-recognition-solutions, kaggle-brain-to-text-25-solutions, kaggle-tensorflow-speech-commands-solutions, kaggle-text-normalization-challenge-solutions, kaggle-santa-2021-merry-movie-montage-solutions, kaggle-santa-2023-polytope-permutation-puzzle-solutions, kaggle-santa-2025-christmas-tree-packing-solutions, kaggle-arc-prize-2026-solutions (sync with the two track posts) |
| F (external sweep only; deepened 6c0fb75f) | deep-past, prompt-recovery, llms-you-cant-please, drawing, wsdm, tunix, pii, make-data-count, pokemon-tcg, lux S2, lux S3, hungry-geese |

## Wave B state (2026-12-29, committed locally)

- Done (10): llm-science, map, detect-ai, llm-20q, openai-to-z, measuring-agi, eedi, jigsaw, santa-2024, gemma-gemini-early.
- PARTIAL: bigquery (3/11 teams unaudited, [bio] safeguard); gpt-oss (14/20 entries unaudited; gate FAIL abstraction-coverage is a false positive on a URL).
- NOT DONE: gemma-impact-hackathons (safeguards stopped it twice; not retried). 23 dossiers in .cache/blog-writer/kaggle-gemma-impact-hackathons-winners/dossiers/ list errors in the live post, unverified.

## Wave C state (2026-12-30)

- Done (4): connectx, efficient-chess-ai, google-research-football, halite-iv.
- Done (4 more): kaggriculture, kore-2022, lux-ai-season-1, maze-crawler.
- Done (3 more): orbit-wars, rock-paper-scissors, santa-2020-candy-cane. Wave C COMPLETE 11/11. Next: Wave D.

## Wave D state (2026-12-31)

- Done (4): birdclef-2021, 2022, 2023, 2024 (manifest backfilled with scripts/reconcileBlogImageManifest.ts; optimize-blog-images ignores direct .webp).
- Done (4 more): birdclef-2025, 2026, cornell, rainforest.
- Done (4 more): freesound-2018, freesound-2019, 2013-whale-and-bird, g2net. Wave D COMPLETE 12/12. Next: Wave E.

## Wave E state (2026-12-31)

- Done (4): bengali, brain-to-text, tensorflow speech commands, text normalization.
- Done (4 more): santa-2021, santa-2023, santa-2025, arc-prize-2026 (abstraction-coverage FAIL is a pre-existing false positive on link titles). Wave E COMPLETE 8/8. Next: Wave F.

## Wave F state (2026-12-31)

- Done (4): deep-past, prompt-recovery, llms-you-cant-please, drawing.
- Done (4 more): wsdm, tunix, pii, make-data-count.
- Done (4 more): pokemon-tcg, lux S2, lux S3, hungry-geese. Wave F COMPLETE 12/12. Waves C-F done; open: wave B leftovers (bigquery 3 teams, gpt-oss 6 entries, gemma-impact).
