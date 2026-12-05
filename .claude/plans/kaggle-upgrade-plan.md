# Learn-from-Kaggle upgrade to the 2026-12-05 quality bar

User decision 2026-12-05: bring existing posts up to the bar in `memory/learn-from-kaggle-quality-rules.md`
(4–5k words, every top-10 technique, per-solution analysis, intuitive figures, full References).
Chosen scope: **rewrite/expand all 12 Game-Agent posts + audit the 38 LLM-series posts and fix only failures.**
**One fresh session per wave** (CLAUDE.md rule 1). References were already completed on all 51 posts (commit 69aecc6a).

## Waves

| Wave | Posts | Kind |
|---|---|---|
| U1 | kaggle-simulation-competitions-how-they-work (3–4k), kaggle-connectx-solutions, kaggle-halite-iv-solutions, kaggle-google-research-football-solutions, kaggle-rock-paper-scissors-solutions, kaggle-santa-2020-candy-cane-solutions | expand in place |
| U2 | kaggle-hungry-geese-solutions, kaggle-lux-ai-season-1-solutions, kaggle-kore-2022-solutions, kaggle-lux-ai-season-2-solutions, kaggle-llm-20-questions-solutions, kaggle-efficient-chess-ai-solutions | expand in place |
| A1–A5 | the 38 LLM-series posts in groups of ~8 (alphabetical over `ls content/blog/machine-learning/learn-from-kaggle/ \| grep -v` the 12 game-agent slugs) | audit → fix failures only |

Then Game-Agents Waves 3–4 (12 new posts) proceed under the same bar.

## Expand-in-place brief (U1, U2): one general-purpose agent per post

1. Follow `.claude/plans/kaggle-game-agents-agent-brief.md` (items 5, 6, 9 carry the new bar). The post exists: **expand it, keep slug, frontmatter date, the strip (fig 1) and every figure that already shows its idea**; update `readTime`.
2. Read the top-10 writeups (bank H2, then the URLs it cites via `.claude/scripts/kaggle-api.sh`; also the scorecard/References already in the post). Add a per-solution section for each top-10 team with a writeup: what, why it fit this game, how implemented, what it bought. Teams without writeup: one line, "no writeup".
3. New figures go through ONE `figure-author` dispatch, numbered after the existing ones (`<slug>-7.webp` …): the technique matrix + any picture a new section needs. Target 7–9 total, ≥ ½ pictorial. Ask `figure-reviewer` to also judge the EXISTING figures on "a reader gets the point in 10 s"; re-author only those that fail.
4. Gate: `WORD_MIN=4000 WORD_MAX=5000` (A1: 3000/4000) via `post-verifier`. References stay complete (every body writeup URL listed at the end).
5. Orchestrator after the wave: count webps, `npx tsx --env-file=.env.local scripts/syncR2.ts media` (npm run sync-media silently skips), commit .md only, pull --rebase --autostash, push.

## Audit brief (A1–A5): one aggregator agent per post, returns PASS or a FAIL list

Checks: (a) prose words ≥ 4,500 for LLM competition posts (user: "càng chi tiết càng tốt"; expand toward 6,000) (technique/orientation ≥ 3,000); (b) every top-20 team with a writeup has a real analysis paragraph, not a table row only; (c) a technique matrix exists; (d) every figure passes `figure-reviewer` with the added "readable in 10 s, shows the idea not a word list" criterion; (e) References complete. FAIL → the same agent fixes in place (prose expansion via bank/top-20 file, figure re-author via `figure-author`), re-gates, returns one line. Never pass children's raw returns upward.

**Every writeup mentioned (user, 2026-12-05):** enumerate ALL published solution writeups at any rank (writeups tab + forum "Nth place" topics via `.claude/scripts/kaggle-api.sh`); top 10 get full analysis; every other writeup gets at least one sentence on its key idea, grouped by approach, plus its link in References; the post states "N writeups found, all covered". Applies to U1/U2 expansions and the A1–A5 audit (add as check (f)).

**One figure per technique and per top-10 writeup (user, 2026-12-05):** every top-10 solution subsection carries at least one figure that pictures THAT solution's key mechanism (its board/state, its pipeline as what happens to one example, its numbers), and every distinct technique explained gets its own illustration (may be shared with the solution figure when it is the same idea). Long-tail writeups need no figure. Expect 10 to 15 figures per competition post; all through ONE figure-author dispatch (it may batch), all intuitive (10-second test), box-flows still max 2.

## U1 lessons (apply from U2 on)
- **Never let figure-author touch figure 1 (the approach strip).** Exclude it from the figure-reviewer re-check; 3 of 6 U1 agents had it redrawn (one with invented win rates) and had to restore it from the CDN.
- **Figure labels are facts too.** A figure must not name things the source does not (U1: 9 of 17 action names were guessed). Use an official source or leave them unnamed.
- Find writeups beyond the bank: community "top solutions" index threads, forum topics when there is no writeups tab; state "N writeups found, all covered".
- Watch the 5,000-word ceiling: long-tail writeups get one sentence each.
