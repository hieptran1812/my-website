# Game-Agents W4 brief (overrides/additions to kaggle-game-agents-agent-brief.md)

Wave 4 = 5 cross-cutting technique posts (E2–E6) + capstone F1. All 18 competition/technique posts of W1–W3 are committed in `content/blog/machine-learning/learn-from-kaggle/` (hub: `kaggle-simulation-competitions-how-they-work`; competitions: connectx, halite-iv, google-research-football, rock-paper-scissors, santa-2020-candy-cane, hungry-geese, lux-ai-season-1, kore-2022, lux-ai-season-2, llm-20-questions, efficient-chess-ai, lux-ai-season-3, orbit-wars, pokemon-tcg-ai-battle, kaggriculture, maze-crawler; technique: game-agents-imitation-learning-from-replays). Confirm with ls.

**Sources (no new research needed; web only to verify a specific claim):**
- Banks: `.claude/plans/kaggle-rl-writeup-bank-part1.md` (synthesis from line 459) and `-part2.md` (synthesis from line 821). Grep for your technique's keywords; read matches with offset/limit, never whole files.
- Committed posts: Grep them for your technique (scorecards, "what failed", lessons). They hold corrections to the banks (W3 agents fixed: Kaggriculture 1st has two finals A/B, Maze Crawler "5th" was 12th, Orbit Wars start Apr 16, PTCG 935 Strategy teams, Lux S3 time limit 3 s/step + 60 s overage). Where a post and a bank disagree, the post wins.
- Use E1 `game-agents-imitation-learning-from-replays` as the structural model: evidence table (competition × team × how × effect), "N of M competitions" counts recounted from the table, a technique matrix figure.

**Length:** E2–E6 4,000–5,000 prose words; F1 3,000–4,000. Gate: `WORD_MIN=.. WORD_MAX=.. bash .claude/skills/blog-writer/scripts/verify-post.sh <post.md> <slug> deep-dive`. References count toward words: budget ~250 words for them.

**References completeness (W3 lesson, every W3 agent missed it):** every link in the body, both http and `/blog/...`, must also appear under `## References`. Use compact dot-separated lines with short link text (team or rank for writeups, short title for posts), e.g. `**Series posts.** [Halite IV](/blog/...) · [Lux S3](/blog/...)`. Before reporting, run a script that lists body links missing from References and confirm 0.

**W4 sibling titles** (not yet published; mention by title in plain text, no link):
- E2 "Self-play, leagues and opponent pools"
- E3 "One network for every unit: observation encoding"
- E4 "Reward design and credit assignment"
- E5 "Search under a time budget"
- E6 "Reading the ladder: local evaluation and submission strategy"
- F1 "Rules, search or RL: the Kaggle game-agents playbook"

**F1 extra:** decade scorecard figure (all 16 competitions on an era timeline, winner family coloured), the recurring cast (people/teams across competitions and what they carried forward), decision playbook (game properties → starting family → when to switch), series map linking every committed post (+ W4 siblings by title).

**Final line:** `<slug> | words=N | figs=S static + A anim | evidence rows=N | refs-missing=0 | gates: PASS | notes`.
