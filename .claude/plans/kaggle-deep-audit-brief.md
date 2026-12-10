# Deep-audit brief: Learn from Kaggle competition posts, 2026-12-09

User (2026-12-09): "the ARC-AGI-2 and ARC-AGI-3 posts are not really dissected although there is so much interesting material, e.g. Tufa Labs published code, ablation studies and a writeup on their own website, and none of it was dissected; same for other teams. Audit every competition and fix."

You AUDIT AND DEEPEN ONE published competition post. First read `.claude/plans/kaggle-deepen-brief.md`: all of its rules apply (no word cap, what/why/assessment for every technique, winner and top-10 bars, tidy References, existing figures never re-rendered, new figure numbers continue from the max, per-slug scratch subfolder, one-line final reply). This brief adds the part the earlier passes missed: **the material teams published outside the Kaggle writeup.**

## 1. External source sweep (the new hard gate)

For EVERY top-10 team (top-10 prize winners for hackathons), plus any lower-ranked team whose public material is unusually rich, build a source dossier before writing:

- **Find:** the Kaggle writeup and its comment thread; GitHub/GitLab repos (team members' profiles, links in the writeup, notebook metadata); the team's or company's own website/blog/supplementary pages; arXiv or paper-track papers, technical reports; slides, talks, videos (use the transcript or slides, not the video); Hugging Face models/datasets; follow-up posts after the competition. Search the web for "<team> <competition> solution", "<member> github <competition>", "<team> arxiv".
- **Read** them for real: README and the key source files (model, training loop, inference/search, prompts), ablation tables, training curves, configs, compute logs.
- **Dossier on disk:** `scratchpad/<slug>/dossier-<team>.md` with every URL found, what each contains, and the extracted facts (numbers with their source URL). Fan research out to subagents (web-fetch or general-purpose), one per team or per 2 teams, and tell them to write their dossier file and return only one line; never pull raw pages into your own context.

## 2. What the post must then show, per team (scaled to how much they published)

- **Ablations:** reproduce the team's ablation/ablation-like tables (as a markdown table or a chart figure) with the source linked, then interpret them: which component carries the gain, what is noise, what surprised the team.
- **Code:** for the winner and for any team with a public repo, show how the key mechanism is actually implemented: a short real excerpt (at most ~30 lines, with a link to the file, keep the repo's licence terms; if the licence forbids it, paraphrase as pseudocode and say so) followed by a line-by-line explanation. Your own runnable toy stays where it helps intuition.
- **Configs and budgets:** model sizes, hyperparameters, data sizes, GPU/TPU hours, inference time per task, as published.
- **Evolution:** what changed between versions or milestones when the team documented it (e.g. Milestone 1 vs final).
- **Assessment** as in the deepen brief, now grounded in the ablations: what is the real source of the gain, how fragile, how transferable, how it compares with the other top teams' choices.
- Teams with rich material get proportionally more space: a team with a website of ablations and a public repo deserves 1,500 to 3,000 words and 3 or more figures; a team with a three-sentence writeup and no code gets what exists, stated honestly.

## 3. Cross-cutting checks

- Recompute every number against its source. Wrong old claims are fixed and noted in your final line.
- Every external source you used appears in the body where it is used and in References. In the References writeup table add a column: `| Rank | Team | Writeup | Code | Paper / site |`.
- The post's opening sections (task, metric, scorecard) stay concise; the depth goes into the solutions and technique sections.
- Gate: `WORD_MIN=4000 WORD_MAX=80000 bash .claude/skills/blog-writer/scripts/verify-post.sh <post.md> <slug> deep-dive`, run through `post-verifier`.

## Final reply, ONE line only

`<slug> | words=N (was W) | figs=S (+K new) | teams with external sources mined: X (repos R, sites/papers P) | ablation tables added: A | code excerpts: C | fixes: ... | gates: PASS` or `BLOCKED: <reason>`.
