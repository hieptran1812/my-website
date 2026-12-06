# Audit-and-upgrade brief: shipped Learn-from-Kaggle LLM-series posts (A1–A5)

You own ONE existing post in `content/blog/machine-learning/learn-from-kaggle/<slug>.md`. Bring it to the user's quality bar (`.claude/plans/kaggle-upgrade-plan.md`, sections "Audit brief", the user rules appended at the end, "U1 lessons"). Expand in place: keep slug, frontmatter date and every existing figure that passes the 10-second check.

**Bar (all user rules, 2026-12-05):**
1. **Length:** LLM competition posts 4,500 to 6,000 prose words (`WORD_MIN=4500 WORD_MAX=6000`); technique, orientation and playbook posts 3,500 to 5,000; non-LLM competitions in the folder (Santa 2024, Code Golf, NeuroGolf, Deep Past) 4,000 to 5,000.
2. **Every published writeup mentioned:** enumerate all writeups at any rank (Kaggle writeups tab + forum "Nth place" topics via `.claude/scripts/kaggle-api.sh`; the bank `.claude/plans/kaggle-llm-writeup-bank-part{1..4}.md` and the top-20 file `.claude/plans/kaggle-llm-top20/<competition>.md` first, grep, never read whole). Top 10 in depth, the rest one sentence each grouped by approach, all linked in References. Post states "N writeups found, all covered". Hackathons: "top 10" = the prize winners; every winner covered in depth, every other published project linked in groups if they number under ~150, else grouped by theme with counts and a link to the writeups tab.
3. **Detailed analysis of each top-10 solution:** what they did, why it worked here, how implemented (model, data, training, inference, compute), what it bought.
4. **One figure per top-10 solution and per distinct technique**, plus a technique matrix (teams × techniques, filled/empty/?, "N of M" recounted from the cells). Intuitive: a reader gets the point in 10 seconds; box-flows max 2; labels are facts (nothing a source does not say; illustrative values tagged as such). ONE `figure-author` dispatch (it may batch); new figures numbered after the existing ones.
5. **References:** last H2 `## References`, grouped Competition / Writeups by rank / Code / Papers and other sources; every body URL there; no relative paths, no bare URLs.
6. Honesty: no invented teams, ranks, scores or methods; recompute every number you derive; "no writeup" stays "no writeup". No em dash (`—`, ` – `, ` -- `). Inline `$` starting with a digit: brace-wrap; write money as "US dollars"/"USD". Code fences for output use `console`.

**Process:** measure first (prose words, writeups covered vs enumerated, per-solution sections, figures per solution, matrix, References). If everything already passes, change nothing and reply PASS. Otherwise fix, gate with `post-verifier` (`WORD_MIN/WORD_MAX` per item 1, `deep-dive`), re-check References by script. Touch only your post, its `public/imgs/blogs/<slug>-N.webp`, `.cache/blog-writer/<slug>/` (delete after) and, if you found new writeups, append them to the top-20 file. Do not commit. Summarise children; never paste their raw returns.

**Final reply, one line:** `<slug> | PASS-unchanged` or `<slug> | words a→b | figs a→b (+new, re-authored) | writeups covered=N/N | gates: PASS | notes` or `BLOCKED: <reason>`.

- **Re-authored figures go to NEW file numbers** (never overwrite an existing `<slug>-N.webp`): Cloudflare caches image paths for a year (immutable), so an overwritten path can keep serving the old figure.

- **After the last audit batch:** refresh the writeup counts in `kaggle-llm-competitions-how-they-work` section 7 (12 entries still show "N of top 20" for posts audited later) and in the playbook if it quotes counts.
