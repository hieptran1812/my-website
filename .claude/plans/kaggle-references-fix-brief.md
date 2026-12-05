# References-fix brief (learn-from-kaggle, user rule 2026-12-05)

User rule: every Learn-from-Kaggle post must end with complete, clickable reference links to all the writeups.

For EACH post in your list (`content/blog/machine-learning/learn-from-kaggle/<slug>.md`):
1. Collect every URL and every relative Kaggle path (`/discussion/NNN`, `/writeups/...`, `/code/...`) in the post. Resolve relative paths against the competition base URL stated in the post.
2. Make the post's LAST H2 a `## References` section (rename an existing final "Sources"/"N. Sources" heading to `## References`, keep any numbering style the post uses for other H2s consistent; if a post has no such section, add one at the end). It must list, as clickable markdown links with a short label, EVERY Kaggle writeup/discussion/notebook URL and every repo/paper/blog URL used anywhere in the post, grouped under bold sub-labels in this order: **Competition** (overview/rules/leaderboard pages), **Writeups by rank** (`1st, <team>: [writeup](url)`; no em dash), **Code**, **Papers and other sources**. No bare URLs, no relative paths, no duplicates.
3. Scorecard tables: every row whose team has a writeup URL somewhere in the post must link it in the row; rows with none say "no writeup". Do not invent URLs; only use URLs already in the post or in the series' writeup bank (`.claude/plans/kaggle-llm-writeup-bank-part*.md`, `kaggle-llm-top20/`, `kaggle-rl-writeup-bank-part*.md`; grep, never read whole).
4. Orientation/playbook posts with no competition of their own: list the competition pages and the series' competition posts' key writeups that the prose refers to by name (grep the bank for the URL).
5. Do NOT change prose, figures or frontmatter otherwise. Read each post via grep/offset (tail + scorecard table), not whole, unless needed.
6. Rules: no em dash (`—`, ` – `, ` -- `) in anything you write. Do not git add/commit.
7. Final reply: one line per post: `<slug> | refs before→after | fixed relative=N | notes`. Nothing else.
