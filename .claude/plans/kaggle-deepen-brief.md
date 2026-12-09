# Deepening-pass brief: Learn from Kaggle (LLM + game-agent posts), 2026-12-09

You DEEPEN ONE already-published post. You do not rewrite it from scratch: keep its skeleton, slug, frontmatter (bump `readTime` to match), existing figures and everything that is already good. The depth audit found the post too thin in the places listed in your task. Fix those, then apply the two global rules below to the whole post.

## User rules for this pass (hard gates)

1. **No word cap.** Lower bound stays 4,000. Gate: tell `post-verifier` to run `WORD_MIN=4000 WORD_MAX=15000 bash .claude/skills/blog-writer/scripts/verify-post.sh <post.md> <slug> deep-dive`. Length is a consequence of depth, never padding.
2. **Every technique is presented, then commented on, analysed and assessed.** For each top-10 solution, and for each technique in the technique matrix / "what did not work" sections, the reader must get:
   - **What** it is (mechanism, concrete: inputs, outputs, the numbers the team used);
   - **Why it worked here** (analysis: which property of the data, metric, budget or game it exploits; what the ablation or LB delta says, with the number);
   - **Assessment** (your judgement: how much of the gain it carries, cost vs payoff, how fragile or competition-specific it is, whether it transfers to real work, and how it compares with the alternative another top team chose).
   A technique that only gets a name or a one-line mention FAILS this rule. Use a short labelled pattern where it helps readability (e.g. a closing **Assessment:** paragraph per solution), not a rigid template everywhere.
3. **The winner section must be the deepest in the post:** at least ~1,000 words, at least 2 figures that picture its mechanism, and a short runnable toy (Python, run it with `python3 -I`, paste real output in a `console` fence) where the mechanism allows one. Cover: full pipeline, the key trick and why it beat rank 2, the ablations/LB deltas the team reported, what they tried that failed, compute/time budget.
4. **Every top-10 team with a writeup gets a real subsection:** at least ~250 words and at least one figure of its own key mechanism. Teams with no writeup stay named as "no writeup", never given an invented method.
5. **References must be tidy (user, 2026-12-09).** Rewrite the whole `## References` section to this exact shape, deduplicated, every body link (http and `/blog/`) present exactly once, nothing else:

   ```
   ## References

   One sentence on where ranks and scores come from.

   **Competition**

   - [Overview](url)
   - [Short thread title](url)

   **Top-team writeups**

   | Rank | Team | Writeup |
   | --- | --- | --- |
   | 1st | Name | [discussion](url) · [code](url) |

   **Code and earlier work**

   - [Short name](url)

   **Papers**

   - [Short title (Authors, year)](url)

   **Related posts on this blog**

   - [Short title](/blog/...)
   ```

   Omit a group that would be empty. One link per bullet; never a long `·`-joined line, never a "Posts linked above" paragraph (delete any existing one and fold its links into the right group). Link text short (title cut before a colon). Kaggle discussion IDs in parentheses are not needed.

## Sources (ground truth; grep first, read with offset/limit, never a whole bank)

- LLM posts: your competition's H2 in `.claude/plans/kaggle-llm-writeup-bank-part{1..4}.md` and `.claude/plans/kaggle-llm-top20/<competition>.md`.
- Game-agent posts: your competition's H2 in `.claude/plans/kaggle-rl-writeup-bank-part{1,2}.md`.
- **Go back to the original writeups** for every section you deepen: fetch the URL with `.claude/scripts/kaggle-api.sh` (see its header; on 429 go sequential) or the web-fetch agent. The banks were summaries and contained errors in earlier waves; the writeup wins, and recompute every number against its own inputs. Never invent a number, ablation or hyperparameter; if a writeup does not report something, say so.

## Figures

- Existing figures `<slug>-1.webp … <slug>-<max>.webp` are committed in R2: **never re-render, overwrite or renumber them**. New figures continue from `<max>+1` (your task gives max). Tell `figure-author` exactly which new numbers to produce and that existing numbers are off-limits.
- Figures must be intuitive (a redrawn state/board/sample, a worked example with real numbers, a before/after, a chart), not boxes of words; box-flow at most a third of the new figures. Every new figure passes `figure-reviewer`.
- No em dash in figure text.

## Typography and isolation

- English only. No em dash (`—`, spaced ` – `, ` -- `). Inline `$...$` starting with a digit is brace-wrapped `${...}$`; `\lt ` for `<` before a letter in math. The verify gate rejects `text` fences; use `console`.
- Links only to committed posts (confirm with `ls`).
- Touch only your post, `.cache/blog-writer/<slug>/`, and new `public/imgs/blogs/<slug>-N.webp`. Do not git add / commit / push. Delete `.cache/blog-writer/<slug>/` after the gates pass.

## Final reply, ONE line only

`<slug> | words=N (was W) | figs=S (+K new) | winner=N words | top10 subsections>=250w: X/Y | refs tidy: yes | gates: PASS | notes` or `BLOCKED: <reason>`. Summarise children; never paste their raw returns.

## Lesson from the first pass (2026-12-09)

12 agents shared one scratchpad and a same-named temp file spliced one post's section into another. Keep every temp file in a scratchpad subfolder named after your slug, and before finishing grep your post for other competitions' names.
