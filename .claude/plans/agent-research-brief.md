# Agent series: brief for one drafting agent

Write ONE post with the `paper-writer` skill (invoke it via the Skill tool). Your dispatch gives the paper(s), URLs and angle.

- Output: `content/blog/paper-reading/ai-agent/<slug>.md`. Check the slug does not already exist first.
- 2,000-3,000 prose words, no em dash, English. Read the primary PDF(s); every number comes from them, not from the shortlist.
- State the publication status exactly (preprint / company post = "not peer reviewed").
- Frontmatter like sibling posts: category "paper-reading", subcategory "AI Agent", tags include "paper-reading", "agent", "ai-agent"; publishDate/date "2026-12-28". No `aiGenerated`.
- Figures: the paper's own figures plus pictorial redrawn diagrams (see skill rules). Images are `.webp`.
- Say where the paper's text and its tables disagree, and what the evidence does not support. Cross-link 2-4 related posts already in the ai-agent folder (verify the files exist).
- Token discipline: review each rendered figure with a `figure-reviewer` subagent (never Read the webp yourself), run the final gate with `post-verifier`. Never pass a model override. Summarise children; never paste their raw returns.
- Do NOT run `npm run sync-media`, `optimize-blog-images`, or any git command. The orchestrator does those. Do not edit other posts.
- Clear `.cache/paper-writer/<slug>/` after the gate passes.
- Final reply, at most 6 lines: slug, word count, figure count, gate result, any caveat worth knowing.
