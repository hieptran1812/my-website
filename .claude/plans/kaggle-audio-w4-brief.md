# W4 brief: Track E technique posts (E1 to E5) and capstone F1

Read `.claude/plans/kaggle-audio-agent-brief.md` first. Items 1, 2, 4, 6, 8, 9, 10, 11, 12, 13 and 14 apply as written. Items 3, 5 and 7 are replaced by the overrides below.

## Sources (overrides item 3)

These posts synthesise across all 20 competitions of the series.

- **Primary source:** the 23 committed posts in `content/blog/machine-learning/learn-from-kaggle/`. Find them with `ls` and grep `audio` in their tags. Grep them for your technique and their technique matrices. Read with offset/limit only, never a whole post.
- **To confirm a number:** the per-writeup technique blocks in `.claude/plans/kaggle-audio-writeup-bank-part*.md`, also grep only.
- **Every claim needs a source:** each "team X used Y and gained Z" names its competition, rank, team and the number the writeup reports. If no delta was reported, write "no delta reported".
- **No top-20 file is needed.**

## Length (overrides item 5)

- E1 to E5: `WORD_MIN=4000 WORD_MAX=5000`.
- F1: `WORD_MIN=3500 WORD_MAX=4500`.
- Gate: `post-verifier` with `deep-dive`.

## Structure for E1 to E5 (overrides item 7)

1. TL;DR blockquote.
2. The problem the technique solves, shown on sound.
3. Each variant of the technique, climbing analogy → picture → mechanism → formula/code, with a toy run with `python3 -I` when you print output.
4. An **evidence table**: competition × team (rank) × what they did × reported effect, covering every team in the series that used it, with "N of M competitions" recounted from the rows.
5. Where it won and where it failed, with who reported the failure.
6. A "how to choose" decision guide.
7. References.

## Structure for F1

1. The 13-year era timeline, 2013 to 2026.
2. The recurring people and codebases. Name only people the banks name, with their competitions and ranks.
3. A decision playbook: given label type, train/test gap, data size and time budget, which recipe to start from, what to validate first, and when pseudo-labelling pays.
4. A series map linking every committed post. F1 may link all 23 committed posts plus the E1 to E5 posts by title only.

## Figures (overrides the figure list in item 8)

10 to 15 static, plus 0 or 1 animation.

- **E posts:** mechanism figures drawn on a spectrogram or signal, one per variant. Add the evidence table as a matrix figure, and a "when to use" decision figure.
- **F1:** a timeline, a six-year recipe evolution, the people/codebase graph and the playbook decision tree. Box-flows: at most 2.

## Links (overrides item 12)

- Committed posts: by link.
- Same-wave W4 siblings: by title only. Their titles are "From waveform to picture: audio front ends on Kaggle" (E1), "Weak labels and SED heads" (E2), "Pseudo-labelling and distillation for audio" (E3), "The audio augmentation playbook" (E4), "Validation and CPU inference for audio competitions" (E5) and "The Kaggle audio and speech playbook" (F1).

## Final reply, one line (overrides item 14)

`<slug> | words=N | figs=S static + A anim | competitions cited=N/20 | evidence rows=N | gates: PASS | notes`
