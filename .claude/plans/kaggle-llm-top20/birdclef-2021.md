# BirdCLEF 2021: Birdcall Identification: top-10 + all-writeup enumeration

- Slug: `birdclef-2021` (816 teams, private LB on ~65% of test, public on 35%)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part2.md`, H2 `## BirdCLEF 2021: Birdcall Identification (birdclef-2021)` (facts, top 10, decision logs ranks 1-3, per-writeup technique blocks, CLEF working notes). This file does not repeat that detail.
- Leaderboard and writeup list taken from the bank (verified there via `.claude/scripts/kaggle-api.sh` and the host recap thread 243557). Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2021-solutions.md` (2026-12-08).
- Count: 24 writeups (19 LB-linked Kaggle writeups + 5 extra forum posts, of which 2 have no technical content: host recap 243557, split question 243294) + 9 CLEF 2021 working notes. Rank 10 has no Kaggle writeup; covered from CLEF paper-131.

## Top-10 table

| Priv rank | Team | Private | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|
| 1 | Dr.北村の愉快な仲間たち | 0.6932 | 17 | writeups/dr-1st-place-quick-solution + discussion/243927 + CLEF paper-136 | nocall detector re-weights labels, 10 ResNeSt50, LightGBM over top-5 candidates + metadata, nocall injection |
| 2 | new baseline | 0.6893 | 3 | writeups/new-baseline-2nd-place-solution + CLEF paper-134 | 30 s crops as 6 x 5 s, rating-weighted BCE, mixup, binary bird model, percentile threshold |
| 3 | Shiro | 0.6891 | 4 | writeups/shiro-3rd-place-submission | SED on 20 s (4 x 5 s) with attention over segments, double threshold |
| 4 | Third time's the charm. | 0.6864 | 6 | writeups/third-time-s-the-charm-4th-place-solution | SED, 30 s context for each 5 s, double threshold, PL relabel, site/month masks |
| 5 | Kramarenko Vladislav | 0.6820 | 7 | writeups/kramarenko-vladislav-5th-place-solution | SED, power-contrast + high-frequency-fade aug, file-level raise, region filter |
| 6 | Ray | 0.6790 | 21 | writeups/ray-6th-place-solution | DenseNet SED on 30 s, per-model thresholds, voting |
| 7 | BORB | 0.6788 | 8 | writeups/borb-one-trick-that-can-give-you-a-bronze-medal-or | post-processing: lower a bird's threshold in a file after a confident hit |
| 8 | KDL | 0.6778 | 10 | writeups/kdl-8th-place-writeup | 29 EfficientNet SED models, 40 s chunks, call + nocall thresholds, site mask |
| 9 | tezdhar | 0.6751 | 1 | writeups/tezdhar-9th-place-solution | 5-7 s CNN ensemble + hand-written rule over file/day max and location counts |
| 10 | Ed and Satoru | 0.6738 | 13 | no Kaggle writeup; CLEF paper-131 | 13-model ensemble incl. Cornell 2020 models, LR+SVM second stage, rolling means, distance filter |

## Other writeups (all covered in the post)
11 CPMP (STFT Transformer), 12 Jan Schlüter (PANN Cnn14 two-timescale), 18 Just do it (Iafoss part + Naoism part), 22 IN CV WE TRUST!!!! (team + jaideepvalani), 39 Titans, 40 Mocking Bird, 47 fffrrt, 66 teyo, 76 CSB, 87 Omastar, host recap 243557, split question 243294.
