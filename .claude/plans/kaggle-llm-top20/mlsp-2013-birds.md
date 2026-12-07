# MLSP 2013 Bird Classification Challenge: top-20 writeup enumeration

- Slug: `mlsp-2013-birds` (competition id 3517). Used by post `kaggle-2013-whale-and-bird-challenges-solutions`.
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## mlsp-2013-birds`.
- Leaderboard pulled 2026-12-08 (81 rows; API totalTeams 79). Scores match the bank.
- 7 writeups found (ranks 1, 2, 3, 4, 7, 8, 9; rank 9 is a data analysis, not a model), all covered in the post. Most are comments in topic 5457.

## Top-20 table

| Priv rank | Team | Members | Private AUC | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | beluga | gaborfodor | 0.95611 | 3 | https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29159 | ~6,000 image-processed patterns, band-limited template matching, per-species selection, 23 averaged RF regressors |
| 2 | Herbal Candy | matcha, thomeou | 0.95049 | 2 | https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29017 | segment MFCC-like features, two k-means codebooks, location prior, noise class, Extra Trees |
| 3 | Anil Thomas | anlthms | 0.94487 | 4 | https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29101 | 98 hand features (codebooks, 16 strip means, location priors), random forest |
| 4 | Maxim Milakov | milakov | 0.94134 | 1 | https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29092 | fully convolutional CNN, max over 32 windows, 50 nets |
| 5 | wweight | rkeisler | 0.94061 | 5 | no writeup found | - |
| 6 | Windmills | hilbertspace1, kczar6, hurlburt | 0.93764 | 7 | no writeup found | - |
| 7 | Tap & Heikki Huttunen | mahehu, pr60201, tap60521, alexdiment, tuomasvirtanen | 0.93759 | 6 | https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29009 | SPAMS patch dictionary, atom histograms, Extra Trees, 6 models |
| 8 | default | default | 0.93527 | 8 | https://www.kaggle.com/competitions/mlsp-2013-birds/discussion/5457#29038 | binary relevance RF on 168 SSD features + location, two routed models |
| 9 | doubleshot | davidthaler | 0.93013 | 9 | https://www.kaggle.com/competitions/mlsp-2013-birds/writeups/doubleshot-segmentation-system-performance | analysis: provided segmenter misses calls |
| 10 | JM_JD | josephdefretin, julienmarzat | 0.92544 | 10 | no writeup found | - |
| 11 | Birdooma & jajo | ccccat, djajetic | 0.92389 | 11 | no writeup found | - |
| 12 | Matt Sco | mattsco | 0.92237 | 12 | no writeup found | - |
| 13 | AMPires | ampires | 0.91985 | 13 | no writeup found | - |
| 14 | MMDL | deepfashion | 0.91558 | 15 | no writeup found | - |
| 15 | Luxtorpeda | konradb | 0.91461 | 14 | no writeup found | - |
| 16 | megasoft | thalro, jansoe | 0.90038 | 24 | no writeup found | - |
| 17 | Team Rocket | erichendey | 0.89944 | 16 | no writeup found | - |
| 18 | FY-AR | flyger, alainrakotomamonjy | 0.89899 | 23 | no writeup found | - |
| 19 | Jeremy Benthams | tohnperfect, adityajitta | 0.89803 | 20 | no writeup found | - |
| 20 | developerX | developerx | 0.89295 | 17 | no writeup found | - |
