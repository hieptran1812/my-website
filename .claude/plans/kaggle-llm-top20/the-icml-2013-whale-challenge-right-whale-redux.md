# ICML 2013 Whale Challenge, Right Whale Redux: top-20 writeup enumeration

- Slug: `the-icml-2013-whale-challenge-right-whale-redux` (competition id 3509). Used by post `kaggle-2013-whale-and-bird-challenges-solutions`.
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## the-icml-2013-whale-challenge-right-whale-redux`.
- Leaderboard pulled 2026-12-08 (129 rows). Scores match the bank. Contest restarted on a revised dataset after Hefele's leak report (topic 4865).
- 6 writeups found (ranks 1, 2, 3, 13, 16, 17), all covered in the post. Most are comments in topic 4871.

## Top-20 table

| Priv rank | Team | Members | Private AUC | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | SluiceBox | scottdobson, nmkridler | 0.99379 | 1 | https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25901 | same template matching + GBC, 25 and 47 templates blended |
| 2 | Swedish Chef | chefele | 0.99302 | 4 | https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4865 + 4871#25925 | released SluiceBox code + time-gap + two-round prediction-average feature |
| 3 | Daniel Nouri | dnouri | 0.99189 | 3 | https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871#25944 | single dropout CNN, random 100x100 crops, mixing |
| 4 | Anything | anything1 | 0.99187 | 9 | no writeup found | - |
| 5 | suli | kevinli2, eddypeihaosu | 0.99153 | 7 | no writeup found | - |
| 6 | Wayne Zhang | waynezhang | 0.99118 | 10 | no writeup found | - |
| 7 | Brian Cheung | briancheung | 0.99106 | 5 | no writeup found | - |
| 8 | Team Name | davidledbetter, jonwilliams, kristinabarkume | 0.99056 | 6 | no writeup found | - |
| 9 | alfnie | alfnie | 0.99021 | 13 | no writeup found | - |
| 10 | takivatan | yushiu | 0.98961 | 8 | no writeup found | - |
| 11 | ejhumphrey | ejhumphrey | 0.98955 | 2 | no writeup found | - |
| 12 | FFTRocks | user102618 | 0.98867 | 11 | no writeup found | - |
| 13 | Nico de Vos | njdevos | 0.98393 | 12 | https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871 (comments #25871, #26005, #26017) | 4-layer 2D conv on 40-mel + 1D conv, GBM stack |
| 14 | RBM | neocortex | 0.98248 | 17 | no writeup found | - |
| 15 | Anil Thomas | anlthms | 0.98108 | 15 | no writeup found | - |
| 16 | ryank | ryankiros | 0.97965 | 16 | https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/discussion/4871 (comments #25865, #26090) | spherical k-means, spatial pyramid, logistic regression |
| 17 | RightLeft | rightleft | 0.97947 | 14 | https://www.kaggle.com/competitions/the-icml-2013-whale-challenge-right-whale-redux/writeups/rightleft-really-curious-what-worked-for-people | DBN, 500 units/layer, pre-training + dropout, CPU |
| 18 | UHURA | tomderuijter, marcrschoolderman, deepdisbeliefnetwork | 0.97483 | 19 | no writeup found | - |
| 19 | WhaleKids | yawchernlee, tream103832 | 0.97419 | 20 | no writeup found | - |
| 20 | wooy | nor33855 | 0.97364 | 18 | no writeup found | - |
