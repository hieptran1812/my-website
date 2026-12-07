# Marinexplore and Cornell Whale Detection Challenge (2013): top-20 writeup enumeration

- Slug: `whale-detection-challenge` (competition id 3353). Used by post `kaggle-2013-whale-and-bird-challenges-solutions`.
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## whale-detection-challenge`.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08 (247 private rows; API totalTeams 245). Scores match the bank.
- Writeups: no team linked a `solutionWriteUpUrl`; all are comments in topic 4156. 7 writeups found (ranks 1, 2, 5, 6, 7, 8, 9), all covered in the post.

## Top-20 table

| Priv rank | Team | Members | Private AUC | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | SluiceBox | scottdobson, nmkridler | 0.98384 | 1 | https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#21933 | binary-mask template matching on contrast-enhanced spectrograms + GBC + file-order feature |
| 2 | alfnie | alfnie | 0.98378 | 2 | https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22461 | up-sweep formant tracking, sweep descriptors, GB-RF, temporal order |
| 3 | RBM | neocortex, navdeepjaitly, shallownet | 0.98226 | 4 | no writeup found | host: convolutional network |
| 4 | Free Willzyx | briancheung, ejhumphrey | 0.98210 | 3 | no writeup found | host: convolutional network |
| 5 | Jure Zbontar | jzbontar | 0.98079 | 5 | https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22491 | 2-conv CNN, random 1.7 s crop + no-call mixing, 16 seeds |
| 6 | Daniel Nouri | dnouri | 0.98070 | 6 | https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22482 | 5-hidden-layer CNN, random patches, 3-net average |
| 7 | Tree growers | glouppe, pprett | 0.97982 | 8 | https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22415 | ~13,000 PLP/MFCC stats, RF selection to 2,000, stacked GBC + ordering |
| 8 | sedielem | sedielem | 0.97974 | 7 | https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22382 | spherical k-means on whitened patches, max-pool, RF |
| 9 | Paul Horsfall | paulhorsfall | 0.97712 | 10 | https://www.kaggle.com/competitions/whale-detection-challenge/discussion/4156#22408 | RBM features + conv/pool + small FC, 2-net average |
| 10 | megasoft | chausler, thalro, jansoe | 0.97683 | 9 | no writeup found | - |
| 11 | John Clarke | johnclarke | 0.97575 | 11 | no writeup found | - |
| 12 | Just Submit Already | davidledbetter, kristinabarkume | 0.97541 | 13 | no writeup found | - |
| 13 | Mark Goldberg | mgoldberg524 | 0.97508 | 12 | no writeup found | - |
| 14 | One Old Dog | dslate | 0.97451 | 15 | no writeup found | - |
| 15 | Marcus Marrow | mmarrow | 0.97430 | 17 | no writeup found | - |
| 16 | Nico de Vos | njdevos | 0.97412 | 19 | context comment only (#22400: 40-filter mel bank beat plain spectrogram) | - |
| 17 | slobo777 | slobo777 | 0.97392 | 20 | no writeup found | - |
| 18 | bakerman | aaronvandenoord | 0.97366 | 14 | no writeup found | - |
| 19 | beluga | gaborfodor | 0.97361 | 16 | no writeup (method referenced in his MLSP writeup) | template matching |
| 20 | Whaleooma | ccccat | 0.97326 | 18 | no writeup found | - |
