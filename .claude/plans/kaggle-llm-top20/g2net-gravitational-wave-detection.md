# G2Net Gravitational Wave Detection: top-20 writeup synthesis

- Slug: `g2net-gravitational-wave-detection` (competition id 23249)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part2.md`, H2 `## G2Net Gravitational Wave Detection` (facts, all 24 writeups, decision logs for ranks 1 to 3, technique block per writeup). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08. Metric ROC AUC, higher is better. Ranks 10 and 11 display the same 5-decimal score (0.88148).
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-g2net-gravitational-wave-solutions.md`. Writeups found: 24 (19 LB-linked + 5 forum posts), all covered.

## Top-20 table

| Priv rank | Team | Private | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|
| 1 | KDL | 0.88538 | 1 | DL part + DSP part (275507) | Per-detector 1D encoders into ResNet34, pretrained on self-generated PyCBC data |
| 2 | [Aillis.jp] EventHorizon | 0.88299 | 2 | yes | Trainable front ends into 2D CNNs + 1D nets, soft PL, Ridge stacking of 20 |
| 3 | GOGOGO [JarvisLabs.ai] | 0.88291 | 4 | yes | Mean-PSD whitening, per-detector 1D V2, simulation pretraining, CMA-ES |
| 4 | OGOGOG [JarvisLabs.ai] | 0.88272 | 3 | yes | Deep residual 1D CNN on horizontally stacked waves, LSTM head, + CQT/CWT |
| 5 | Gleb | 0.88233 | 8 | yes | Mean-PSD whitening, CQT 2D CNN ensemble, RegNet/ResNet over EfficientNet |
| 6 | [YUAN.AI] outrunner | 0.88230 | 5 | yes | DCT, trainable bandpass, IDCT, 1D CNN to 2D map into ResNet34 |
| 7 | Yan Zhang | 0.88165 | 6 | yes | Shared WaveNet front end into EfficientNet-B3 / GRU heads (TPU) |
| 8 | [NVIDIA] KAGRA | 0.88150 | 11 | yes (aug part) + cpmpml 275433 | Zebra mixup and negative-only augs; CQT divided by mean negative image |
| 9 | Young for you | 0.88149 | 9 | no writeup found | - |
| 10 | Alex&Myles&Coolz&Jonny | 0.88148 | 10 | yes | Train CWT + CNN, swap CWT for same-size 1D conv, keep training |
| 11 | Hoyeol Sohn | 0.88148 | 7 | yes | Two dilated residual 1D CNNs, two bandpass settings |
| 12 | SiN Nakaism924 | 0.88146 | 13 | yes | CQT + CWT EfficientNet-B4 from SETI code, 137-model stack |
| 13 | solvers club, 4Curry&1Lasagna | 0.88133 | 12 | yes | Mean-noise normalisation, parallel CWT CNNs, MLP stacking |
| 14 | [husar.ai] CroDoc | 0.88121 | 15 | no writeup found | - |
| 15 | Fumihiro Kaneko | 0.88110 | 21 | yes | Average-PSD whitening, CQT abs + angle, time-shift crop |
| 16 | NVIDIA Reserve Team | 0.88098 | 17 | no writeup found | - |
| 17 | fpm | 0.88079 | 14 | no writeup found | - |
| 18 | == resnet34d == (hengck23) | 0.88067 | 18 | forum 275318 | Learnable CQT kernels into ResNet34 |
| 19 | We did it? | 0.88058 | 42 | yes | 5-channel CQT (H, L, V, H+L, H-L), random-sample mixing |
| 20 | Gravitational Surfers | 0.88056 | 22 | no writeup found | - |

Writeups beyond the top 20 (all in the bank): 21 Neutron Net, 23 AfterParty, 54 Yuki & schulta & Chizuchizu, 72 Omastar, 73 brachester, meaninglesslives (Barlow Twins, rank not stated), yassinealouini (lessons, rank not stated).
