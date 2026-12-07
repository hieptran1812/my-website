# Freesound General-Purpose Audio Tagging (2018, DCASE 2018 Task 2): top-20 writeup synthesis

- Slug: `freesound-audio-tagging` (competition id 8900)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## freesound-audio-tagging` (facts, top 10, decision logs for ranks 1 to 3, technique blocks for ranks 1, 2, 3, 4, 5, 7, 8, 21).
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08. Public LB scored on about 300 files (19% of the scored test set), so the shake-up is large.
- Writeups: 21 found = 8 in the bank + 12 extra DCASE 2018 Task 2 technical reports + 1 Kaggle topic (daisukelab, discussion/57051). Chakraborty_33 is team Gyat's fuller report (same team as discussion/62422, counted once). Surrey baseline (Kong_87) is the organisers' baseline, not counted. Rank mapping for 8 DCASE reports is UNVERIFIED (no Kaggle team named); they are placed by DCASE private score.
- Used by post: `content/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2018-solutions.md`.

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private MAP@3 | Public rank (score) | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | Cochlear.ai | finejuly, hyunguilim | 0.95381 | 2 (0.97508) | DCASE2018_Jeong_102.pdf | Single-block SE-DenseNet on log-mel and waveform, mixup lambda>0.5, batch-wise loss masking, 30-model geometric mean |
| 2 | Matthias Dorfer CPJKU | dmatte | 0.95175 | 9 (0.96511) | DCASE2018_Dorfer_999.pdf | VGG-style FCN + GAP over class maps, iterative self-verification of unverified labels |
| 3 | Surrey CVSSP | qiuqiangkong, tqbl95 | 0.95124 | 15 (0.96124) | DCASE2018_Iqbal_89.pdf | Silence-split chunks, VGG13/CRNN/gated nets, loss weighting + pseudo-label promotion, LR stacking of 8 |
| 4 | NUDT | kelexu, aadan2017, wangdezhi, blackblackman | 0.94983 | 1 (0.97785) | discussion/62634; DCASE2018_Kele_72.pdf | ResNeXt/ResNet/DPN on raw, 3-channel log-mel, mixup, GBDT meta-learner |
| 5 | Emilia_NTU | thomeou, mangeption | 0.94957 | 11 (0.96345) | DCASE2018_Nguyen_106.pdf (Judges' Award) | Background-noise normalisation, iterative pseudo-label verification, label smoothing, 8-model ensemble |
| 6 | [ods.ai] Alejandro | alexbird | 0.94931 | 17 (0.96068) | no writeup found | - |
| 7 | Deep Lake | hedgehogcode, bull100825 | 0.94778 | 7 (0.96622) | DCASE2018_Wilhelm_109.pdf | 1D raw + 2D mel CNNs fused by dense net, same/different-class summation |
| 8 | SainathAdapa | sainathadapa | 0.94328 | 8 (0.96566) | discussion/64262 | MobileNetV2 on log-mel + PCA stats, variable-length crops, 300-prediction TTA |
| 9 | hearingwolistening | winnerineast, miao007 | 0.94303 | 16 (0.96068) | no writeup found | - |
| 10 | Daniel Havir | danielhavir | 0.94290 | 24 (0.95514) | no writeup found | - |
| 11 | Kuaiyu | sailorwei, liuyanfang, rxhmedia | 0.94226 | 5 (0.96899) | DCASE2018_WEI_53.pdf | 18-layer 1D ResNet + Inception 2D on 3-channel log-mel, rank averaging |
| 12 | kardec | kardecbp | 0.94187 | 20 (0.95736) | possibly DCASE2018_Pantic_86.pdf (UNVERIFIED) | CQT/mel CNN zoo + ImageNet MobileNet/InceptionV3, PCA + LR stack |
| 13 | paiforsyth | paiforsyth | 0.94175 | 10 (0.96511) | no writeup found | - |
| 14 | daisukelab | daisukelab | 0.94162 | 6 (0.96788) | discussion/57051 | SEResNet-50, no 16 kHz downsampling, 128 mels, mixup + cutout, oversampling |
| 15 | Kevin Wilkinghoff | kevinwilkinghoff | 0.94136 | 21 (0.95625) | DCASE2018_Wilkinghoff_80.pdf | Five feature-specific CNNs (PLP, MFCC, mel96, mel128, raw), label smoothing by verification, 416-param LR fusion |
| 16 | Ducky | triply, shansiliu | 0.94046 | 3 (0.97342) | DCASE2018_Ren_64.pdf | VEGAS-pretrained DenseNet + SoundNet + 1D ResNet, SoX augment, confidence re-crop at test |
| 17 | Ljr827 | ljr827 | 0.93725 | 13 (0.96290) | no writeup found | - |
| 18 | Li Ming | tauriel | 0.93725 | 14 (0.96290) | no writeup found | - |
| 19 | YUNFEI DUAN | kownse | 0.93610 | 12 (0.96345) | no writeup found | - |
| 20 | GooDooDoo | junwang4 | 0.93520 | 18 (0.95902) | no writeup found | - |
| 21 | Gyat | gyat2017 | 0.93276 | 31 (0.94795) | discussion/62422 + DCASE2018_Chakraborty_33.pdf | Three CNNs + XGBoost stack; best single model 0.915 private |

## Writeups below rank 21 (Kaggle rank UNVERIFIED, DCASE private score)

Agafonov_74 (0.9275), Khadkevich_88 (0.9188), Kim_21 (0.9174), Xu_28 (0.9081), Yu_43 (0.8807), Han_35 (0.8723), Hanyu_48 (0.7877), Colangelo_61 (0.6978). Per-writeup technique blocks: scratch notes compiled from each PDF (front end, backbone, labels, aug, inference, reported numbers).
