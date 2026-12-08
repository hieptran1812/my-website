# BirdCLEF+ 2026 (Brazilian Pantanal): top-20 writeup synthesis

- Slug: `birdclef-2026` (Kaggle, Research segment; 4,094 teams; USD 50,000; CPU-only 90-minute inference)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part3d.md`, H2 `## BirdCLEF+ 2026: Brazilian Pantanal (birdclef-2026)` (facts, top 10, all 44 writeups, decision logs for ranks 1 to 3, technique blocks for every writeup). This file does not repeat that detail.
- Leaderboard from `competitions.LeaderboardService/GetLeaderboard` as recorded in the bank (fetched 2026-12-08). Public 34% / private 66%.
- Writeups found: 44 (40 ranked Kaggle writeups and forum solution posts, 1 removed team, 3 unranked or self-reported discussion posts). All 44 are covered in `content/blog/machine-learning/learn-from-kaggle/kaggle-birdclef-2026-solutions.md`. The progress log in discussion 681146 is cited as context, not counted.
- Ranks 15 and 20 have no writeup; their scores are not in the bank.

## Top-20 table

| Priv rank | Team | Private | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|
| 1 | Nikita Babych | 0.96574 | 1 | writeups/1st-place-solution-noisy-student-meets-distillati | Cosine Perch v2 distillation, 2-round Noisy Student with capped PL, LSS injector, 9 models + Perch rank blend 0.8/0.2 |
| 2 | tennogh | 0.96013 | 12 | writeups/2nd-place-diverse-ensemble-with-pseudo-labeling-a | 5 soundscape PL rounds without Perch KD, soft AUC + 0.25 BCE, Insecta specialist, near-equal 7-member blend |
| 3 | kapenon | 0.95992 | 541 | writeups/3rd-place-solution | 3-model OpenVINO ensemble, sampling shares, site/hour prior fusion, per-file scaling |
| 4 | BirdCLEF+ 2026 Team | 0.95902 | 3 | writeups/4-th-place-solution | Perch v2 (0.40) as rank-gating prototype over SED and Perch-distilled SEDs, CPU lane scheduler |
| 5 | Jiacheng Ma | 0.95824 | 26 | writeups/5th-place-solution-both-are-all-you-need | Perch-distilled CNN SEDs + public ProtoSSM/Distilled SED, dB-multiplicative filter aug "bug" |
| 6 | Sinan Calisir | 0.95762 | 9 | writeups/6th-place-solution | Independent soft-PL tracks per backbone, one fused OpenVINO graph per ensemble, equal rank blend |
| 7 | 空飛ぶ宝石 (takanashihumbert) | 0.95715 | 45 | writeups/2026-birdclef-7th-solution | Hand re-labelled ~4k clips into 10 s windows, Perch v2 / BirdSet distillation, own ProtoSSM |
| 8 | kazumax | 0.95675 | 73 | writeups/8th-place-solution | 5 s Perch-distilled SEDs + 60 s GRU/LSTM/GBDT stackers with priors |
| 9 | Yannan Chen | 0.95661 | 2 | writeups/private-9th-public-2nd-solution | 10 s EffNetV2-S, class-interaction module on unmixed labelled soundscapes, Noisy Student |
| 10 | coolz | 0.95627 | 11 | writeups/10th-solution-simple-model-as-always | Perch v2 ported to PyTorch + 4-layer transformer SED head, 20 s input, ecological priors |
| 11 | Oh Captain! My Captain! | 0.95599 | not in bank | writeups/704258 | No Perch; small EfficientNets, 480 mels, 20 s, nocall class |
| 12 | Bobbing Redstart | 0.95581 | not in bank | writeups/12th-place-solution-mixmax-regularization | Data repair + CASL + MixMax consistency, no Perch |
| 13 | riesentots | 0.95550 | not in bank | writeups/13th-solution | 6 OpenVINO CNN/SED + public Perch/ProtoSSM 0.5/0.5 |
| 14 | Dieter | 0.95531 | not in bank | writeups/14th-place-solo-gold-solution | 20 s EffNetV2-B3 SED student, BirdNET-v3-style neck, histogram matching |
| 15 | YK | not in bank | 6 | no writeup | - |
| 16 | goonew | 0.95482 | not in bank | writeups/16th-place-solution | SED pretrained on BirdCLEF 2021 to 2025, soft AUC, hard negatives, background bed |
| 17 | BUET_Perceptron | 0.95475 | 7 | writeups/not-just-birds-cross-mutation-distillation-meets | Cross-family pseudo labels + Mamba ProtoSSM |
| 18 | Win or lose? | 0.95463 | not in bank | writeups/birdclef-2026-18th-place-solution-ensemble-is-all | 3-branch rank ensemble, event vs texture smoothing |
| 19 | Arunodhayan | 0.95452 | 8 | writeups/birdclef-2026-solution-writeup-19th-place-sel | EffNetV2-S pretrained on 9,257 species, HGUNet-SED, gates |
| 20 | not in bank | not in bank | not in bank | no writeup | - |
