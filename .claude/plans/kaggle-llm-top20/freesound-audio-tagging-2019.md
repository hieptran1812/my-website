# Freesound Audio Tagging 2019 (DCASE 2019 Task 2): top-20 writeup enumeration

- Slug: `freesound-audio-tagging-2019` (competition id 10700)
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## freesound-audio-tagging-2019` (facts, top 10, all 20 writeups with per-writeup technique blocks, decision logs 1 to 3). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08: 418 rows on the private LB. Every public displayScore reads 0.00000 (two-stage kernels competition; stage-1 public scores were wiped), so the public rank column is meaningless.
- Stage-2 re-run bug (topic 98017): ranks 1 and 2 swapped after the dataset-versioning fix.
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-freesound-audio-tagging-2019-solutions.md`. Writeups found: 20 (all covered). Rank 10 has no writeup, so rank 11 (Kuaiyu) takes the 10th full subsection.

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private lwlrap | Last sub / #subs | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | Ruslan Baikulov | romul0212 | 0.75980 | 2019-06-11 / 2 | writeups/ruslan-baikulov-1st-place-solution-released-on-a-g (discussion/95924) | Aux-skip-attention CNN, hand relabelling, Lsoft on noisy, SigmoidConcat + add mixers, MLP stack, geometric mean |
| 2 | the art of ensemble | shentao, action, garybios, mdlviper | 0.75913 | 2019-06-10 / 2 | writeups/the-art-of-ensemble-2nd-place-solution (discussion/97815) | 9-layer CNN, max on time / avg on mel, global features, noisy pretraining, per-class NN stacker |
| 3 | Dmytro Danevskyi | ddanevskyi | 0.75892 | 2019-06-10 / 2 | writeups/dmytro-danevskyi-3rd-place-solution (discussion/97926) | Shallow 2D + 1D CNNs, frequency channel, LSEP, OR-mixup, iterative noisy pseudo-labels |
| 4 | [kaggler-ja/AIMS] OUmed | osciiart, junyasato | 0.75787 | 2019-06-11 / 2 | writeups/kaggler-ja-aims-oumed-4th-solution-multitask-learn (discussion/96440) | ResNet34 + EnvNet-v2, curated/noisy multitask heads, sharpened soft pseudo-labels |
| 5 | Janek Ebbers | jebbers667 | 0.75521 | 2019-06-11 / 2 | no Kaggle writeup; README + DCASE 2019 workshop paper | CRNN, superposition mixup, frequency warping, masking, SWA |
| 6 | Miguel Pinto | mnpinto | 0.75421 | 2019-06-11 / 2 | writeups/miguel-pinto-6th-place-solution-fastai (discussion/96680) | fastai xresnets, flips as 320 labels, loss only on unsolved samples |
| 7 | [kaggler-ja] Shirogane | hidehisaarai1213, d1348k, kaerunantoka | 0.75302 | 2019-06-10 / 2 | writeups/kaggler-ja-shirogane-7th-place-solution-with-comme (discussion/97812) | sox copies, Strength Adaptive Crop, noisy warm-up |
| 8 | Eric Bouteillon | ebouteillon | 0.75190 | 2019-06-10 / 2 | writeups/eric-bouteillon-8th-place-solution-specmix-and-war (discussion/95382) | warm-up pipeline, SpecMix |
| 9 | 4 people | iafoss, suicaokhoailang, theoviel, yanglehan | 0.74835 | 2019-06-10 / 2 | writeups/4-people-9th-place-solution-smaller-and-faster (discussion/95409) | small fast CNNs, 64 mels, curated + 5k best noisy |
| 10 | [ods.ai] Beyer Dynamic 770 Pro | kazanova, dsalex, zfturbo, bolkonsky | 0.74399 | 2019-06-11 / 2 | no writeup found | - |
| 11 | Kuaiyu | sailorwei, liuyanfang | 0.74140 | 2019-06-11 / 2 | writeups/kuaiyu-13th-place-solution-public-lb-brief-summary (discussion/95344) + DCASE tech report | InceptionV3 curated + cnn-8 weighted CE, geometric mean |
| 12 | Giba & Costas | titericz, voglinio | 0.73997 | 2019-06-10 / 2 | no writeup found | - |
| 13 | VFA | akirasosa | 0.73993 | 2019-06-07 / 2 | writeups/vfa-13rd-solution-summary (discussion/95429) | window CNN, RNN + RAkEL stage 2, 0.75:0.25 soft pseudo-labels |
| 14 | [kaggler-ja] mrkmakr | mrkmakr | 0.73944 | 2019-06-10 / 2 | no writeup found | - |
| 15 | [kaggler-ja] JTC kagglers | mhiro2, gegege, yoshitaka1105 | 0.73897 | 2019-06-09 / 2 | no writeup found (mhiro2's public kernel was the base of ranks 1, 8, 9) | - |
| 16 | fj-bizpro-b | yuta0001, yusukexhamada, ikousuke, kaaccount, toriais | 0.73750 | 2019-06-11 / 1 | no writeup found | - |
| 17 | CP-JKU | khalvic | 0.73739 | 2019-06-08 / 2 | no writeup found | - |
| 18 | [ods.ai] Ilya | ilialar | 0.73733 | 2019-06-09 / 2 | writeups/ods-ai-ilya-video-of-the-18th-place-solution-and-g (discussion/97756) | curated only, 24-model blend, TTA30 |
| 19 | 和你一起虚度时光 | ryanzhang | 0.73399 | 2019-06-11 / 2 | writeups/my-write-up (discussion/95785) | window signal-to-noise selection, two pseudo-label sets |
| 20 | 3x6min | lftuwujie, jihangz | 0.73384 | 2019-06-11 / 2 | writeups/3x6min-semi-supervised-part-of-20th-solution (discussion/97829) | teacher/student heads, ArcFace, time reversal as 80 extra classes |

Writeups below rank 20 (all covered in the post): 21 Dombra Power, 28 Maxwell is observing..., 38 daisukelab, 78 Audio4Fun, 107 03:00 AM, 210 Robert Bracco.
