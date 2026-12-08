# BirdCLEF 2023: top-20 and writeup enumeration

- Slug: `birdclef-2023` (competition id 44224, forum id 2766830); 1,189 teams (API totalTeams).
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part3.md`, H2 `## BirdCLEF 2023: Kenya, padded cmAP` (facts, decision logs 1 to 3, technique blocks for all 19 writeups, CLEF working notes). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08. Public/private split 35%/65%.
- Writeups found: 19 (17 Kaggle writeups or forum posts, 2 CEUR-only working notes: DS@GT private 592, Minut et al. private 772). Ranks 11, 13, 15, 16, 17, 19 have no writeup found.

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | Volodymyr | vladimirsydor | 0.76392 | 2 | volodymyr-1st-place-solution-correct-data-is-all-y | Re-download XC past the 500-file cap; 3 SED models in ONNX; count^-0.5 sampling |
| 2 | griffith | honglihang | 0.76369 | 3 | griffith-2nd-place-solution-sed-cnn-with-7-models- | 3 SED + 4 CNN in OpenVINO (~40% faster) |
| 3 | adsr | mariotsaberlin | 0.76309 | 1 | adsr-3rd-place-solution-sed-with-attention-on-mel- | SED attention over frequency bands, reverb aug, TorchScript + shared mels |
| 4 | atfujita | atsunorifujita | 0.75688 | 4 | atfujita-4th-place-solution-knowledge-distillation | Distil Google Bird Vocalization Classifier into 4 eca_nfnet_l0 |
| 5 | Yevhenii Maslov | evgeniimaslov2 | 0.75498 | 5 | yevhenii-maslov-5th-place-solution | 15 SED EfficientNet fold models, pseudo labels, ONNX + threads |
| 6 | anonamename | anonamename | 0.75384 | 10 | anonamename-6th-place-solution-birdnet-embedding-c | CNN + frozen BirdNET V2.2 embeddings |
| 7 | MSU+YSDA+HSE | eviltsundera, dreminm, martynoveduard, loonypenguin | 0.75347 | 9 | msu-ysda-hse-top-7th-solution-sumix-augmentation-d | sumix + self-distillation, 19 models OpenVINO |
| 8 | furu-nag | kunihikofurugori | 0.75285 | 7 | furu-nag-8th-place-solution-implementing-multimoda | YOLOv8 crop selection, geographic and resonance mixup |
| 9 | Synergy | harshitsheoran, nischaydnk, ivanaerlic | 0.75201 | 8 | synergy-9th-place-solution-7-cnn-models-ensemble | 4 rounds: labels, distillation, AWP/SWA, pseudo labels; 7 CNNs OpenVINO |
| 10 | LeonShangguan | leonshangguan | 0.74962 | 14 | leonshangguan-10th-place-solution | Progressive pretraining over mel settings; 6/7 small SED nets ONNX |
| 11 | FLY | haqishen, truonghoang, nvnnghia | 0.74753 | 15 | no writeup found | - |
| 12 | Aphysict | aphysict | 0.74673 | 6 | discussion/412768 | 8 CNNs (4 backbones x 2 spectrogram configs) OpenVINO, FilterAugment |
| 13 | Aindriú | andtem2000, rehanahmed, solver1605 | 0.74537 | 11 | no writeup found | - |
| 14 | Natalia Yurasova | nataliayurasova | 0.74443 | 20 | discussion/413209 | Small 144x244 input, geo coordinates input, librosa ROI |
| 15 | S. Tomizawa | shigemitsutomizawa | 0.74358 | 13 | no writeup found | - |
| 16 | AssazzinShiro | ludovick, ksouriazer | 0.74272 | 16 | no writeup found | - |
| 17 | agcsdedf | agcsdedf, ouyangbo123, wangyuan456 | 0.74168 | 18 | no writeup found | - |
| 18 | Overfitted! | tjamali | 0.74073 | 17 | 18th-place-solution-sed-with-attention | SED on composite mixed mels, b0 |
| 19 | MYSO&UEMU | asaliquid1011, myso1987 | 0.73987 | 12 | no writeup found | - |
| 20 | yokuyama&moritake04&nyamoke | yokuyama, moritake04, yiiino, mobykjr, vupasama | 0.73929 | 23 | yokuyama-moritake04-nyamoke-20th-place-solution-se | 5-model SED + CNN ONNX ensemble |

Beyond the top 20: 24 hyeongchan kim, 37 Kirderf, 592 DS@GT (CEUR paper-177), 763 Paul Nussbaum, 772 Mihai Minut (CEUR paper-176). Total 19, all covered in `kaggle-birdclef-2023-solutions`.
