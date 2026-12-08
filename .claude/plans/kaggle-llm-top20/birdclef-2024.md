# BirdCLEF 2024: top-20 and writeup enumeration

- Slug: `birdclef-2024` (competition id 70203, forum id 4506154); 974 teams (API totalTeams).
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part3.md`, H2 `## BirdCLEF 2024 (birdclef-2024)` (facts, decision logs 1 to 3, technique blocks for all 17 Kaggle writeups + 3 CEUR working notes). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08. Public/private split 35%/65%.
- 9th-place writeup re-fetched 2026-12-08 (`WriteUpsService/GetWriteUpBySlug {competitionName, slug}`) for the CAD weight and temperature tables.
- Ranks 32 to 245 (214 teams) share the identical private score 0.649998 (public-notebook block, per the CLEF overview).

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private | Public rank (score) | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | Team Kefir | arsenypoyda, chemrovkirill | 0.690391 | 4 (0.738566) | team-kefir-1st-place-solution | CE-trained EffNet-B0 + RegNetY-008 on 10 s, sigmoid at inference, min() ensemble, classifier-filtered train + pseudo-labelled soundscapes, OpenVINO |
| 2 | adsr | mariotsaberlin | 0.690354 | 6 (0.727939) | adsr-2nd-place-solution | 6 EffNet-B0; soundscape clips mixed into train samples with max(target, pseudo); 3 PL rounds; checkpoint soups |
| 3 | NVBird | cpmpml, christofhenkel, theoviel | 0.689970 | 3 (0.742124) | nvbird-3rd-solution | Level-0 big ensembles (AVES, SED v2s) label soundscapes; 14 EfficientViT-B0/MnasNet students in ONNX |
| 4 | Team Cerberus | tamotamo, yokuyama, ajobseeker | 0.687770 | 1 (0.746911) | team-cerberus-4th-place-solution-team-cerberus | Mel CNNs + raw-signal CNN, 2.5 s shifted TTA, smoothing + cut-off, no PL |
| 5 | coolz | cooolz | 0.687173 | 2 (0.743960) | coolz-5th-solution | Raw waveform reshaped 2x1000x80 into HGNet-B0 + EffNet-B0 mel + fused model |
| 6 | penguin46 | ryotayoshinobu | 0.687160 | 8 (0.720383) | penguin46-6th-place-solution | 2023 2nd-place pipeline, per-chunk soft PL loss, RMS crop sampling, smoothing + 0.2 global mean |
| 7 | Team Unicorn | honglihang | 0.683826 | 5 (0.728086) | team-unicorn-7th-place-solution-for-the-birdclef-2 | BirdNET-mined soundscape clips, KD, Sumix, INT8, rare-species model |
| 8 | kapenon | kapenon | 0.679283 | 28 (0.696599) | kapenon-8th-place-solution | Pretrain on 2021-2023 non-target species, one PL round, Sumix, OpenVINO |
| 9 | Aphysict | aphysict | 0.678912 | 12 (0.714528) | aphysict-9th-place-recap | CAD bottleneck: SupCon on domain labels (train vs soundscape); no CV |
| 10 | Tamo | yuyuki11235 | 0.676226 | 23 (0.701316) | tamo-10th-solution | 3-stage training, SNR-mixed PL soundscapes, lowest-entropy 10% filter |
| 11 | BestOverfitting | lihaoweicvch, itsuki9180, leehann, gentlezdh, herminw | 0.674974 | 16 (0.705383) | bestoverfitting-11st-solution | 2023 4th-place model, EffNet-B0/B1/B2, 2021-2024 + ff1010bird nocall, MixupV2 |
| 12 | Human Torus Team | igorkrashenyi, vialactea, vladimirsydor, programmaticart | 0.673168 | 10 (0.715543) | no writeup found | - |
| 13 | gorinars | gorinars | 0.672657 | 34 (0.693457) | no writeup found | - |
| 14 | Shiro & Yuanzhe | ludovick, yuanzhezhou | 0.668663 | 7 (0.721115) | no writeup found | - |
| 15 | InnerVoice | adityakumarsinha | 0.666681 | 20 (0.702210) | innervoice-public-20th-private-15th-solution | BirdSet XCM pretrain, uncertainty-driven PL selection |
| 16 | RenWaTake | kzptij | 0.666160 | 15 (0.709999) | no writeup found | - |
| 17 | kwon yong deuk | kwonyongdeuk | 0.655214 | 82 (0.672215) | no writeup found | - |
| 18 | Moyashii | akinosora | 0.655047 | 14 (0.712656) | moyashii-18th-place | Multi-label KD loss (MLD), four distilled students |
| 19 | Lucas Perret | lperret | 0.655018 | 39 (0.692178) | no writeup found | - |
| 20 | Sugar0 | sugar0 | 0.654970 | 40 (0.691517) | no writeup found | - |

## Writeups beyond the top 20

- 25th (self-reported) aadityaporwal, discussion 511564; 27th (self-reported) discussion 511793; 31st Sietse Schroder writeup; 247th Team Epoch writeup (best working note). Total 17 Kaggle writeups; plus CEUR notes by Lasseck (2nd), Hong (7th), Team Epoch.
