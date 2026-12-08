# BirdCLEF 2022: top-20 and writeup enumeration

- Slug: `birdclef-2022` (competition id 33246, forum id 1817310); 801 teams (API totalTeams).
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part2.md`, H2 `## BirdCLEF 2022 (birdclef-2022)` (facts, decision logs 1 to 3, technique blocks for all 25 sources, CLEF working notes). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08. Public/private split 16%/84%.
- Rank 18 "Golden birds" (jesucristo, jinssaa) is the team of the CLEF working note paper-161 (Conde & Choi, self-reported 18th); private 0.7733 matches the paper's class-wise quantile ensemble (0.7971 / 0.7733).

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | KDL | selimsef, vladimirsydor, ivanpan, realsleim | 0.8527 | 2 | kdl-1st-place-solution-models-it-s-not-all-birdnet | BirdNET + 4 members' SED/CNN blend; stride-1 SED, 15 s chunks, pretrain then scored-bird finetune |
| 2 | LeonShangguan | jionie, leonshangguan | 0.8438 | 1 | leonshangguan-public-1-private-2-private-7-8-poten | Host's BirdNET-Analyzer with species list cut to scored birds + post-processing |
| 3 | UEMU & slime | asaliquid1011, martynoveduard | 0.8126 | 4 | uemu-slime-3rd-place-solution | Bird split: CNN+SED BCE for 14 common, focal SED for 7 rare; per-group thresholds |
| 4 | =( | vlomme | 0.8037 | 3 | 4th-place | Own 2020/2021 pipeline; all birds then 21; per-species thresholds |
| 5 | Common Kestrel | yokuyama | 0.8004 | 10 | common-kestrel-5th-place-solution | 2021 2nd-place CNN x9; Audacity hand-cut minority files; 90th-percentile thresholds |
| 6 | shinmura0 | shinmurashinmura | 0.8000 | 6 | shinmura0-6th-place-solution-human-in-the-loop | Human-in-the-loop 2,000 verified clips; ThreshD per-file threshold lowering |
| 7 | Iafoss | iafoss | 0.7964 | 30 | iafoss-7th-place-solution | CQT front end, transformer sequence model, multistep PL + segmentation loss |
| 8 | Kolya Forrat | kolyaforrat | 0.7906 | 18 | kolya-forrat-8th-place-solution-and-gold-on-last-a | Manual trimming; class-weight multiply at inference; last-day PL model |
| 9 | FLY | truonghoang, gwanghan, nvnnghia | 0.7898 | 12 | fly-9th-place-summary | SED b5 x ResNeSt product; OOF soft targets; top 33% True |
| 10 | yuvaramsingh | yuvaramsingh | 0.7860 | 37 | no writeup found | - |
| 11 | Kakapoo | group16, moeflon, gertjandemulder, emield, jeroenvdd | 0.7847 | 9 | kakapoo-11th-place-solution | 2021 2nd-place CNNs; top-K percentile threshold; shift and soundscape boost |
| 12 | Blablabla | parapapapam, bakeryproducts | 0.7830 | 5 | no writeup found | - |
| 13 | BirdsStandWithUkraine | hypocrites | 0.7794 | 7 | birdsstandwithukraine-few-words-about-14th-place-s | TF EfficientNets, mel/PCEN, AutoPool; metric as balanced accuracy |
| 14 | Tamo | yuyuki11235 | 0.7759 | 32 | no writeup found | - |
| 15 | furu | mhyodo, takemi, syamoji141chan, kunihikofurugori, ryutadokoro | 0.7753 | 14 | furu-15th-place-summary | Pretrain non-scored, finetune scored; voting re-weighting; hand labels (327065) |
| 16 | Sprout Song | andy2709, hamishdickson, arc144 | 0.7749 | 20 | no writeup found | - |
| 17 | Ari + Enzo | vexxingbanana, neomaoro | 0.7735 | 22 | ari-enzo-simple-17th-place-solution-0-81-public-0- | 2021 2nd-place pipeline, spectrograms resized to 256 x 512 |
| 18 | Golden birds | jesucristo, jinssaa | 0.7733 | 11 | CLEF paper-161 (no Kaggle writeup) | Selective mixup of scored birds; class-wise quantile thresholds |
| 19 | pnq | paniquex | 0.7730 | 26 | pnq-19th-place-solution-single-cnn-model | Single ResNeSt50; nocall-weighted loss; taxonomy aux heads |
| 20 | Jie Wu | lftuwujie, amgis3, ludovick, baosenguo | 0.7714 | 8 | no writeup found | - |

## Writeups beyond top 20 (LB-linked)
23 bilzard, 34 sqrt4kaido, 43 Kinosuke, 50 Node, 65 Enemy PIDGEY used SAND-ATTACK, 70 Lovely Bird, 571 thacrobatheskis.

## Extra forum sources
327565 host recap, 327065 hand-labelling journey (furu), 327744 gold-zone summary table, 333581 working-note award.

Total: 21 LB-linked writeups + 4 extra forum sources = 25 sources, all covered in the post. CLEF papers 161, 168, 170, 171, 174 also summarised.
