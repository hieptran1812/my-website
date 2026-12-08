# Rainforest Connection Species Audio Detection (RFCx, 2021): top-20 writeup enumeration

- Slug: `rfcx-species-audio-detection` (competition id 21669)
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part2.md`, H2 `## Rainforest Connection Species Audio Detection` (facts, top 10, all 26 writeups with technique blocks, decision logs 1 to 3). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08: 1,143 rows public and private. Note: the API puts Hot Pursuit (4th) at public rank 4 although their title says "5th public LB".
- Writeups found: 26 (23 LB-linked + 6th place's second post 220981 + two forum posts with no technical content, 220458 and 220339). All covered in the post. Ranks 1 to 10 all have writeups.
- Ranks 12, 15, 17, 19, 20 have no writeup (beyond top 20 the writeups are ranks 21, 23, 25, 27, 32, 33, 38, 43).
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-rainforest-connection-species-detection-solutions.md`.

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private LWLRAP | Public rank (score) | Last sub / #subs | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|---|
| 1 | Watercooled | philippsinger, christofhenkel, ilu000 | 0.98189 | 1 (0.98257) | 2021-02-17 / 173 | writeups/watercooled-1st-place-solution (discussion/220563) | Masked-loss hard-label CNNs on TP/FP boxes, noisy-student weak-label 60 s models, per-species prior scaling |
| 2 | Selim Seferbekov | selimsef | 0.97831 | 2 (0.97609) | 2021-02-17 / 189 | writeups/selim-seferbekov-2nd-place-solution (discussion/220760) | Masked BCE bootstrap, 4 to 10 soft pseudo-label rounds with TP/FP resampled at p=0.5, FreqConv channel |
| 3 | SidChin | dicksonchin93, meaninglesslives | 0.97665 | 3 (0.97409) | 2021-02-17 / 308 | writeups/sidchin-3rd-place-solution (discussion/220522) | Hand-relabelled all of train_tp + Dryad frogs, BCE + negative-only Lsoft on noisy rows, heavy augmentation |
| 4 | Hot Pursuit | ybabakhin, kupchanski, pavel92 | 0.97166 | 4 (0.96994) | 2021-02-17 / 385 | writeups/hot-pursuit-4th-place-solution-5th-public-lb (discussion/220342) | SED framewise pseudo labels, s3/s18 balancing multipliers, single-class segmentation polish |
| 5 | birdcall revenge | aerdem4, takamichitoda, kuto0633 | 0.96879 | 7 (0.96328) | 2021-02-17 / 358 | writeups/birdcall-revenge-5th-place-solution-training-strat (discussion/220432) | 3-stage SED ResNet18, loss only on labelled frames, team-ensemble relabelling |
| 6 | 🐼Tropic Thunder🐼 | antorsae, jpison, amezet, pavelgonchar | 0.96839 | 6 (0.96370) | 2021-02-17 / 234 | writeups/tropic-thunder-6-solution-tropic-thunder-no-hand-l (discussion/220446) + discussion/220981 | Per-class fixed crops of linear spectrogram, NaN-masked focal loss, Mixover, no hand labels |
| 7 | Beluga & Peter | gaborfodor, pestipeti | 0.96762 | 5 (0.96527) | 2021-02-17 / 166 | writeups/beluga-peter-7th-place-solution-beluga-peter (discussion/220443) | Manual relabelling via annotation app, PANN cnn14 + SED CNNs, 80+ models |
| 8 | SHINO | shinoda18 | 0.96617 | 9 (0.95853) | 2021-02-17 / 97 | writeups/shino-8th-place-solution (discussion/220803) | 2,428 hand-labelled 5 s clips, PANNs Dense161 SED, 15 models |
| 9 | Chris Deotte | cdeotte | 0.96306 | 8 (0.96024) | 2021-02-17 / 93 | writeups/chris-deotte-9th-place-post-process-lb-0-926-to-lb (discussion/220389) | Masked BCE EffNetB2, per-species odds scaling to test prior (+0.037) |
| 10 | RNA | bigironsphere | 0.95827 | 10 (0.95580) | 2021-02-17 / 35 | writeups/rna-10th-place-solution-agnostic-loss-for-semi-sup (discussion/220319) | Agnostic loss (unknown = excluded), iterative thresholded pseudo labels, ResNeSt |
| 11 | CPMP | cpmpml | 0.95290 | 12 (0.94790) | 2021-02-17 / 141 | writeups/cpmp-11th-place-the-0-931-magic-explained-image-cl | Classify each TP/FP box crop, masked BCE, frequency gradient channel |
| 12 | tugstugi | tugstugi | 0.94949 | 21 (0.93873) | 2021-02-17 / 187 | no writeup found | - |
| 13 | Ryan Epp | reppic | 0.94861 | 16 (0.94316) | 2021-02-17 / 200 | writeups/ryan-epp-13th-place-solution-mean-co-teachers-and- | Mean teacher, co-teaching on pseudo labels, heavy mixup |
| 14 | Is species id your target? | ks2019, prateekagnihotri | 0.94823 | 18 (0.94131) | 2021-02-17 / 37 | writeups/is-species-id-your-target-14th-place-solution-bina | Single binary B0 on per-species frequency crops |
| 15 | vim | hrfhgrthdyrd, vildhet, snakayama | 0.94705 | 20 (0.93890) | 2021-02-17 / 323 | no writeup found | - |
| 16 | かえる&Hiraiwa&修論 | hidehisaarai1213, yasufuminakama, kaerunantoka, thiraiwa | 0.94656 | 15 (0.94492) | 2021-02-17 / 313 | writeups/hiraiwa-17th-place-solution (title says 17th) | Box-crop EffNet image models stacked + rank-averaged SED |
| 17 | UEMU | asaliquid1011 | 0.94575 | 13 (0.94630) | 2021-02-17 / 217 | no writeup found | - |
| 18 | ‎ | hengck23 | 0.94566 | 14 (0.94503) | 2021-02-17 / 47 | writeups/completed-rank-19th-solution-in-13-days-lb-0-937-0 (title says 19th) | Sliding-window resnet34 on PCEN log mel, FP augmentation |
| 19 | green tree frogs | thomeou, mangeption, betterlate | 0.94562 | 11 (0.94920) | 2021-02-17 / 324 | no writeup found | - |
| 20 | Amed | ulrich07, amedprof, louise2001 | 0.94460 | 25 (0.93550) | 2021-02-17 / 66 | no writeup found | - |
