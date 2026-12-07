# NIPS4B 2013 Multi-label Bird Species Classification: top-20 writeup enumeration

- Slug: `multilabel-bird-species-classification-nips2013` (competition id 3645). Used by post `kaggle-2013-whale-and-bird-challenges-solutions`.
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## multilabel-bird-species-classification-nips2013`.
- Leaderboard pulled 2026-12-08 (32 rows). Scores match the bank.
- 9 writeups found (ranks 1, 2, 3, 4, 5, 6, 8, 10, 11), all covered in the post. Working notes in the NIPS4B 2013 proceedings, ch. 7; forum topic 6383.

## Top-20 table

| Priv rank | Team | Members | Private AUC | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | Mario | mariotsaberlin (Mario Lasseck) | 0.91751 | 3 | NIPS4B proceedings ch. 7.2; https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383 | median-clipping segmentation, 9,198 segment templates, per-class selection, ExtraTreesRegressor |
| 2 | les bricoleurs | mattwescott, dima42 | 0.91577 | 1 | https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/writeups/les-bricoleurs-reflections | half-second MFCC windows, labels copied to windows, RF with 87 outputs, mean pooling |
| 3 | Rafael | potamitis | 0.91251 | 2 | https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383 (comment) | binary-relevance RF on band stats, ROI codebooks, gated cross-correlation |
| 4 | DB2 | zhaogang, waltchan, palmtree | 0.89624 | 6 | NIPS4B proceedings ch. 7.6 | windowed MFCC stats, linear blend of GBM, RF, glmnet |
| 5 | Maxim Milakov | milakov | 0.89568 | 10 | https://www.kaggle.com/competitions/multilabel-bird-species-classification-nips2013/discussion/6383 (comment) | 50 CNNs, time rotation + frequency shift |
| 6 | ELM@KE | elmke143599 | 0.89525 | 4 | NIPS4B proceedings ch. 7.4 | DAE features on MFCC patches, pairwise SVM + RDT ranking merge |
| 7 | KazAnova | kazanova | 0.89411 | 7 | no writeup found | - |
| 8 | ABIA | donghyun, jinseoknam | 0.89374 | 5 | NIPS4B proceedings ch. 7.4; 6383 comment by Jinseok Nam | DAE features + single-hidden-layer NN |
| 9 | beluga | gaborfodor | 0.89319 | 11 | no writeup (leakage comment only) | - |
| 10 | Luca Massaron | lucamassaron | 0.89040 | 8 | NIPS4B proceedings ch. 7.5 | Vowpal Wabbit logistic + hinge on MFCC windows, GBC, harmonic mean |
| 11 | danstowell | danstowell | 0.88502 | 9 | NIPS4B proceedings ch. 7.3 | median-filtered MFCC stats, random forest |
| 12 | jajo | djajetic | 0.87643 | 12 | no writeup found | - |
| 13 | Martin Martin | martin22 | 0.86691 | 14 | no writeup found | - |
| 14 | The Corvids | davhab, oliverwilkie | 0.86601 | 13 | no writeup found | - |
| 15 | Alberto Bosko Boschetti | boskaiolo | 0.85383 | 16 | no writeup found | - |
| 16 | still_no_name | abhishek, mattvonrohr, thakurrajanand | 0.85237 | 17 | no writeup found | - |
| 17 | Euclides Fernandes Filho | euclides | 0.85087 | 15 | no writeup found | - |
| 18 | Jingwei Zhang | iceboal | 0.84556 | 19 | no writeup found | - |
| 19 | sleepy red panda | ryankiros | 0.83820 | 18 | no writeup found | - |
| 20 | SABIOD team | sabiodteam | 0.82420 | 20 | no writeup found | - |
