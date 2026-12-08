# Bengali.AI Speech Recognition: top-20 writeup enumeration

- Slug: `bengaliai-speech` (competition id 52324)
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part3b.md`, H2 `## Bengali.AI Speech Recognition` (facts, top 10, all 30 writeups with per-writeup technique blocks, decision logs 1 to 3). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08: 745 rows on the private LB (one "[Deleted]" team at rank 13). Public LB = 46% of test, private = 54%. Metric: mean WER (lower is better).
- Ranks 6, 8, 9 have no writeup, so ranks 11 (DT_shakeup), 14 (neilus) and 17 (nyleve / yukiya, unattached forum topic) take the 8th to 10th full subsections.
- Rank/title mismatches: ktr is private 7 (title "8th"), DarioAr private 10 (title "11th"); cause UNVERIFIED.
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-bengali-speech-recognition-solutions.md`. Writeups found: 30 (all covered).

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private WER | Public rank (WER) | Last sub / #subs | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|---|
| 1 | chimege | lhagiimn, tugstugi | 0.372 | 1 (0.312) | 2023-10-17 / 160 | discussion/447961 | Whisper-medium + 12k Bengali tokenizer, iterative WER<15% filtering, YouTube pseudo-labels, 4x MuRIL punctuation |
| 2 | qdv206 | qdv206 | 0.412 | 2 (0.328) | 2023-10-17 / 175 | discussion/447976 | IndicWav2Vec CTC, speech-type augmentation, concat, drop top-10% WER, 6-gram KenLM, IndicBERTv2 punctuation |
| 3 | Camphora | takuji, ludditep, yamashitamotokazu | 0.418 | 4 (0.345) | 2023-10-17 / 168 | discussion/447957 | IndicWav2Vec on valid-split-cleaned data, 5-gram, gated Demucs, XLM-R punctuation |
| 4 | hanx | hanx2smile | 0.422 | 6 (0.351) | 2023-10-17 / 130 | discussion/447995 | xls-r-1b CTC 3 stages, composite segment/concat aug, best 70%, 6/7-gram |
| 5 | benedikt.d | benbla | 0.429 | 3 (0.344) | 2023-10-17 / 228 | discussion/448006 | MOS+WER cleaning, hidden-state concat ensemble + CTC |
| 6 | Jonatas Grosman | jonatasgrosman | 0.432 | 7 (0.353) | 2023-10-17 / 96 | no writeup found | - |
| 7 | ktr | kcotton21 | 0.436 | 5 (0.351) | 2023-10-17 / 120 | discussion/448074 (titled 8th) | punctuation in CTC vocab, 45 GB 5-gram, KenLM-score sentence pick |
| 8 | Darragh & Dieter | darraghdog, christofhenkel | 0.439 | 8 (0.360) | 2023-10-17 / 69 | no writeup found | - |
| 9 | depressed engineer | hoanganhpham | 0.440 | 9 (0.365) | 2023-10-17 / 34 | no writeup found | - |
| 10 | DarioAr | themadrambito | 0.449 | 14 (0.380) | 2023-10-17 / 89 | discussion/448126 (titled 11th) | single Whisper-medium, metadata rule, paired audio, long-form decode |
| 11 | DT_shakeup | rkxuan, xujunhao123, xixihhh, renyiwei, tjl2333 | 0.449 | 10 (0.372) | 2023-10-17 / 102 | discussion/447986 | wav2vec2 on filtered CV + OpenSLR37, OSCAR LM, ARPA over BIN |
| 12 | Gegenpressing | nikhilmishradev, benihime91 | 0.450 | 13 (0.379) | 2023-10-17 / 46 | no writeup found | - |
| 13 | [Deleted] | - | 0.456 | 11 (0.372) | 2023-10-14 / 197 | no writeup found | - |
| 14 | neilus | neilus | 0.458 | 15 (0.380) | 2023-10-17 / 89 | discussion/447965 | IndicWav2Vec easy/hard metadata subsets, beam 1500, xashru punctuation |
| 15 | AgaUgu | slava715 | 0.468 | 21 (0.396) | 2023-10-17 / 144 | no writeup found | - |
| 16 | Thananchai Kongthaworn | thcktw | 0.469 | 12 (0.374) | 2023-10-17 / 178 | no writeup found | - |
| 17 | yukiya | nyleve | 0.470 | 16 (0.385) | 2023-10-17 / 221 | discussion/448579 (unattached) | 6-stage WER/MOS curriculum |
| 18 | [Rist] KKO | confirm, onodera, nomorevotch | 0.472 | 19 (0.395) | 2023-10-17 / 114 | no writeup found | - |
| 19 | pandaup | pandaup | 0.473 | 25 (0.403) | 2023-10-17 / 41 | no writeup found | - |
| 20 | Bengal Tigers | dhakshiin1601, snnclsr, emirkocak | 0.474 | 20 (0.396) | 2023-10-11 / 137 | discussion/448066 | external-first then drop WER>0.5 comp samples |

All 30 writeups at any rank: see bank table "All published writeups (30 writeups found)".
