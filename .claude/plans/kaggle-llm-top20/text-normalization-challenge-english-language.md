# Text Normalization Challenge, English Language (2017): top-20 enumeration

- Slug: `text-normalization-challenge-english-language` (competition id 7042)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## text-normalization-challenge-english-language` (facts, leak, all writeups, decision logs). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08 (matches the bank's top 10). Public board was about 1% of the stage-2 test (alijs). 260 teams.
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions.md` (EN + RU in one post).

## Top-20 table

| Priv rank | Team | Private acc | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|
| 1 | sergey.kozub | 0.99822 | 1 | discussion/43963 comments #247080, #247209 | token-only class classifier + context-aware 2nd layer + per-class formatter |
| 2 | x0x0w1 | 0.99805 | 2 | no writeup found | - |
| 3 | Yibing | 0.99786 | 5 | no writeup found | - |
| 4 | alijs | 0.99776 | 3 | writeups/alijs-4th-place-solution | context statistics with confidence, regex, LightGBM for ambiguous cases |
| 5 | flowlight | 0.99769 | 7 | no writeup found | - |
| 6 | toshif | 0.99753 | 8 | no writeup found | - |
| 7 | Lesha u. Zubr | 0.99749 | 4 | English not described (Russian repo only) | - |
| 8 | Chetan Bhat | 0.99746 | 6 | no writeup found | - |
| 9 | Shujian Liu team | 0.99739 | 10 | no writeup found | - |
| 10 | Tomohiko Itano | 0.99724 | 9 | no writeup found | - |
| 11 | Dmitry Kulagin | 0.99669 | 11 | no writeup found | - |
| 12 | Qi Zhang | 0.99488 | 12 | no writeup found (Tom Aarsen README claims 12th, UNVERIFIED) | - |
| 13 | liuyihe | 0.99378 | 20 | no writeup found | - |
| 14 | The Beers | 0.99370 | 14 | comment in discussion/43901 (Yair Beer) | CNN class classifier + per-class parser + hand postfix |
| 15 | cer_ml | 0.99370 | 16 | no writeup found | - |
| 16 | Dmitry Labutsky | 0.99361 | 21 | no writeup found | - |
| 17 | KazAnova | 0.99357 | 15 | no writeup found | - |
| 18 | Oleg Romanovskyi | 0.99330 | 19 | no writeup found | - |
| 19 | robertkag | 0.99327 | 13 | writeups/robertkag-19th-place-solution | ~40 transformation classes, LSTM enc-dec with attention, output masking |
| 20 | Ben Lai | 0.99326 | 17 | no writeup found | - |

Beyond top 20: rank 21 InfiniteWing (XGBoost classes + per-class normalisers), rank 50 SVJ24/DataGeek (regex routing + char BiLSTM seq2seq).
