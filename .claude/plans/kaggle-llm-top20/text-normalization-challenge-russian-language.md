# Text Normalization Challenge, Russian Language (2017): top-20 enumeration

- Slug: `text-normalization-challenge-russian-language` (competition id 7043)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## text-normalization-challenge-russian-language`. This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08 (matches the bank's top 10). 162 teams.
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-text-normalization-challenge-solutions.md` (EN + RU in one post).

## Top-20 table

| Priv rank | Team | Private acc | Public rank | Writeup | Approach (one line) |
|---|---|---|---|---|---|
| 1 | Lesha u. Zubr | 0.99464 | 1 | github.com/amokeev/ru_norm_kaggle | OpenNMT sentence-level seq2seq + post-processing dictionary (train + external) |
| 2 | Dmitriy Umerenkov | 0.99282 | 4 | writeups/dmitriy-umerenkov-2nd-place-solution-fully-convolu | fairseq ConvS2S, 20K BPE no digits, ~5M examples from public corpus |
| 3 | Pavel Pleskov | 0.99269 | 5 | writeups/pavel-pleskov-3rd-place-rule-based-system | 5-word context lookup + rules + num2words + 40+ transliteration rules |
| 4 | sergey.kozub | 0.99240 | 8 | no Russian writeup | - |
| 5 | Dmitry Labutsky | 0.99212 | 7 | no writeup found | - |
| 6 | AInstein | 0.99212 | 3 | writeups/ainstein-6th-place-solution-differentiable-neural- | XGBoost change gate + DNC seq2seq |
| 7 | yuriorlov | 0.99170 | 6 | no writeup found | - |
| 8 | thousandvoices | 0.99082 | 2 | no writeup found | - |
| 9 | arccosmos | 0.99029 | 9 | no writeup found | - |
| 10 | vecxoz | 0.99012 | 10 | no writeup found | - |
| 11 | ZFTurbo | 0.98961 | 14 | public statistical baseline kernel (used by 3rd) | - |
| 12 | Yuriy Nazarov | 0.98955 | 12 | no writeup found | - |
| 13 | DanTimbrell | 0.98951 | 15 | comment in discussion/43912 (bank: Daaaaaan) | rules only, no ML |
| 14 | toshif | 0.98951 | 11 | no writeup found | - |
| 15 | 5hun | 0.98832 | 16 | no writeup found | - |
| 16 | Andre Cruz | 0.98831 | 13 | no writeup found | - |
| 17 | Ksenia | 0.98669 | 17 | discussion/43912 | XGBoost classes + TRANS class + per-class trigram seq2seq RNNs |
| 18 | Vladimir Boichenko | 0.98636 | 18 | no writeup found | - |
| 19 | Mathurin Ache | 0.98631 | 22 | no writeup found | - |
| 20 | MKKK-WeOnlySpeakChinese | 0.98590 | 25 | writeups/mkkk-weonlyspeakchinese-n-gram-works-even-for-non- | 1-gram to 5-gram lookup on train + external data |
