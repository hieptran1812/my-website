# TensorFlow Speech Recognition Challenge: top-20 + all-writeup enumeration

- Slug: `tensorflow-speech-recognition-challenge` (competition id 7634, forum id 10503)
- Existing deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part1.md`, H2 `## tensorflow-speech-recognition-challenge` (facts, top 10, 14 writeups, decision logs, per-writeup technique blocks). This file does not repeat that detail.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08: 1,314 rows on the private board (bank Facts says 1,313 teams from GetCompetition).
- No data leak is documented for this competition (bank §Open question settled). Stories: train vs LB domain shift, test pseudo-labelling, synthetic test padding, Heng's "good bug", Eureka! removed from 4th.
- Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-tensorflow-speech-commands-solutions.md`

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private | Public rank (score) | Last sub / #subs | Writeup |
|---|---|---|---|---|---|---|
| 1 | Heng-Ryan-See * good bug? * | hengck23, ryansun, seesee | 0.91060 | 4 (0.90296) | 2018-01-16 / 276 | discussion/47728 + 46945 + 45682 |
| 2 | Thomas O'Malley | omalleyt | 0.91048 | 1 (0.90789) | 2018-01-16 / 119 | discussion/47715 |
| 3 | Little Boat | xiaozhouwang | 0.91013 | 3 (0.90515) | 2018-01-15 / 126 | discussion/47722 + GitHub |
| 4 | high five | titericz, gamers5a, pavelost, dmytropoplavskiy, heyt0ny | 0.90931 | 2 (0.90625) | 2018-01-16 / 195 | discussion/47674 |
| 5 | 은주니(ttagu99) & sjv | seanjv, ttagu99 | 0.90896 | 10 (0.90049) | 2018-01-16 / 206 | code only (github ttagu99/speech_recognition) + comment in 47618 |
| 6 | S4 | gte620v, felixkreuk, sasrdw, bobutis, olixyz, adiyoss, rthompson77 | 0.90825 | 7 (0.90104) | 2018-01-16 / 170 | no writeup (comment in 47660 only) |
| 7 | GREAT@SHU | jihaoliu, jasonzhang156, bicbrv, zacharyjen | 0.90790 | 5 (0.90241) | 2018-01-16 / 183 | discussion/47730 |
| 8 | VAZ | zfturbo, mifril, twoleggedeye, shvetsiya, alexradionov | 0.90649 | 11 (0.89994) | 2018-01-16 / 270 | no writeup found |
| 9 | Gold Gazua | jandjenter, ildoonet | 0.90637 | 8 (0.90076) | 2018-01-16 / 174 | discussion/47618 |
| 10 | but | tugstugi, xuyuan | 0.90532 | 6 (0.90241) | 2018-01-16 / 123 | discussion/48546 + 47660 + GitHub |
| 11 | Oleksandr Vorobiov | oleksandrvorobiov | 0.90485 | 17 (0.89857) | 2018-01-16 / 60 | no writeup found |
| 12 | cthom055 | cthom055 | 0.90485 | 12 (0.89967) | 2018-01-16 / 30 | no writeup found |
| 13 | SHU DLSP | delphi | 0.90485 | 21 (0.89775) | 2018-01-16 / 108 | no writeup found |
| 14 | B76120 | astromid | 0.90438 | 22 (0.89775) | 2018-01-16 / 54 | no writeup found |
| 15 | psyduck | ericw385 | 0.90414 | 20 (0.89802) | 2018-01-16 / 15 | no writeup found |
| 16 | stephan delphin | lucklady | 0.90355 | 33 (0.89501) | 2018-01-16 / 33 | no writeup found |
| 17 | amaia | aamaia | 0.90332 | 24 (0.89747) | 2018-01-16 / 49 | no writeup found |
| 18 | Lefteris Fanioudakis | left13 | 0.90332 | 9 (0.90049) | 2018-01-16 / 178 | no writeup found |
| 19 | Eric Chen | digitalsoul | 0.90332 | 26 (0.89720) | 2018-01-16 / 67 | no writeup found |
| 20 | Stas Sl | stassl | 0.90308 | 15 (0.89912) | 2018-01-16 / 151 | no writeup found |

## Writeups beyond the top 20 (all covered in the post)

| Rank | Team | Writeup |
|---|---|---|
| 21 | CMSoft-PratiCanto | discussion/64373 + arXiv 1808.08929 |
| 64 | AInstein | discussion/47687 |
| 94 | RossWightman | discussion/47841 |
| 166 | Andres Torrubia | discussion/47827 |
| 193 | Bai Li | discussion/47633 |
| 247 | huschen | discussion/56074 + GitHub |

Total: 14 writeups (13 text writeups + rank 5 code-only), all covered. Post full subsections: ranks 1, 2, 3, 4, 5, 7, 9, 10, plus 21 and 64 to fill ten (ranks 6 and 8 have no writeup).
