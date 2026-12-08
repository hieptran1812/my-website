# Brain-to-text '25: top-20 writeup enumeration

- Slug: `brain-to-text-25` (competition id 106809, forum id 8284452)
- Deep coverage: `.claude/plans/kaggle-audio-writeup-bank-part3b.md`, H2 `## Brain-to-text '25`. Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-brain-to-text-25-solutions.md`.
- Leaderboard pulled from `competitions.LeaderboardService/GetLeaderboard` on 2026-12-08. 466 private rows = 463 ranked teams + 3 unranked host benchmarks (Stanford-NPTL causal RNN Ensemble + 5gram 0.03892 private / 0.03090 public; Stanford-NPTL causal RNN TTA-Ensemble + 5gram 0.04817 / 0.04424; UCD-NPL causal RNN + 5gram 0.06999 / 0.06696). Public = 1/3 of 1,450 test sentences.
- Writeups found: 4 (BIT paper arXiv 2511.21740; DataMogger Kaggle writeup 665412; Tether press release; Skala writeup 665515). Only two teams on the whole LB have a `solutionWriteUpUrl` (DataMogger rank 7, Skala rank 356).

## Top-20 table

| Priv rank | Team | Members (Kaggle usernames) | Private WER | Public rank (WER) | Last sub / #subs | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|---|
| 1 | Infera-Neuro | engenious, siavrez, zahrajahanshiri | 0.01537 | 1 (0.01363) | 2026-01-01 / 95 | no public writeup | not public |
| 2 | EPFL-INL | mahsa1, jinhanliu, brain2text25 | 0.01663 | 2 (0.01393) | 2026-01-01 / 64 | no public writeup | not public |
| 3 | BIT | braintotext | 0.01773 | 6 (0.01757) | 2025-12-31 / 31 | paper https://arxiv.org/abs/2511.21740 | pretrained transformer + phoneme CTC + 5-gram/OPT, 29 seeds merged by fine-tuned GPT-4 |
| 4 | Tether Evo Engineers | moeinkhajehnejad | 0.01867 | 4 (0.01666) | 2026-01-01 / 35 | press release only (no method) | not public |
| 5 | Tether Evo | tommasoboccato, gladyon | 0.01930 | 5 (0.01727) | 2025-12-31 / 175 | press release only (no method) | not public |
| 6 | meandhow | meandhow | 0.02244 | 7 (0.02181) | 2025-12-22 / 35 | no public writeup | not public |
| 7 | DataMogger | heyyousum, rayanrahmanx, belle9999, kylechhui, anticlanker | 0.02997 | 3 (0.01636) | 2026-01-01 / 130 | https://www.kaggle.com/competitions/brain-to-text-25/writeups/7th-place-solution-mamba-gru-kenlm-with-cod | SoftWindow Bi-Mamba + GRU, 4-gram KenLM in 19 GB, gated Mistral-7B rescoring, TTA |
| 8 | first-token-45 | firsttoken45 | 0.03091 | 13 (0.03393) | 2025-11-14 / 3 | no public writeup | not public |
| 9 | sean sfn | sean779 | 0.03138 | 12 (0.03393) | 2025-11-14 / 3 | no public writeup | not public |
| 10 | Kord | m10815063, okordo, wendyhuww, m11115088, chaoyuyuchen | 0.03609 | 8 (0.02575) | 2025-12-16 / 211 | no public writeup | not public |
| 11 | yiheng wang66 | kexu25, yihengwang66, felixxu98 | 0.03939 | 14 (0.03575) | 2025-12-02 / 44 | no public writeup | not public |
| 12 | Dion Chen 9898 | dionchen9898 | 0.04284 | 10 (0.02939) | 2025-11-28 / 18 | no public writeup | not public |
| 13 | joker81109 | joker81109 | 0.04425 | 11 (0.03303) | 2025-11-01 / 13 | no public writeup | not public |
| 14 | Quantizr | quantizr | 0.04441 | 16 (0.04242) | 2025-12-30 / 3 | no public writeup | not public |
| 15 | harry+river | harrymallinson, riverjiang | 0.04472 | 17 (0.04303) | 2025-12-05 / 6 | no public writeup | not public |
| 16 | random-bci-girl | randombcigirl | 0.04629 | 20 (0.04727) | 2025-11-17 / 6 | no public writeup | not public |
| 17 | no5gramQQ | franklee1015, testkagglec8763, felixhuanglababa | 0.04959 | 18 (0.04424) | 2025-12-11 / 15 | no public writeup | not public |
| 18 | Suhas Dara | suhasdarapurdue | 0.05006 | 19 (0.04696) | 2026-01-01 / 5 | no public writeup | not public |
| 19 | Mr Latent | (not pulled) | 0.05069 | not pulled | not pulled | no public writeup | not public |
| 20 | Infera Engineers | (not pulled) | 0.05398 | not pulled | not pulled | no public writeup | not public |

Other writeups below the top 20: rank 356 Skala Hamasaed Fatah, https://www.kaggle.com/competitions/brain-to-text-25/writeups/transformer-based-decoding-with-1d-upsampling (4-layer transformer + ConvTranspose1d + character CTC, private 0.99984).
Public rank 9 was a since-deleted team (public 0.02939, private rank 38, 0.07124).
