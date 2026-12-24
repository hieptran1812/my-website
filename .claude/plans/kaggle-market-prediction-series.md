# Learn from Kaggle: Market-Prediction Competitions (series plan)

Status: **RESEARCHED 2026-11-03, PLANNED, awaiting user approval.** Folder: `content/blog/machine-learning/learn-from-kaggle/`
(holds the sibling LLM + game-agent series). Sibling plan: `kaggle-game-agents-series.md`.

## Sources (read this first)

- **Writeup banks** (verified, ~29.5k words). Grep the competition's H2, never read a whole part:
  - `kaggle-market-writeup-bank-part1.md`: Algorithmic Trading, Bond Trade Price, BattleFin, Winton, Two Sigma FM, Two Sigma News
  - `kaggle-market-writeup-bank-part2.md`: Jane Street 2020, Jane Street 2024, Ubiquant
  - `kaggle-market-writeup-bank-part3.md`: Optiver Realized Vol, Optiver Trading at the Close, JPX Tokyo
  - `kaggle-market-writeup-bank-part4.md`: G-Research Crypto, DRW Crypto, Mitsui Commodity, Hull Tactical
- **Raw corpus**: `kaggle-market-raw/<slug>/` (meta.json = final private LB top 20 + writeup URLs; pages.md = rules/metric;
  `rankNN__*.md` = leaderboard-linked writeups; `topic-*` = forum threads). Brief + one known (repaired) header defect: `kaggle-market-raw/_BRIEF.md`.
- Built from Kaggle's internal JSON API (`.claude/scripts/kaggle-api.sh`; methods `GetCompetition`, `ListPages`,
  `GetLeaderboard`, `GetTopicListByForumId` with `sortBy:"TOP"` + `page`, `GetForumTopicById` with `includeComments:true`
  (false returns no body), `discussions.WriteUpsService/GetWriteUpBySlug {slug, competitionName}` (old writeups have HTML `content`, not `rawMarkdown`)).
  Kaggle 429s under parallel calls: fetch sequentially with backoff.

## Discovery: the full list (16 featured/research comps + 1 community)

| # | Competition (slug) | Ran | Teams | Metric | Winner (method if known) | Writeups banked |
|---|---|---|---|---|---|---|
| 1 | Algorithmic Trading Challenge (`AlgorithmicTradingChallenge`) | 2011-11 → 2012-01 | 111 | RMSE | Ildefons Magrans: RF sub-models per post-shock interval (IEICE paper) | 1 |
| 2 | Benchmark Bond Trade Price (`benchmark-bond-trade-price-challenge`) | 2012-01 → 04 | 263 | WMAE | upbeat: unknown | 1 (3rd) |
| 3 | BattleFin Big Data Combine (`battlefin-s-big-data-combine-forecasting-challenge`) | 2013-08 → 10 | 424 | MAE | BreakfastPirate: unknown | 1 + fragments |
| 4 | Winton Stock Market Challenge (`the-winton-stock-market-challenge`) | 2015-10 → 2016-01 | 829 | WMAE | unknown; rank 2 changed only 74 values, rest zero | 4 top-20 + 7 |
| 5 | Two Sigma Financial Modeling (`two-sigma-financial-modeling`) | 2016-12 → 2017-03 | 2,063 | R | Dr. Knope: unknown; rank 2 ExtraTrees+Ridge | 4 + 2 |
| 6 | Two Sigma: News → Stock Movements (`two-sigma-financial-news`) | 2018-09 → 2019-08 | 2,927 | Sharpe-like | unknown; rank 2 market-only ANN, Sharpe-surrogate loss, news dropped | 2 |
| 7 | Jane Street Market Prediction (`jane-street-market-prediction`) | 2020-11 → 2021-08 | 4,245 | utility | supervised AE + MLP in purged CV, + XGB | 8 |
| 8 | Optiver Realized Volatility (`optiver-realized-volatility-prediction`) | 2021-06 → 2022-01 | 3,852 | RMSPE | nyanp: price recovery from tick size, t-SNE time_id ordering, NN features → LGBM/CNN/MLP | 11 |
| 9 | G-Research Crypto (`g-research-crypto-forecasting`) | 2021-11 → 2022-05 | 1,946 | weighted corr | Meme Lord Capital: "LightGBM + FE" (host blog only) | 7 |
| 10 | Ubiquant Market Prediction (`ubiquant-market-prediction`) | 2022-01 → 07 | 2,893 | mean Pearson | LGBM + TabNet, 100 per-time_id mean features | 7 + 3 |
| 11 | JPX Tokyo Stock Exchange (`jpx-tokyo-stock-exchange-prediction`) | 2022-04 → 10 | 2,033 | Sharpe of rank spread | LinearRegression on raw OHLCV, won via a row-order bug | 9 (host GitHub) |
| 12 | Optiver Trading at the Close (`optiver-trading-at-the-close`) | 2023-09 → 2024-03 | 4,436 | MAE | hyd: CatBoost+GRU+Transformer, online retrain every 12 days | 17 |
| 13 | Jane Street Real-Time (`jane-street-real-time-market-data-forecasting`) | 2024-10 → 2025-07 | 3,757 | zero-mean R² | unknown (top 5 silent); rank 8 day-sequence GRU + daily update | 7 |
| 14 | DRW Crypto (`drw-crypto-market-prediction`) | 2025-05 → 07 | 1,091 | Pearson | cluster medoids + SHAP + AE features → MLP (MSE+Pearson loss) | 7 |
| 15 | Mitsui Commodity (`mitsui-commodity-prediction-challenge`) | 2025-07 → 2026-01 | 1,711 | Sharpe of rank corr | unknown; constant prediction scored 0.387 vs 0.638 | 11 |
| 16 | Hull Tactical (`hull-tactical-market-prediction`) | 2025-09 → 2026-06 | 3,677 | vol-penalised Sharpe | unknown; rank 4 = no-ML reversal + vol targeting | 5 |
| (17) | Hedge fund TS forecasting (`ts-forecasting`, community) | 2026-01 → 04 | 982 | skill score | no writeups; optional, skip | 0 |

## Themes the research surfaced (series thesis candidates)

1. **The winners mostly don't tell.** Top-1 method is unknown or host-summary-only for 9 of 16. The series must separate
   "how it was won (verified)" from "best public solution" in every post.
2. **Reverse engineering the anonymisation is the real edge.** Optiver RV (tick-size price recovery + time_id ordering),
   Winton Feature 7, Ubiquant per-time_id features, Jane Street feature structure.
3. **Shake-up is the norm; CV is the skill.** Purged/walk-forward CV (Jane Street 2020, Two Sigma FM), leaked public LB
   (G-Research), live forecasting phases (JPX, Jane Street 2024, Mitsui, Hull), JPX's bug-driven winner.
4. **Losses that match the metric.** Pearson/Sharpe surrogate losses (DRW, Two Sigma News, Mitsui 15th).
5. **Online learning in the live phase.** Optiver TaC retrain every 12 days, Jane Street 2024 daily update.
6. **Simple beats fancy surprisingly often.** Hull 4th (no ML), Mitsui constant baseline, Winton zeros, JPX linear.
7. **Repeat winners**: hyd (Optiver TaC 1st, Ubiquant 3rd, JS2024 5th), cmanning, shorturl.at/LKhAD team.

## Proposed series (21 posts, awaiting approval)

Competition posts (13), oldest first:
1. `kaggle-early-market-competitions-2011-2016`: Algo Trading, Bond, BattleFin, Winton in one post (thin sources)
2. `kaggle-two-sigma-financial-modeling-solutions`
3. `kaggle-two-sigma-news-stock-movements-solutions`
4. `kaggle-jane-street-market-prediction-solutions`
5. `kaggle-optiver-realized-volatility-solutions`
6. `kaggle-g-research-crypto-forecasting-solutions`
7. `kaggle-ubiquant-market-prediction-solutions`
8. `kaggle-jpx-tokyo-stock-exchange-solutions`
9. `kaggle-optiver-trading-at-the-close-solutions`
10. `kaggle-jane-street-real-time-forecasting-solutions`
11. `kaggle-drw-crypto-market-prediction-solutions`
12. `kaggle-mitsui-commodity-prediction-solutions`
13. `kaggle-hull-tactical-market-prediction-solutions`

Cross-cutting technique posts (7):
14. `kaggle-market-competitions-how-they-work`: time-series API, forecasting phase, metric zoo (opener)
15. `kaggle-market-cv-and-the-shake-up`: purged/walk-forward CV, public-LB leakage, live-phase luck
16. `kaggle-market-reverse-engineering-anonymised-data`: tick size, time ordering, feature-meaning leaks
17. `kaggle-market-metric-shaped-losses`: Pearson, Sharpe, utility surrogates
18. `kaggle-market-online-learning-in-the-live-phase`
19. `kaggle-market-gbdt-vs-neural-nets`: what each won and why
20. `kaggle-market-from-forecast-to-position`: decision layer (Jane Street action, Hull allocation)

Capstone:
21. `kaggle-market-prediction-playbook`: the playbook + what does NOT transfer from Kaggle to a real desk

Waves (~6): W1 = 14, 4, 5, 9, 8, 7 · W2 = 1, 2, 3, 6, 10, 11 · W3 = 12, 13, 15, 16, 17, 18 · W4 = 19, 20, 21.

## Drafting rules
- Length: **Depth rule (user, 2026-12-05): every Learn-from-Kaggle post must be detailed and cover the techniques completely.** Competition and technique posts run **4,000 to 5,000 prose words** (`WORD_MIN=4000 WORD_MAX=5000`); orientation and capstone posts 3,000 to 4,000. Technique completeness: read the writeups of the **top 10** (bank first, then the threads/URLs it cites via `.claude/scripts/kaggle-api.sh`), and give every distinct technique a top-10 team used its own explanation (what it is, why it helped in this game/data, how the team implemented it, what it bought on the leaderboard if reported). Add a **technique matrix figure** (teams as columns, techniques as rows, filled/empty/? cells, "N of M teams with writeups") and a "What did not work" section aggregated across writeups. Teams without writeups stay "no writeup"; no invented methods. **Figures must be intuitive (user, 2026-12-05):** each figure shows the idea, not a list of words: a redrawn board/state, a worked example with real numbers, a before/after, a chart of a real result; a reader should get the point from the picture plus caption in 10 seconds. Box-and-arrow flows max 2 per post; no figure whose boxes only restate the prose; every figure gets a caption that says what to look at. **References complete (user, 2026-12-05):** every scorecard row links its writeup (or says "no writeup"); every repo, paper, notebook and discussion thread used is linked inline at the claim it supports; the post ends with a `## References` section listing all of them (writeups by rank, code repos, papers for the techniques, competition overview/rules page). No bare claims about a team's method without a link. **Every writeup mentioned (user, 2026-12-05):** enumerate ALL published solution writeups of the competition at any rank (Kaggle writeups tab + forum topics with solution/place in the title, via `.claude/scripts/kaggle-api.sh`), not only the top 10/20. Top 10 get full analysis subsections; every other writeup still gets at least one sentence naming its key idea, grouped by approach, plus its link in References. State the count ("N writeups found, all covered").
- **Honesty gate**: bank items tagged UNVERIFIED are never upgraded to fact; a team's reported scores stay "(writeup)".
  Never name a top-1 method the bank marks unknown.
- No em dashes (house rule). Figures pictorial (order book, CV fold timelines, feature pipelines), no Kaggle screenshots.
- Check `ls content/blog/machine-learning/learn-from-kaggle/` before drafting a slug (none of these exist as of 2026-11-03).

**One figure per technique and per top-10 writeup (user, 2026-12-05):** every top-10 solution subsection carries at least one figure that pictures THAT solution's key mechanism (its board/state, its pipeline as what happens to one example, its numbers), and every distinct technique explained gets its own illustration (may be shared with the solution figure when it is the same idea). Long-tail writeups need no figure. Expect 10 to 15 figures per competition post; all through ONE figure-author dispatch (it may batch), all intuitive (10-second test), box-flows still max 2.

## Progress and bank corrections (2026-12-24)
- Wave 1 shipped (items 14, 4, 5, 9, 8, 7). Next: W2 = 1, 2, 3, 6, 10, 11 (brief `kaggle-market-agent-brief.md`; widen its allowed cross-link list).
- JPX: host code shows ranks 4 and 9 trade short-term reversal, not momentum; rank 6 uses a single yen-difference feature.
- Jane Street 2020: bank ranks were interim. Final: Fornia 23, hedwig100 44, Arun 119, Farrell 1174, Erik 2267.
- Wave 2 shipped 68381e8b (items 1, 2, 3, 6, 10, 11). Next: W3 = 12, 13, 15, 16, 17, 18 (items 12/13 refer to mitsui/hull; check `ls` for slugs first; extend the brief's cross-link list).
- Image manifest: webp-only figures need entries or lazy images collapse. After each wave run scripts/reconcileBlogImageManifest.ts and keep only the wave's entries (the repo has a ~5.9k-entry backlog).
- Bank corrections from W2 (banks not edited): BattleFin winner BreakfastPirate posted method + R code; Winton Feature_7 host-confirmed date id, rank 2 changed 74 of ~7.44M values. Two Sigma FM ranks 9/15/18 have code. Two Sigma News gravity = 173rd; 4th place disqualified. JS real-time rank 2 public (talk + slides); several bank ranks were public ones; 2,781 final teams. G-Research rank 23 writeup missed; rank 7 = axial transformer. DRW rank 4 has a public notebook.
- Wave 3 shipped f8aff942 (posts 12, 13, 15, 16, 17, 18). Next: W4 = 19, 20, 21.
- To check in the shipped Optiver RV post: "443 trading days, ~8.65 windows/day" (W3 agent counts ~314 days, ~12.2); t-SNE credit to Stas Sl's notebook (it uses spectral embedding).
- W3 bank corrections: Mitsui rank 7 has a writeup, rank 8 used 557 columns, 1,126 final teams; Hull final board 3,293 teams, 18 writeups vs 5 in bank.
- Wave 4 shipped a84a373b (posts 19, 20, 21). SERIES COMPLETE 21/21.
