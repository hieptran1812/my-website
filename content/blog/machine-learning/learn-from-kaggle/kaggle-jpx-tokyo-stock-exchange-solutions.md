---
title: "Kaggle JPX Tokyo: the top 10, two code bugs that won, and a leaderboard made of noise"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A code-level reading of every published solution to the JPX Tokyo Stock Exchange Prediction competition: what each top-10 team actually ran, why the first and second place scripts do not compute what their authors described, and how to tell a ranking signal from three months of luck."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "quantitative-finance", "lightgbm", "sharpe-ratio", "cross-sectional-ranking", "data-leakage", "backtesting"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 37
---

> **TL;DR.** JPX Tokyo Stock Exchange Prediction (April to October 2022, 2,033 teams) asked for a daily ranking of about 2,000 Japanese stocks, scored as the Sharpe ratio of a long-top-200, short-bottom-200 portfolio on three months of data that did not exist at submission time. The winner fitted a plain linear regression to unadjusted prices and scored 0.381. Second place ran LightGBM on "one month returns" that were in fact price ratios between different companies. Two of the top ten used no model at all. A late-submission audit turns the first and second place scores negative (−0.085 and −0.214) after fixing the code. My own arithmetic below shows that 2,033 random rankings would, as independent entries, be expected to produce a best score above the winner's. **The lesson:** read the noise floor before you read the leaderboard.

![A ranked list of 2,000 Japanese stocks with the top 200 bought, the bottom 200 sold short and the middle 1,600 ignored, weights falling from 2 to 1](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-1.webp)

The picture above is the whole game. You do not predict a price. You sort the market, and only the two ends of your list are ever scored. Everything in this post follows from that shape, plus one more fact: the scoring window was short. If you want the general mechanics of these competitions first, start with [how market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work).

This post is also a warning about reading Kaggle solutions. The host published the code of all ten prize winners, so for once we can compare what teams *said* they did with what their scripts *do*. They differ more often than you would expect.

## The game in plain words

Every evening you receive the day's data for around 2,000 Tokyo-listed stocks: open, high, low, close, volume, an adjustment factor for stock splits, an expected dividend field and a supervision flag. You answer with a rank for each stock, 0 for the one you like most, and every rank must be unique.

The host then pretends you bought the 200 best-ranked stocks at tomorrow's close and sold them at the close of the day after, and did the reverse (a short sale) for the 200 worst-ranked. The quantity you are paid for is called the *target*:

$$\text{Target}_{t} = \frac{C_{t+2} - C_{t+1}}{C_{t+1}}$$

Here $C_t$ is the adjusted closing price on day $t$. Note the gap. You see data through day $t$, but the return you are scored on starts one day later. Anything that only predicts the next few hours is useless.

![Timeline of days t, t+1 and t+2: features known at t, position opened at the t+1 close and closed at the t+2 close, with the ex-dividend day falling on t+2](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-2.webp)

The data was not anonymised, which is unusual. You knew which company was which. The bundle also held weekly investor-type trading volumes, quarterly financial reports, options data and a list of sector codes. Almost none of it shows up in the winning code.

### The metric, with numbers

Each day the host computes one number, the *spread return*. The 200 longs are weighted linearly from 2 (your top pick) down to 1, the 200 shorts likewise, and each side is divided by the mean weight of 1.5:

$$S_d = \frac{\sum_{i=1}^{200} w_i \, r_{(i)} - \sum_{i=1}^{200} w_i \, r_{(N+1-i)}}{1.5}$$

where $r_{(i)}$ is the target of the stock you ranked $i$-th and $w_i$ falls linearly from 2 to 1. The score is the mean of $S_d$ over all scoring days divided by its standard deviation. That ratio is a Sharpe ratio: average gain per unit of day-to-day wobble.

Because each side's normalised weights add up to 200, a spread is about 200 times the average return gap between your longs and your shorts. Here is the arithmetic, run rather than asserted:

```python
import numpy as np
W = np.linspace(2, 1, 200)
def spread(ret_in_rank_order):
    long  = (ret_in_rank_order[:200] * W).sum() / W.mean()
    short = (ret_in_rank_order[::-1][:200] * W).sum() / W.mean()
    return long - short
r = np.zeros(2000); r[:200] = 0.001; r[-200:] = -0.001
print("longs +0.1%, shorts -0.1% -> spread", round(spread(r), 3))
s = np.array([0.5, -0.2, 0.4, 0.1, -0.3])
print("five days: mean %.3f std %.4f sharpe %.3f" % (s.mean(), s.std(ddof=1), s.mean()/s.std(ddof=1)))
```

```console
longs +0.1%, shorts -0.1% -> spread 0.4
five days: mean 0.100 std 0.3536 sharpe 0.283
```

So a day where your longs beat your shorts by 0.2 percentage points on average gives a spread of 0.4. Five days of spreads with mean 0.1 and standard deviation 0.354 score 0.283. The score does not grow if you take bigger positions, because scale cancels. It grows when the daily spread is positive *and steady*.

The [host's metric notebook](https://www.kaggle.com/code/smeitoma/jpx-competition-metric-definition) is the reference, and the second and ninth place code reproduce the same weighting.

### Why the public leaderboard meant nothing

The public leaderboard period was included in the training data the host handed out. Anyone could look up the true targets and submit a perfect ranking, and the host said to expect exactly that. The real score came from live data after the 5 July 2022 submission deadline, re-run six times over about three months, ending 7 October 2022.

![Data timeline: training files, a public leaderboard window already inside the data, the 5 July deadline, then six live updates to 7 October 2022](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-3.webp)

This is the cleanest design a market competition can have, since nobody can see the future. Its weakness is length. Three months is roughly 60 trading days, and a Sharpe ratio estimated from 60 days is very imprecise.

## The noise floor, before any solution

Suppose you rank the stocks at random. Your expected spread is zero, and your score is the sample Sharpe of pure noise, whose standard deviation is close to $1/\sqrt{T}$ over $T$ days. Before the scoring began, Carl McBride Ellis [simulated 50,000 random submissions](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/320323) and fitted a normal curve with mean 0 and standard deviation 0.13785. My own quick check agrees:

```python
rng = np.random.default_rng(0)
T, n = 60, 20000
x = rng.standard_normal((n, T))
sh = x.mean(1) / x.std(1, ddof=1)
print("random-rank Sharpe over %d days: std %.3f" % (T, sh.std()))
print("annualised 0.381 ->", round(0.381*np.sqrt(252), 2))
sig = 0.13785
for N in (2033, 4066):
    best = [ (rng.standard_normal(N)*sig).max() for _ in range(4000) ]
    print("best of %d independent random entries: median %.3f" % (N, np.median(best)))
    print("   share of worlds where the best beats 0.381: %.2f" % np.mean(np.array(best) > 0.381))
```

```console
random-rank Sharpe over 60 days: std 0.131
annualised 0.381 -> 6.05
best of 2033 independent random entries: median 0.467
   share of worlds where the best beats 0.381: 1.00
best of 4066 independent random entries: median 0.494
   share of worlds where the best beats 0.381: 1.00
```

Read the third line twice. If all 2,033 teams had submitted independent random rankings, the *typical* best score would have been about 0.47, above the winner's 0.381. Teams could pick two submissions, which pushes it higher still.

That is not proof that the winners were random. Real entries were heavily correlated (many forked the same notebook), which lowers the number of effectively independent tries and lowers the expected maximum. It does mean the leaderboard cannot, on its own, separate skill from luck. The winner's 0.381 annualises to a Sharpe of about 6, which would be extraordinary for a real daily strategy.

![Histogram of the random-ranking score distribution with standard deviation 0.138, the top-10 private scores from 0.280 to 0.381 marked in its right tail, and the corrected first and second place scores on the left](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-4.webp)

Keep this picture in mind. Every technique below gets an assessment, and most assessments carry the same caveat: a single three-month score cannot tell us whether the technique helped.

## Final leaderboard and what was published

I found **13 solutions** in total and all 13 are covered below: the ten prize winners (host repository, several also as forum writeups), one more forum writeup at 62nd place, and two public notebooks at 41st and 66th.

| Rank | Team | Private score | What the code is | Writeup |
| --- | --- | --- | --- | --- |
| 1 | kisa031 | 0.381 | Linear regression on raw daily prices | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/1st) |
| 2 | aa | 0.356 | LightGBM, 14 features, half the market neutralised | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/2nd) |
| 3 | xiaobenla | 0.352 | One decision tree on open, high, low, close | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/3rd) |
| 4 | ddm | 0.347 | No model: 1-day return rule plus dividend rule | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/ddm-4th-place-solution) |
| 5 | JonnydosSantos | 0.339 | LightGBM, 8 features, trained on the tails | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/5th) |
| 6 | Kento | 0.308 | LightGBM on one feature | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/6th) |
| 7 | BigStonks | 0.301 | One LightGBM per sector | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/bigstonks-8th-place-solution) |
| 8 | Doctor | 0.289 | LightGBM on returns, volatility, moving averages | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/doctor-10th-place-simple-features-lgbm) |
| 9 | RuleBased | 0.281 | No model: intraday return rule | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/9th) |
| 10 | Giulio Ravasio | 0.280 | Line extrapolation plus 10,000 random rankings a day | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/10th) |

Two forum titles say "8th" and "10th" because they were posted before the final reshuffle. The leaderboard places those teams 7th and 8th.

![Technique matrix: ten teams as columns, techniques such as raw price levels, return or momentum features, dividend use, stock or sector identity, target changes and time-series validation as rows](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-5.webp)

The matrix is mostly empty, and that is the finding. No two teams near the top share a recipe. Only three did anything that resembles careful time-series validation (5th, 7th and 8th), and they placed below the teams that did not.

## 1st place, kisa031: a linear regression that nearly cancels itself

The winning script is the [published notebook](https://www.kaggle.com/code/shokisakai/jpx-regression), mirrored in the [host repository](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/1st). The author writes that they have "no domain knowledge of stock trading", and the pipeline is short enough to state completely.

### The full pipeline

1. **Data.** Concatenate the main and the secondary (less liquid) price files, both training and supplemental. About 2,000 scored stocks plus the unscored ones, all rows in one frame.
2. **Cleaning.** Fill missing `ExpectedDividend` and `Target` with 0. Turn the supervision flag into 0 or 1. Forward-fill then back-fill missing open, high, low and close.
3. **Two derived columns.** `Daily_Range = Close - Open` and `Mean = int((High + Low) / 2)`.
4. **Standardise** open, high, low, close, volume, range and mean with a z-score (subtract the average, divide by the standard deviation).
5. **Model.** `sklearn.linear_model.LinearRegression` on 11 inputs: securities code, open, high, low, close, volume, adjustment factor, expected dividend, supervision flag, range and mean. Target is the raw return.
6. **Inference.** Each day, run the same featuring function on that day's rows only, predict, sort descending, rank 0 is the largest prediction.

Training takes under a minute (the writeup reports both 68.2 s and 45.5 s). There is no validation loop to speak of: the script fits on rows dated before April 2022 and prints an $R^2$ on later rows.

### What the coefficients say

The writeup publishes the fitted coefficients, and they are the most revealing object in the whole competition:

| Input | Coefficient |
| --- | --- |
| High (z-scored) | +2.280 |
| Low (z-scored) | +2.239 |
| Mean (z-scored) | −4.489 |
| Open | −0.0147 |
| Close | −0.0147 |
| Volume | −0.000049 |
| Securities code | −0.000000019 |

The author reads this as "high, low and mean are the important features". Look at the arithmetic instead. `Mean` is essentially the midpoint of high and low, so $+2.280 + 2.239 = 4.519$ sits almost exactly against $-4.489$. This is the classic signature of *collinearity*: three nearly identical inputs receive huge coefficients of opposite sign that cancel, and the prediction is whatever tiny residue survives.

I reproduced that with a synthetic trading day. The prices below are invented; only the coefficients are the winner's.

```python
import numpy as np
rng = np.random.default_rng(1)
n = 2000
close = np.exp(rng.normal(7.4, 1.0, n))                 # price level in yen
high  = close * (1 + np.abs(rng.normal(0, 0.012, n)))
low   = close * (1 - np.abs(rng.normal(0, 0.012, n)))
opn   = low + rng.random(n) * (high - low)
mean_ = ((high + low) / 2).astype(int)
z = lambda v: (v - v.mean()) / v.std()
parts = {"High": 2.280*z(high), "Low": 2.239*z(low), "Mean": -4.489*z(mean_),
         "Open": -0.01468*z(opn), "Close": -0.01469*z(close)}
pred = sum(parts.values())
print("size of one big term (std): %.3f" % parts["Mean"].std())
print("size of the whole sum (std): %.4f" % pred.std())
rank = lambda v: v.argsort().argsort()
for name, v in [("price level", close), ("relative range", (high-low)/close),
                ("close minus mid, relative", (close-(high+low)/2)/close),
                ("yen range", high-low)]:
    print("rank corr with %-26s %+.2f" % (name, np.corrcoef(rank(pred), rank(v))[0,1]))
```

```console
size of one big term (std): 4.489
size of the whole sum (std): 0.0007
rank corr with price level                +0.55
rank corr with relative range             +0.03
rank corr with close minus mid, relative  -0.08
rank corr with yen range                  +0.48
```

One term has a spread of 4.5 while the whole prediction has a spread of 0.0007, more than a thousand times smaller. In this synthetic day the surviving residue correlates mostly with the price level and the range measured in yen, which are properties of how a stock is quoted, not of what it will do. The exact correlations on real data will differ. The cancellation will not, because it is in the coefficients.

![Stacked bars showing two large positive terms from High and Low and one large negative term from Mean cancelling to a sliver one thousandth their size, and that sliver deciding the ranking](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-6.webp)

### The two defects

A [community audit](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/363838) by xxxxyyyy80008 found that copying the notebook gives a late score above second place (close to, though not exactly, the winner's), then changed one thing.

**Missing values leak between companies.** `ffill()` and `bfill()` run on the whole frame, not per stock. A stock with no price that day inherits the price of whichever company happens to sit in the row above. So features depend on row order. Sorting the frame by `Close` before featuring moved the late-submission score to **−0.085**.

**Training and inference standardise differently.** In training, the z-score uses the mean and standard deviation of every stock on every date. At inference it uses one day's cross-section. The same column means two different things to the same coefficients. Because the prediction is a tiny residue between large terms, a small shift in any one scale moves the residue a lot.

![Two rows of stocks: in training the gap in a halted stock is filled from a neighbouring company, and the z-score ruler changes from all-history in training to one day at inference](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-7.webp)

### Why it beat second place, and what to take from it

The margin is 0.381 against 0.356, a difference of 0.025, or about 0.18 of one noise standard deviation. There is no evidence in the files that anything about the model explains it. The writeup reports no ablation, no validation score and no failed experiments, so I will not supply any.

What did work, mechanically, is that the prediction is a smooth, low-amplitude function of the day's quoted prices. A ranking built that way changes little from day to day, so the portfolio holds a persistent tilt. Over one particular quarter that tilt earned money.

**Assessment.** The model is not a technique to copy. The gain is almost entirely explained by the period, and the construction is fragile in a way you can demonstrate by sorting a dataframe. The transferable part is the diagnosis: whenever a linear model reports coefficients of 2.28, 2.24 and −4.49 on three near-duplicate columns, your prediction is a rounding residue. Drop two of the columns, or add ridge regularisation (a penalty on coefficient size), and check that the ranking survives.

The winner also never adjusted prices for splits, although the data ships an `AdjustmentFactor` for that purpose. It enters the model only as a column with a coefficient near zero.

## 2nd place, aa: monthly returns between different companies

[The second place notebook](https://www.kaggle.com/code/uioiuioi/2nd-place-solution) is a LightGBM regression (gradient-boosted decision trees) on the raw target with 14 inputs: open, high, low, close, volume, then returns, volatilities and moving-average gaps over 20, 40 and 60 days. The writeup says LightGBMRanker and XGBoost did not improve cross-validation, that the gap to the 60-day moving average was the most important feature, and that cross-validation reached only about 0.25. There is one model and no ensemble.

The feature code is this:

```python
feats["return_1month"] = feats["Close"].pct_change(20)
feats["volatility_1month"] = np.log(feats["Close"]).diff().rolling(20).std()
feats["MA_gap_1month"] = feats["Close"] / feats["Close"].rolling(20).mean()
```

There is no `groupby`. The file is sorted by date and then by securities code, so 20 rows back is not 20 days back. It is another company on the same day.

```python
import pandas as pd
df = pd.DataFrame({"Date": ["d1"]*3 + ["d2"]*3, "Code": [1301, 1332, 1333]*2,
                   "Close": [3000.0, 500.0, 2400.0, 3030.0, 505.0, 2376.0]})
df["as_written"] = df["Close"].pct_change(1)                    # previous ROW
df["intended"]   = df.groupby("Code")["Close"].pct_change(1)    # previous DAY
print(df.round(3).to_string(index=False))
```

```console
Date  Code  Close  as_written  intended
  d1  1301 3000.0         NaN       NaN
  d1  1332  500.0      -0.833       NaN
  d1  1333 2400.0       3.800       NaN
  d2  1301 3030.0       0.262      0.01
  d2  1332  505.0      -0.833      0.01
  d2  1333 2376.0       3.705     -0.01
```

A stock that rose 1% is reported as falling 83%, because the row above it is a company with a price six times higher. The trees trained on that, and at inference the same function runs on one day's rows, so the "return" still compares neighbours in code order. The feature is consistent between training and inference, which is why it does something. It is a measure of a stock's price relative to its neighbours in the listing, not of its own history. Japanese codes are loosely grouped by industry, so my guess is that it acts as a crude within-group price comparison. The writeup does not discuss this.

![A six-row example sorted by date then code, where the previous row is a different company and gives minus 83 percent while the previous day gives plus 1 percent; the real script looks back twenty rows](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-8.webp)

The [audit](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/xxxxyyyy80008-about-the-2nd-place-solution) rebuilt the features per stock, [published the corrected notebook](https://www.kaggle.com/code/xxxxyyyy80008/dissecting-and-correcting-2nd-place-solution) and got **−0.214** on late submission.

### The part almost nobody mentions

The writeup says training used the "bottom 1,000 stocks" and validation the "top 1,000". In code, stocks are sorted by the range of their target (maximum minus minimum). The model trains on the 1,000 with the *smallest* range and early-stops on the other 1,000. Then, at inference, every one of the 1,000 training stocks has its prediction overwritten by the day's median.

A median prediction lands in the middle of the ranking, and the middle is never traded. So the submission only takes positions in the other half of the market (plus any newly listed names), the stocks with the widest target range. This single line decides what the portfolio can hold.

![Market split into a narrow-range half used for training and then pushed to the median rank, and a wide-range half that alone can reach the long and short ends](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-9.webp)

A commenter asked the author about the intuition behind the low-range split in the now-deleted [solution thread](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/361482); another noted that the post mentioned a ranker while the code uses a regressor.

**Assessment.** Two separate ideas are mixed here. The cross-company "return" is a bug that happened to pay over one quarter, and the audit shows the intended features would not have. Restricting the tradable universe is a real design decision with a real consequence: it concentrates the book in volatile names, which raises both the average spread and its variance. It is worth testing deliberately, with per-stock features, rather than inheriting by accident. Training on calm stocks and validating on volatile ones is a cross-sectional split, not a time split, so it says nothing about whether the signal survives into the future.

## 3rd place, xiaobenla: a tree whose depth was chosen in-sample

The [third place code](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/3rd) is a single `DecisionTreeRegressor` on four numbers: today's open, high, low and close, unadjusted, with no feature engineering at all. The writeup's own summary of what set it apart is "simple model". Training takes about two minutes and prediction 277 ms.

The one choice made by search is the maximum depth of the tree, tried from 3 to 39. The selection rule is the competition Sharpe on the supplemental price file. The problem is visible in the loading code: the training frame is the concatenation of the training file (from October 2021) *and that same supplemental file*. The tree is scored on rows it was fitted to.

For a decision tree this matters enormously. A deeper tree has more leaves and can memorise more individual rows, so an in-sample score will generally keep improving with depth. The procedure therefore tends to select a very deep tree. The writeup says features were selected by "the score on the Public" leaderboard, and the public period was the same data already inside training.

![A curve of in-sample score rising with tree depth while the score on unseen days stays flat around zero, with the chosen depth at the far right of the in-sample curve](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-10.webp)

What does a deep tree on raw price levels learn? Its splits are thresholds in yen. A leaf is something like "close between these two values and high between those two", and the prediction is the average target of the historical rows that fell in that box. On new dates a stock trading at a similar quote inherits that average. There is no notion of trend, sector or calendar.

The notebook also carries commented-out code for a more exotic idea: a per-day "adjuster" that reshapes predictions so the daily spread approaches a fixed value, borrowed from a public notebook showing [scores higher than perfect prediction](https://www.kaggle.com/code/ikeppyo/examples-of-higher-scores-than-perfect-predictions). It was not used in the submission.

**Assessment.** As validation practice this is the clearest failure in the top ten, and it finished third. There is no reason to expect the selected depth to generalise better than any other. The score of 0.352 sits 0.029 below the winner and 0.005 above fourth, gaps far smaller than one noise standard deviation. If you want something from it, take the reminder that selection on data inside the training set is not selection at all. The cheap fix is to hold out the last few months by date and choose depth there.

One more observation in the team's favour: the tree is robust to the pipeline failures that sank others. It needs no history, so there is nothing to get wrong about lags during the live period.

## 4th place, ddm: two rules and a deliberate hedge

The team of flaty, K-azu and hayato03 wrote [the most honest document in the competition](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/ddm-4th-place-solution) and opened it with "to be honest, this result is mostly luck". They built no model. Their two submissions were:

| Submission | 1-day return ordering | Dividend stocks | Private score |
| --- | --- | --- | --- |
| Model 1 | one direction | forced to the worst rank | −0.196 |
| Model 2 | the other direction | forced to the worst rank | +0.347 |

The writeup calls the second one "descending". The [published code](https://www.kaggle.com/code/flat831/4th-place-model) is unambiguous about what it does: it computes a split-adjusted close per stock, takes `pct_change(1)`, adds 100 to any stock with a positive expected dividend, sorts **ascending** and assigns rank 0 to the smallest value. Rank 0 is bought. So the winning submission **buys yesterday's biggest losers and shorts yesterday's biggest winners**. That is short-term *reversal* (the tendency of a sharp move to partly undo itself), not momentum.

### The dividend rule

This is the best idea in the competition, because it comes from reading the definitions rather than from fitting. The data dictionary says `ExpectedDividend` is recorded two business days before the ex-dividend date. The *ex-dividend date* is the first day a buyer no longer receives the payment, so the price normally drops by about the dividend. The target is the move from the close of $t+1$ to the close of $t+2$, and $t+2$ is exactly that date. A stock flagged today will very likely have a negative target.

The idea had been shared during the competition by another participant, who reported [a gain in backtested yearly Sharpe from 1.44 to 1.80](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/320836) from shorting those names, with an average target of about −1%. The ddm team cites that thread. They also note that the field is empty for almost every stock on almost every day, so it cannot carry a score alone.

### The mirror

Flipping a ranking exactly multiplies the score by −1, as [another thread demonstrated](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/356038). Competitors could keep two submissions and only the better one counted. Submit a ranking and its mirror and you receive the absolute value of the score, which is never negative.

![Yesterday's losers placed at the buy end and winners at the short end, dividend stocks pinned to the short end, and a mirrored copy scoring minus 0.196 beside the original at plus 0.347](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-11.webp)

The two scores, +0.347 and −0.196, are not exact negatives because the dividend override points the same way in both. You can read a rough decomposition from them. Half of their difference, about 0.27, is what flipping the reversal ordering is worth. Half of their sum, about 0.08, is what the two share, which includes the dividend override. That treats the score as additive across the two parts, which a ratio is not, so take it as an indication only.

**Assessment.** The dividend rule is real structure: it follows from how the target is defined and would have worked in any period where stocks drop on the ex-date. It is not profitable money in practice, since a short seller owes the dividend and the price drop is offset. The reversal rule is a well-known effect whose sign the team chose to hedge, not to predict. The mirror is pure competition mechanics and has no meaning outside one. What transfers is the reasoning: when a model cannot be distinguished from a random one, stop adding models, because every extra try raises the chance of a lucky score you cannot trust.

## 5th place, JonnydosSantos: the most careful pipeline

The [fifth place writeup](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/5th) reads like someone who has traded. It is the solution I would hand to a new colleague, with two caveats.

**Eight features.** The securities code as a categorical; `Close_rank`, the stock's price rank that day; `mrsignal`, the price ratio over 2 days; `momsignal`, the ratio from 131 days ago to 25 days ago (momentum with the last month skipped); `volsignal`, built from 231 days of absolute daily returns; `adv_rank`, the rank of 11-day average volume; and the cross-sectional averages `ave_momsignal` and `ave_mrsignal`, which tell the model what the market as a whole has been doing.

**A better target.** Instead of the raw next-day return, the model predicts the 2-day return from $t$ to $t+2$ minus that day's average across all stocks. Removing the market average leaves the stock's *alpha*, its move relative to everything else. That matches the metric: a long-short book earns nothing from a market-wide move.

**Train on the tails.** Only rows whose target rank is in the top or bottom 250 of their day are kept. The author calls this "a really interesting trick that made a significant impact", the opposite of the usual habit of clipping extremes. The logic is that the metric only pays for the ends of the list, so teach the model to tell the ends apart.

![A day's distribution of returns with the middle greyed out and only the top and bottom 250 kept for training, then re-centred by subtracting the market average](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-12.webp)

**Model and validation.** LightGBM with `max_depth=2`, learning rate 0.2 and 2,000 trees, so each tree can express at most a two-way interaction. Validation used an expanding window: start with about a year, predict the next month, add it, repeat, and average the competition metric. The author reports long-run monthly out-of-sample values near 0.2. Feature importance was led by the securities code, then price rank and average momentum, while the writeup names the 2-day return as the strongest behavioural signal, showing mean reversion.

**What did not work.** Fundamental ratios, implied volatility from the options file (a small gain from near-dated average implied volatility, dropped because it was risky to compute in the live loop), TabNet, dense networks and ensembles.

Two caveats from the code. The writeup says `volsignal` is a standard deviation; the script computes a rolling *sum* of absolute returns, which behaves similarly but is not the same. And the training prices are carefully rebuilt from adjusted targets so splits do not corrupt them, but the live loop computes the same signals from raw closes, so a split during the live window would distort that stock's features.

**Assessment.** Market-demeaning and horizon matching are sound and transfer directly. Tail training is plausible and cheap to test, but it conditions on the label, so compare it honestly against training on everything, on later dates. A categorical identifier for 2,000 stocks lets depth-2 trees store each stock's past average return, which may or may not persist. The author also states plainly that trading costs, turnover and basket size would likely make the strategy unprofitable, a sentence more teams should write.

## 6th place, Kento: one feature, measured in yen

The [sixth place writeup](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/6th) is a few lines long: LightGBM, the key feature is the "difference from previous day's closing price", and the most important trick was deciding "to reduce the number of features to one". It runs in 148.3 s.

The code confirms it. The only model input is `close_diff1`, the split-adjusted close minus the previous adjusted close, computed per stock. The model has default LightGBM settings with seed 42, trains on data up to the end of 2019 and tests from January 2020. The live loop keeps 80 business days of history, recomputes adjusted prices and predicts.

The detail that matters is the unit. A *difference* is in yen, not percent. Consider two stocks:

| Stock | Yesterday | Today | `close_diff1` | Return |
| --- | --- | --- | --- | --- |
| Expensive | 20,000 | 20,200 | +200 | +1% |
| Cheap | 500 | 550 | +50 | +10% |

The feature says the first stock moved four times as much. The second moved ten times as much in the only sense that matters for the target. Trees split on thresholds, so the extreme leaves are filled almost entirely by high-priced names, and the ends of the ranking, which are the only part scored, are probably dominated by them.

![Two stocks side by side: a 20,000 yen stock up 200 yen and a 500 yen stock up 50 yen, the yen difference ranking them in the opposite order to the percentage return](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-13.webp)

So the model is a learned function of one number: how many yen did this stock move today. Whether the learned function rewards reversal or continuation at each size of move is not reported.

**Assessment.** Stripping features to one is a legitimate answer to a low-signal problem, and it removes most sources of live-loop failure. The choice of an unscaled difference is not. Dividing by yesterday's close costs one line and makes the feature comparable across stocks. Without any reported comparison, we cannot say the unscaled version was better or worse; we can say its meaning depends on the price level. The 2019 training cut-off is unexplained and leaves out more than two years of available data.

## 7th place, BigStonks: one model per sector

Chris and Paul Heinemeyer describe [the only structural idea in the top ten](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/bigstonks-8th-place-solution): split the stocks by `33SectorName` (the exchange's 33-industry classification) and train a separate LightGBM regressor for each group. The [code](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/7th) and the [public notebook](https://www.kaggle.com/code/swiftpredator/lgbm-hierarch-place-8) match.

The argument is that stocks in one industry move together, and their report shows the price correlation of marine transportation names as an example. A model that only ever sees shipping stocks can learn shipping-specific thresholds.

The details. Inputs are the raw price columns plus the sector labels, with the expected dividend field dropped. Hyperparameters were tuned with Optuna (an automated search library) once on a model over all stocks, then copied into every sector model: 17 leaves, learning rate 0.014, 700 trees, no depth limit. The team says they ran short of time, and also that they did not expect per-sector tuning to be worth the overfitting risk. Validation during tuning used a grouped time-series split, which keeps whole dates together and in order. The published submission trains on data from 23 December 2020, including the supplemental file, and trains in under 30 seconds on a GPU.

Their own importance analysis is instructive: volume, open and close lead; `17SectorName` does nothing (it is constant inside a 33-sector group); the supervision flag and adjustment factor almost nothing, and removing them left their local score unchanged.

![The market cut into 33 sector boxes, each with its own small model, and the predictions merged back into one ranked list](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-14.webp)

There is a subtlety in merging. The 33 models are fitted separately, so each has its own average prediction level. When all predictions are sorted into one list, a sector whose model happens to predict higher values fills the top, and a lower one fills the bottom. The book then becomes partly a bet on sectors, not on stocks within them. The writeup does not report checking this.

**Assessment.** Grouping by sector is a sensible hypothesis and the standard tool of equity research. The implementation trades 2,000-stock training data for 33 smaller sets, which in a low-signal problem raises variance. To test it, rank predictions within each sector before merging, and compare against a single model that takes the sector as a categorical input. The inputs are raw price levels, so the models share the winner's weakness: they learn about quotes more than about returns.

## 8th place, Doctor: the feature pipeline that matches live and training

[Doctor's writeup](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/doctor-10th-place-simple-features-lgbm) is modest: they stopped half-way through the competition for a holiday, and the result was "a big surprise". The [notebook](https://www.kaggle.com/code/vuk1998/jpx-submission-template) and the [host copy](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/8th) show more engineering than that suggests.

**Inputs.** Nine raw columns (code, open, high, low, close, volume, adjustment factor, expected dividend, supervision flag) plus 14 derived ones: intraday amplitude, open-to-close return, close-to-close return, volatility over 10, 30 and 50 days, moving averages of the close over 3, 5, 10 and 30 days, and moving averages of the return over the same four windows. Code and supervision flag are categorical.

**State tracking.** Each stock has a tracker object that keeps its own history, applies the cumulative adjustment factor, and carries the last good prices forward when a stock does not trade. Every feature is implemented twice, once as a vectorised pandas operation for training and once as a one-row update for the live loop, with a `FeatureChecker` class that asserts both give the same numbers.

This is precisely the discipline whose absence produced the defects in the first two places. Forward-filling happens inside one stock's tracker, so no company can inherit another's price.

**Validation.** Walk-forward over five time chunks with a gap between training and validation, tuned with Optuna according to the writeup. The published training cell passes an empty parameter dictionary to LightGBM, so the released model may use defaults; the files do not settle it. The writeup adds that the author ignored the leaderboard entirely and treated that as regularisation against overfitting. Their most important feature was the stock code, followed by the return moving averages, which they read as a form of momentum. Aggregates that need history start from sensible defaults until enough live days accumulate.

![One stock's tracker receiving a new day's row, updating its stored history and producing returns, volatility and moving averages, with a check that the live path equals the training path](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-15.webp)

**Assessment.** This is the engineering to copy, whatever the score says. A feature that is computed one way in research and another way in production is the most common way a backtest lies, and a test comparing the two paths is cheap. The modelling is ordinary. Features such as raw moving averages of the close are price levels again, not comparable across stocks, though ratios of close to those averages could be formed by the trees only approximately.

## 9th place, RuleBased: rank by the intraday move

AxotZero and AbaoJiang trained [nothing](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/9th). They adjust open and close for splits, compute

$$\text{IntradayReturn}_t = \frac{C^{adj}_t - O^{adj}_t}{O^{adj}_t}$$

and rank by it. The writeup says only two columns are needed.

The direction, which the writeup does not spell out, is visible in the code: `rank(method='first')` is ascending, so rank 0 goes to the *most negative* intraday return. The portfolio buys the stocks that fell most between open and close and shorts those that rose most. It is reversal again, on a slightly different window from the fourth place team's close-to-close move.

The difference between the two windows is the overnight gap. A close-to-close return includes what happened while the market was shut, which in Tokyo often reflects the US session and company announcements. The intraday return keeps only trading-hours pressure. A common view is that intraday moves driven by order flow reverse more reliably than overnight moves driven by news, though nothing in these files tests it.

![A price day with an overnight gap and an intraday move, showing which part the fourth place rule and the ninth place rule each use, both buying the fallers](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-16.webp)

Their repository also contains a small evaluator class that computes the daily spread and rolling Sharpe over 30 and 60 day windows. That is the right diagnostic: it shows how much a rule's score moves from one quarter to another, which is the question the single private score cannot answer.

**Assessment.** As a baseline this is excellent. It has no parameters, no training, and almost nothing that can break in a live loop, and it scored 0.281 against 0.289 for a 23-feature model. Any model in this setting should have to beat it on rolling windows, not on one. As a trade it has a problem: the positions turn over almost completely every day, and 400 names bought and sold daily would pay the bid-ask spread constantly. The competition charged no costs.

## 10th place, Giulio Ravasio: aim for a constant spread

The [tenth place solution](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/10th) starts from the metric instead of from the stocks. A Sharpe ratio is large when the daily spread is *stable*. If every day's spread were the same positive number, the standard deviation would be near zero and the score enormous. So: find the spread value worth aiming for, then build each day's ranking to hit it.

**Offline.** For each day of the last year, shuffle the stocks 100,000 times and record each shuffle's spread. Then, for each candidate target value, take the 30 shuffles closest to it on every day and compute the Sharpe of those. The best value was about 0.4. Using the arithmetic from earlier, 0.4 means longs beating shorts by 0.2 percentage points on average.

**Forecast.** For each stock, fit a straight line to its last 3, 4, 5, 6 and 7 closes, extrapolate one and two days ahead, form a predicted target from the two points, and average the five estimates weighted by each line's $R^2$ (how well it fitted the past).

**Selection.** Draw 10,000 random rankings, compute each one's spread *using the predicted targets*, and submit the one whose predicted spread is closest to a number drawn uniformly between 0.3 and 0.5.

![Thousands of random rankings plotted by their predicted spread with the one nearest 0.4 picked, while its realised spread scatters widely](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-17.webp)

The step that fails is the substitution. Holding the *predicted* spread at 0.4 controls nothing about the *realised* spread unless the predictions are accurate, and a line through a few closes is not. The chosen ranking is a random shuffle with a mild tilt toward the line forecast. Its realised daily spread has nearly the same variance as any other random ranking. The author notes that results are hard to reproduce because of the random draws.

**Assessment.** The observation about the metric is correct and worth knowing: a Sharpe of daily spreads rewards low variance as much as high mean, and if you truly knew targets you could engineer the spread. Without that knowledge the procedure mostly generates a random entry, and 0.280 is about two noise standard deviations, which among 2,033 entrants is an ordinary thing to see. A variance reduction that works on real data has to come from the portfolio side: spreading longs and shorts evenly across sectors, or dividing each prediction by the stock's volatility.

## Below the top ten: 41st, 62nd and 66th

**62nd place** published [the most methodologically interesting writeup](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/370161) of the lot, months after the end. Every choice aims at variance:

- **Model:** [Linear-Tree](https://github.com/cerlymarco/linear-tree), a shallow tree with a linear model in each leaf, chosen on purpose to limit flexibility by hand instead of trusting tuning on one validation period.
- **Target:** the stock's 1-day return minus the market average, divided by its 20-day volatility, so that 1% means something different for a calm stock and a wild one.
- **Ranking:** seven models, scored by the mean of their predictions divided by their standard deviation, which pushes uncertain stocks toward the middle of the list.
- **Validation:** CPCV, combinatorial purged cross-validation, which tests many train and test arrangements of time blocks while removing overlapping rows.
- **Features:** technical indicators, year-on-year and quarter-on-quarter financial changes, decaying forecast surprise after disclosures, similarity of price history to chart patterns, sector-rank similarity week to week, and days since a results release. Returns straddling an earnings date were removed from training.
- **Not implemented:** feature neutralisation, quantile regression for uncertainty, and direct volatility prediction.

**Assessment.** This is closer to what a quantitative desk would do than anything above it, and it finished 62nd, which tells you more about three-month scoring than about the method. The volatility-scaled target and the disagreement-penalised ranking are both worth testing. The writeup reports no scores for individual pieces.

**41st place** is a [linear regression notebook](https://www.kaggle.com/code/kaito510/41st-place-w-minor-error-flipped-rolling) whose title records a minor error. Its author used it to show that flipping a ranking negates the score.

**66th place** is a [rate-of-change rule](https://www.kaggle.com/code/kyoroid/66th-place-rate-of-change-strategy), a 1-day percentage change strategy of the same family as fourth place. I list both from the [published solutions index](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/358938) and have not analysed their code.

## What the leaderboard did over three months

Participants tracked every update. The record is the best evidence about how much of the ranking was signal.

| After update | Mean score | Note from the forum |
| --- | --- | --- |
| 1 | 0.10 | slightly more than 600 teams above zero, as after update 2 |
| 2 | 0.08 | standard deviation 0.221, the mode is 0.317 ([distribution](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/343977)) |
| 3 | 0.03 | best score falls from 0.814 to 0.540 ([chart](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/347159)) |
| 4 | 0.04 | one team jumps from 883rd to 14th ([shake-up notebook](https://www.kaggle.com/code/fritzcremer/jpx-leaderboard-shakeup)) |
| 5 | close to zero | distribution widens after two roughly 2% index days ([note](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/353116)) |
| 6 | final | no score above 0.4 ([chart](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/358378)) |

The team that jumped, Seito Kasai, went from −0.207 to 0.356 in one update and finished 12th at 0.274.

Participants also reported the [correlation of scores between consecutive updates](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/350470): 0.58, 0.79 and 0.81. These look like persistence, and they are not. Each update's score covers all days so far, so consecutive scores share most of their data. For pure noise with equal-length updates, the correlation between a score over $k$ periods and one over $k+1$ periods is about $\sqrt{k/(k+1)}$, which gives 0.71, 0.82 and 0.87. The observed values are at or *below* what overlapping noise alone would produce. This assumes cumulative scoring and similar update lengths, which the narrowing distributions support.

![Observed update-to-update correlations 0.58, 0.79 and 0.81 drawn beside the 0.71, 0.82 and 0.87 that overlapping pure noise would give](/imgs/blogs/kaggle-jpx-tokyo-stock-exchange-solutions-18.webp)

As for the forked notebook: 133 entries sat on exactly 0.317 at the second update, 12.55% of valid submissions, and at the end it still [collected bronze medals for many of them](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/358378).

## How to validate when the leaderboard cannot help

Teams had training data back to 2017, plenty for a serious time-based split. What they did with it varied widely.

| Team | Validation actually used | Problem |
| --- | --- | --- |
| 1st | one date cut, $R^2$ printed | no competition metric, no folds |
| 2nd | split by stock, not by time | cannot detect decay over time |
| 3rd | scored on rows inside training | in-sample |
| 5th | expanding window, one month ahead | sound |
| 7th | grouped time-series split | sound |
| 8th | walk-forward, 5 chunks, gap | sound |

A participant started a [leak-free cross-validation thread](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/324217) where reported scores ran from 0.12 to 1.03, with others warning that anything above about 0.26 (an annualised Sharpe near 4) deserved suspicion.

A validation that would have helped here has three parts. Split by date with a gap of at least two days, because the target looks two days ahead. Report the *distribution* of 60-day Sharpe values across many windows, not one average. Compare every model with a shuffled ranking and with the intraday rule on the same windows. If your model's distribution overlaps the shuffled one almost entirely, you have found nothing, whatever the mean says.

## What did not work

Collected across the writeups, with the reason the authors gave or the one the data suggests.

| Tried | Reported by | Outcome |
| --- | --- | --- |
| LightGBMRanker, XGBoost | 2nd | no improvement in cross-validation |
| TabNet, dense networks | 5th | LightGBM did better; dropped |
| Ensembles | 5th | no marked improvement |
| Fundamental ratios | 5th | diluted out-of-sample score |
| Options implied volatility | 5th | small gain, dropped as too risky to run live |
| New engineered features | 7th | dropped, no trustworthy way to judge them |
| Building many ML models | 4th | abandoned: a good score could not be told from a lucky one |
| Feature neutralisation, quantile regression | 62nd | planned, not implemented |

*Ranking losses* deserve a comment, since the task is literally ranking. LambdaRank-style objectives spend effort on the relative order of many pairs within a day. With targets this noisy, the true order is mostly random, and a squared-error fit that shrinks toward zero is often no worse. Only one team reports comparing them.

The other silent absence is the extra data. The weekly investor flows, the secondary stocks (used by the winner only as extra training rows) and the quarterly statements (used by 62nd, not by any of the top five submissions) contributed little that anyone could measure. A one-day horizon is too short for a balance sheet to matter.

## What transfers, and what does not

**Transfers to real work**

- Compute the noise floor before modelling. It is three lines of code and tells you the smallest improvement you could ever detect.
- Every `ffill`, `pct_change`, `rolling` and z-score must be grouped by the entity. Two of the top two scripts were not.
- Make the research path and the live path produce identical numbers, and test it, as 8th place did.
- Choose a target that matches the book you trade: market-neutral book, market-demeaned target (5th and 62nd).
- Read field definitions for mechanical effects, such as the ex-dividend rule. Structure known from definitions survives regime change better than fitted patterns.

**Does not transfer to a trading desk**

- No transaction costs, no market impact, no borrow fees or short-sale limits, unlimited capacity. [A participant laid this out during the competition](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/329197).
- The two-submission mirror, which turns a sign bet into a free option.
- Shorting into the ex-dividend date: the short seller pays the dividend.
- Judging a daily strategy on 60 days. A desk would want years, and would still worry.
- Daily replacement of most of a 400-name book.

## When to reach for each idea, and when not to

Reach for **a parameter-free reversal baseline** at the start of any cross-sectional daily problem. Do not treat it as a strategy until you have charged it costs.

Reach for **market-demeaned targets** whenever your evaluation is relative. Skip them when you are paid for direction.

Reach for **per-group models** when groups are large enough to train on and behave differently in ways a categorical input cannot capture. Do not merge their raw outputs into one ranking without rescaling.

Do not reach for **linear regression on near-duplicate price columns**, **validation on training rows**, or **predicted-spread targeting**. All three produced medals here, and none of them would produce a second one for any reason you could name in advance.

The next competitions in this series show what changes when the signal is stronger and the data denser: [Jane Street's anonymised trading decisions](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions), [Optiver's realised volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions) and [Optiver's closing auction](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions). Volatility in particular is far more predictable than direction, and the leaderboards there behave very differently.

## References

Ranks and scores are from the final private leaderboard; method descriptions come from the teams' own code and documents as published by the host or on the forum, and third-party audits are labelled as such.

**Competition**

- [Competition overview](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction)
- [Official metric notebook](https://www.kaggle.com/code/smeitoma/jpx-competition-metric-definition)
- [Could this competition have a lucky winner?](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/320323)
- [Shorting dividend days](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/320836)
- [Leak-free CV thread](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/324217)
- [Why competition Sharpe may outperform real Sharpe](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/329197)
- [Flipped rankings](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/356038)
- [Published top solutions](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/358938)
- [Second update distribution](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/343977)
- [Leaderboard after third update](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/347159)
- [Score distributions after fourth update](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/350470)
- [Fifth update distribution](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/353116)
- [Leaderboard after final update](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/358378)
- [Shake-up notebook](https://www.kaggle.com/code/fritzcremer/jpx-leaderboard-shakeup)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | kisa031 | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/1st) · [notebook](https://www.kaggle.com/code/shokisakai/jpx-regression) |
| 2nd | aa | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/2nd) · [notebook](https://www.kaggle.com/code/uioiuioi/2nd-place-solution) · [thread](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/361482) |
| 3rd | xiaobenla | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/3rd) |
| 4th | ddm | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/ddm-4th-place-solution) · [code](https://www.kaggle.com/code/flat831/4th-place-model) |
| 5th | JonnydosSantos | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/5th) |
| 6th | Kento | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/6th) |
| 7th | BigStonks | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/bigstonks-8th-place-solution) · [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/7th) · [notebook](https://www.kaggle.com/code/swiftpredator/lgbm-hierarch-place-8) |
| 8th | Doctor | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/doctor-10th-place-simple-features-lgbm) · [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/8th) · [notebook](https://www.kaggle.com/code/vuk1998/jpx-submission-template) |
| 9th | RuleBased | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/9th) |
| 10th | Giulio Ravasio | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/10th) |
| 41st | kaito510 | [notebook](https://www.kaggle.com/code/kaito510/41st-place-w-minor-error-flipped-rolling) |
| 62nd | forum author | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/370161) |
| 66th | kyoroid | [notebook](https://www.kaggle.com/code/kyoroid/66th-place-rate-of-change-strategy) |

**Code and earlier work**

- [Audit of the 1st place solution](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/363838)
- [Audit of the 2nd place solution](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/xxxxyyyy80008-about-the-2nd-place-solution)
- [Corrected 2nd place notebook](https://www.kaggle.com/code/xxxxyyyy80008/dissecting-and-correcting-2nd-place-solution)
- [Higher scores than perfect predictions](https://www.kaggle.com/code/ikeppyo/examples-of-higher-scores-than-perfect-predictions)
- [Linear-Tree library](https://github.com/cerlymarco/linear-tree)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
