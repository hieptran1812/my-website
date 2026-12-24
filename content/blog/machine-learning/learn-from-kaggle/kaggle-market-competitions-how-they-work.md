---
title: "How Kaggle market-prediction competitions work: the time-series API, the live phase and the metric zoo"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "The series opener: how sixteen Kaggle market competitions from 2011 to 2026 hide the future, score you on it, and why the leaderboard you see is rarely the one that pays."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "time-series", "evaluation-metrics", "cross-validation", "sharpe-ratio", "shake-up", "quantitative-finance"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 17
---

> **TL;DR.** A market-prediction competition is a different game from a normal Kaggle competition. The test rows often do not exist when you submit, your code is fed one time step at a time so it cannot look ahead, and the score is frequently a trading-style quantity such as a Sharpe ratio. This post covers the sixteen featured and research market competitions from 2011 to 2026: how data is delivered, how the live forecasting phase works, what each metric rewards, how far leaderboards move, and which post in the series to read next.

![Sixteen Kaggle market competitions on one time axis, 2011 to 2026, with training windows and live forecasting phases](/imgs/blogs/kaggle-market-competitions-how-they-work-1.webp)

The chart above is the whole field. The short bars on the left are old-style forecasting contests that lasted two or three months and ended when submissions closed. From 2018 onward most bars grow a second segment: a live phase, where your frozen code keeps running on market data that had not happened yet when you wrote it. That second segment changes almost everything about how you should build, validate and even feel about a submission.

## The game in one paragraph

A host (usually a trading firm or an exchange) gives you historical market data: a table where each row is some instrument at some moment, with input columns called features and one column you must predict, called the target. The target is nearly always a future quantity, such as the return over the next minute, the volatility over the next ten minutes, or the rank of a stock's two-day change. You train a model, hand in code or predictions, and get scored by a formula the host chose. A *leaderboard* ranks everyone. The *public* leaderboard is visible while the competition runs; the *private* one decides prizes.

Two facts make this harder than, say, classifying photos. The signal is tiny: a winning score on Jane Street's 2024 competition was a zero-mean R² of 0.013890, meaning the model explained about 1.4 percent of the weighted squared size of the target. And the data is not stationary, so the relationship you learned last year can weaken or flip this year. Almost every design choice in the series follows from those two facts.

The thing being predicted also varies far more than the phrase "predict the market" suggests. In 2011, the Algorithmic Trading Challenge asked for the next 50 bid and 50 ask prices after a trade moved the best quote, to study how quickly a London order book refills. The Bond Trade Price challenge asked for the price of a US corporate bond's next trade. Optiver asked for the volatility of the next ten minutes in one competition and for short-term price moves inside the Nasdaq closing auction in another. JPX asked for a ranking of about 2,000 Japanese stocks. Hull Tactical asked for no forecast at all in its output: you submit how much money to put into the S&P 500 today, between zero and twice your capital.

## Sixteen competitions, one table

Winners mostly do not publish. In many of these, the first-place method is unknown or known only from a host's one-line summary, and the series keeps "how it was won" separate from "the best solution anyone published". The team counts, scores and metric names below come from Kaggle's competition records.

| Competition | Ran | Teams | Metric family | What you predict |
| --- | --- | --- | --- | --- |
| [Algorithmic Trading Challenge](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge) | 2011 to 2012 | 111 | error (RMSE) | quote path after a shock |
| [Benchmark Bond Trade Price](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge) | 2012 | 263 | error (weighted MAE) | next bond trade price |
| [BattleFin Big Data Combine](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge) | 2013 | 424 | error (MAE) | 4 PM move of 198 securities |
| [Winton Stock Market](https://www.kaggle.com/competitions/the-winton-stock-market-challenge) | 2015 to 2016 | 829 | error (weighted MAE) | minute and daily returns |
| [Two Sigma Financial Modeling](https://www.kaggle.com/competitions/two-sigma-financial-modeling) | 2016 to 2017 | 2,063 | variance explained (signed R) | anonymised value per instrument |
| [Two Sigma News](https://www.kaggle.com/competitions/two-sigma-financial-news) | 2018 to 2019 | 2,927 | portfolio (Sharpe) | 10-day residual return |
| [Jane Street Market Prediction](https://www.kaggle.com/competitions/jane-street-market-prediction) | 2020 to 2021 | 4,245 | portfolio (utility) | trade or pass |
| [Optiver Realized Volatility](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction) | 2021 to 2022 | 3,852 | error (RMSPE) | next 10-minute volatility |
| [G-Research Crypto](https://www.kaggle.com/competitions/g-research-crypto-forecasting) | 2021 to 2022 | 1,946 | correlation (weighted) | 15-minute residual return |
| [Ubiquant](https://www.kaggle.com/competitions/ubiquant-market-prediction) | 2022 | 2,893 | correlation (mean Pearson) | obfuscated trading metric |
| [JPX Tokyo Stock Exchange](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction) | 2022 | 2,033 | portfolio (spread Sharpe) | rank about 2,000 stocks |
| [Optiver Trading at the Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close) | 2023 to 2024 | 4,436 | error (MAE) | 60-second move in the auction |
| [Jane Street Real-Time](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting) | 2024 to 2025 | 3,757 | variance explained (zero-mean R²) | responder value per symbol |
| [DRW Crypto](https://www.kaggle.com/competitions/drw-crypto-market-prediction) | 2025 | 1,091 | correlation (Pearson) | anonymised price movement |
| [Mitsui Commodity](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge) | 2025 to 2026 | 1,711 | portfolio (rank-correlation Sharpe) | 424 price-difference targets |
| [Hull Tactical](https://www.kaggle.com/competitions/hull-tactical-market-prediction) | 2025 to 2026 | 3,677 | portfolio (penalised Sharpe) | S&P 500 allocation |

DRW was a community competition with cash prizes but no medals. A further community contest on hedge-fund time series (2026) is left out because no writeups were found for it.

## How data reaches your code

There are three delivery styles, and knowing which one you face decides what is even possible.

**A CSV upload.** The classic form, used by the four contests from 2011 to 2016 and by DRW in 2025. You download a test file, predict every row, upload the predictions. Because you hold the whole test set, you can look at later rows while predicting earlier ones, and you have to be trusted, or policed, not to. DRW dealt with this by masking the test timestamps and shuffling the rows, and by forbidding the use of the test set to aid modelling.

**A batch notebook.** Optiver Realized Volatility gave you no test file to look at. You submitted a notebook, Kaggle ran it on a hidden test set, and your code could read that hidden set as a whole. Each prediction is for a separate ten-minute window, and the host shuffled the window identifiers so that they carried no time order. (Competitors rebuilt the order anyway, which is a large part of the [series' reverse-engineering story](#where-to-go-next).)

**A streaming time-series API.** The other ten. Your notebook asks for the next batch, receives one time step, must return predictions, and only then receives the following step. There is no way to peek, because the next row has not been sent.

![The time-series API loop as a filmstrip: one time step revealed, predicted, then the next, with yesterday's true targets arriving late](/imgs/blogs/kaggle-market-competitions-how-they-work-2.webp)

In the filmstrip, watch the shaded cells: they are the future, and they stay shaded until your prediction for the current step is in. The newer APIs add one more thing, visible in the third frame. Jane Street's 2024 competition serves a `lags` table holding all of the previous day's true values at the first step of each new day. Optiver's closing-auction competition has a `revealed_targets` table that does the same. Those late-arriving labels are what make *online learning*, meaning updating the model while it runs, possible at all.

The first of these APIs was Two Sigma's `kagglegym` in 2016, Kaggle's first code competition, which streamed one timestamp at a time and even returned a reward after each step. Older competitors will recognise the later pattern, a loop over `env.iter_test()`, from G-Research, Ubiquant, JPX and Optiver. Jane Street 2024 moved to a different server-style interface and its rules say so.

The toy below imitates that contract in a few lines. A function plays the server and holds the future; the loop predicts before it sees each label, and refits a one-number model whenever yesterday's labels arrive.

```python
import numpy as np

def mock_env(days, stocks=3, seed=0):
    """Stands in for Kaggle's server: it holds the future, you do not."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(days, stocks))
    targets = 0.3 * features + rng.normal(size=(days, stocks))
    revealed = None                      # nothing is known on day 0
    for d in range(days):
        yield features[d], revealed, targets[d]
        revealed = targets[d]            # arrives one day late

w, seen_x, seen_y, last_x = 0.0, [], [], None
preds, truth = [], []
for x, revealed, y_hidden in mock_env(days=250):
    if revealed is not None:             # online update with yesterday's labels
        seen_x.extend(last_x); seen_y.extend(revealed)
        sx, sy = np.array(seen_x), np.array(seen_y)
        w = float(sx @ sy / (sx @ sx + 10.0))
    preds.append(w * x)                  # predict BEFORE the label exists
    truth.append(y_hidden)               # only the server may do this
    last_x = x

p, y = np.concatenate(preds), np.concatenate(truth)
print("final weight   ", round(w, 3))
print("zero-mean R2   ", round(1 - np.sum((y - p) ** 2) / np.sum(y ** 2), 4))
print("Pearson        ", round(float(np.corrcoef(p, y)[0, 1]), 4))
```

It prints a weight of 0.3, a zero-mean R² of 0.0796 and a Pearson correlation of 0.2825. The planted relationship was `0.3 * features` plus noise three times larger, so even a model that learns the truth exactly explains only about 8 percent. Real market targets are noisier than this toy by a wide margin.

Three practical consequences of the streaming contract show up again and again in the writeups. State has to live in your code, because rolling averages must be built from rows you stored yourself. Runtime and memory are budgets: the limits were about one hour per kernel for Two Sigma, eight to nine hours in the recent competitions, and Ubiquant competitors cite 13 to 16 GB of RAM as the binding constraint. And the awkward cases are your problem: a stock missing from a batch or a new symbol appearing mid-stream can crash a notebook weeks after you last touched it.

## The forecasting phase

In ten of the sixteen competitions, the final ranking comes from data that did not exist at the deadline: Two Sigma News, both Jane Street contests, both Optiver contests, G-Research, Ubiquant, JPX, Mitsui and Hull. You lock your selected notebooks, then the host reruns them on fresh market data for weeks or months and republishes the leaderboard every so often, typically about every two weeks.

![Calendar lane of Optiver Trading at the Close: training phase, frozen code, then three months of live data scored in updates](/imgs/blogs/kaggle-market-competitions-how-they-work-3.webp)

The lane above uses Optiver's closing-auction competition as the example. Code was open from September to 20 December 2023; live scoring then ran into March 2024 in about five updates. Notice that nothing you do after the freeze counts. If your code adapts, it adapts by itself.

That is why the live phase rewards a different skill. Optiver's winner, hyd, describes a CatBoost, GRU and Transformer ensemble that [retrained online every 12 days](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution). The hosts of the newer contests also warn you about inactive periods: in Jane Street 2024 and Hull, the API serves days before the scored window as well, flagged as not scored, so your code has to pass through them without breaking its rolling features.

The public leaderboard also means something different here. In several competitions its test period was inside the training data you had downloaded: G-Research and JPX said so and expected "perfect submissions", Mitsui's public set was a copy of the last 90 training dates, and Hull's a copy of the last 180 days. A public score in those is a check that your notebook runs, not a measure of skill.

## The metric zoo

Sixteen competitions used a remarkable spread of scoring rules. They fall into four families, and the family matters more than the exact formula.

| Family | Competitions | Rewards | Ignores |
| --- | --- | --- | --- |
| Point error (RMSE, MAE, RMSPE and weighted forms) | Algo Trading, Bond, BattleFin, Winton, Optiver RV, Optiver TaC | getting the size of each value right | whether the ordering would make money |
| Variance explained (signed R, zero-mean R²) | Two Sigma FM, Jane Street 2024 | sign and size, relative to predicting zero | nothing much; overconfidence is punished hard |
| Correlation (Pearson, weighted or averaged) | G-Research, Ubiquant, DRW | ordering and co-movement | the scale and offset of predictions |
| Portfolio (Sharpe and utility forms) | Two Sigma News, Jane Street 2020, JPX, Mitsui, Hull | steady profit across days | accuracy on any single row |

To see why this matters, score the same predictions on four stocks under different rules. Say the true returns in percent are +2, -1, +0.5 and -1.5.

![Four stocks, three predictors: the same forecasts scored by absolute error, zero-mean R squared and Pearson correlation give different winners](/imgs/blogs/kaggle-market-competitions-how-they-work-4.webp)

| Predictor | Its four predictions | MAE (lower is better) | Zero-mean R² | Pearson |
| --- | --- | --- | --- | --- |
| Always zero | 0, 0, 0, 0 | 1.25 | 0.000 | undefined |
| Loud and right (3 times the truth) | 6, -3, 1.5, -4.5 | 2.50 | -3.000 | 1.000 |
| Timid and noisy | 0.3, 0.2, -0.1, -0.4 | 1.15 | 0.213 | 0.633 |

The loud predictor knows the exact ordering and the exact signs of all four stocks. Under Pearson it is perfect. Under MAE it is twice as bad as predicting nothing, and under zero-mean R² it scores -3, because squared error on an overshoot grows with the square of the overshoot. So in an R² competition the first thing you check is that your predictions are small enough, and in a Pearson competition you can ignore scale completely.

Averaging matters too. Ubiquant computes a Pearson correlation inside each time step and then averages those values, so a constant prediction is meaningless (the rules score it -1) and only the ordering within a time step counts.

### Error metrics and the zero floor

Under an error metric with noisy targets, predicting zero (or a median) is a serious competitor. In the Winton challenge, the second-placed entry changed only 74 values and left the rest at zero, and another top-20 finisher predicted only 2 of the 62 columns. The minute returns were close to unpredictable under absolute error, so the right move on most rows was to say nothing.

Optiver's volatility metric, RMSPE, divides each error by the true value. Being off by 0.001 when the truth is 0.002 is a 50 percent error; being off by 0.001 when the truth is 0.020 is 5 percent. Quiet stocks dominate the score, and many teams handled it by training on squared error with a sample weight of one over the target squared.

### Sharpe-style metrics and why consistency beats size

A Sharpe ratio is an average divided by a standard deviation: how much you make per day relative to how much that daily number jumps around. Mitsui uses it on a correlation. Each day your 424 predictions are compared with the truth by rank correlation, and the score is the mean of those daily values divided by their standard deviation. Four days of 0.10, 0.12, 0.08, 0.10 average 0.10 with a small spread, giving a ratio of about 6.1 (sample standard deviation). Four days of 0.40, -0.20, 0.30, -0.10 also average 0.10 but give about 0.34. Same average skill, eighteen times the score.

Jane Street 2020 pushed this into a utility. Let `p_i` be your profit on day `i`, `t` the annualised Sharpe-like ratio `sum(p) / sqrt(sum(p^2)) * sqrt(250 / days)`, and the score `u = min(max(t, 0), 6) * sum(p)`.

![Two 100-day profit streams with the same total: the smoother one scores higher because the utility multiplies total profit by a capped Sharpe](/imgs/blogs/kaggle-market-competitions-how-they-work-5.webp)

Over 100 days, a stream alternating +2 and -1 and a stream alternating +1 and 0 both total 50. The first has `t = 5.0` and a utility of 250. The second has `t = 11.2`, which the cap cuts to 6, giving 300. Smoothness pays until the cap, and after that only total profit counts.

Hull's metric is a Sharpe ratio of your strategy's excess return with two penalties: one if your volatility exceeds 120 percent of the market's, and a quadratic one if you earn less than the market. The exact constants come from a third-party reimplementation of the host's code, so treat them as well supported rather than official. JPX buys the 200 stocks you ranked highest, shorts the 200 you ranked lowest, weights them by rank, and takes the Sharpe of the daily spread.

One consequence of all portfolio metrics is that a few months give very few independent days. Mitsui shows how noisy that gets: a submission that ignored all inputs and ranked each target by its historical average [scored 0.387 on the final update](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge), against a winner's 0.638. The same entry had scored -0.273 at the first update.

## The shake-up

A *shake-up* is the reshuffle between the public and private rankings. Market competitions produce some of the largest on Kaggle.

![Public rank to final rank slopegraph on a log scale, showing named teams that rose or fell by hundreds or thousands of places](/imgs/blogs/kaggle-market-competitions-how-they-work-6.webp)

Each line above is a documented case from a competitor's writeup or forum thread:

- In Ubiquant, the third-placed team reports a public rank of roughly 900, and the fifth-placed team rose from 1,344th.
- In Optiver Realized Volatility, one competitor went from 37th public to 2,786th private, and another from 1,398th public to 24th.
- In the same competition, the public leader fell to 154th.
- In Two Sigma Financial Modeling, the second-placed competitor wrote that some teams dropped more than 900 levels.

Not all of this is overfitting. The 37th-to-2,786th case was a bug: a stock-selection line that misbehaved whenever any stock was absent from a time window, which was common in the private data and rare in the public data. The author traced it and reported that the fixed version would have placed around 76th. The competitor who fell from first to 154th suspected a reverse stock split in General Electric, which changed the scale of its order sizes. The boring lesson is the valuable one: test your inference code with a missing instrument and a rescaled one.

Shake-up also has a time dimension. In a live phase the ranking moves at every update. In JPX, one team jumped from 883rd to 14th in a single update and finished 12th.

So what helps? A validation scheme that respects time. The standard tool is walk-forward or *purged* cross-validation: train on the past, leave a gap, validate on the future, and never let rows from the same day sit on both sides. The gap matters because a target such as "the return over the next ten days" overlaps with its neighbours. A random split puts near-copies of each validation row in the training set and reports a score you will never see again. That topic gets its own post later in the series.

## What the published work keeps telling you

A few themes recur across the sixteen, and each is expanded in a later post.

**Beat a trivial baseline first.** Zeros in Winton, a constant ranking in Mitsui, and in Hull a fourth-placed entry that used no machine learning at all, only a reversal rule with volatility targeting. If your model cannot beat the trivial version under your own validation, the model is not the problem to fix.

**Reading the data is often worth more than the model.** Anonymised data still leaks structure. In Optiver Realized Volatility, the winner [recovered real prices from the size of the price tick and rebuilt the hidden time order](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors) before building nearest-neighbour features.

**Match the loss to the metric.** Several teams trained directly on a correlation or Sharpe-like loss instead of squared error, including entries in DRW, Two Sigma News and Mitsui.

**A bug can win.** The JPX winner was a plain linear regression on raw prices. A community audit found that its features depended on the order of the rows, and sorting the rows differently gave a late-submission score of -0.085 against a winning 0.381. The second-placed script had a similar defect. Read every single-competition result with that in mind.

## What does not transfer to a trading desk

It is tempting to treat a high placing as evidence that you could trade the signal. Keep the gaps in view.

- **No costs.** The metrics mostly ignore commissions, spread, market impact and borrow fees. A signal that flips every minute can score well and lose money.
- **No capacity.** Nobody asks how much money the strategy can hold before your own orders move the price.
- **One draw.** A final ranking is one stretch of a few months. The Mitsui baseline moving from -0.273 to 0.387 is what one stretch looks like.
- **Anonymised inputs.** You cannot reason about whether a feature will keep working if you do not know what it is.
- **Host-shaped targets.** The data is a cleaned, chosen slice. Building that slice is a large part of the real job.

What does transfer is discipline: time-ordered validation, inference code that survives missing data, a habit of measuring against trivial baselines, and suspicion of any score that arrived too easily.

## Where to go next

Read this post first, then pick by what you want to learn.

![Reading map: sixteen competitions against four traits, metric family, delivery style, live phase and whether a dedicated post exists in the first wave](/imgs/blogs/kaggle-market-competitions-how-they-work-7.webp)

The first wave of competition posts:

| If you want | Read |
| --- | --- |
| A utility metric, cross-validation with gaps, a neural net that compresses features | [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) |
| Reverse engineering anonymised order-book data | [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions) |
| Online retraining during a live phase | [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) |
| Ranking metrics, and how a bug can top a leaderboard | [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) |
| Cross-sectional correlation and extreme shake-up | [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) |

Later posts cover the remaining competitions and the cross-cutting techniques: validation and shake-up, reading anonymised data, metric-shaped losses, online learning, gradient boosting against neural networks, and turning a forecast into a position.

## References

Competition pages (rules, data and evaluation):

- [Algorithmic Trading Challenge](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge)
- [Benchmark Bond Trade Price Challenge](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge)
- [BattleFin Big Data Combine](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge)
- [Winton Stock Market Challenge](https://www.kaggle.com/competitions/the-winton-stock-market-challenge)
- [Two Sigma Financial Modeling Challenge](https://www.kaggle.com/competitions/two-sigma-financial-modeling)
- [Two Sigma: Using News to Predict Stock Movements](https://www.kaggle.com/competitions/two-sigma-financial-news)
- [Jane Street Market Prediction](https://www.kaggle.com/competitions/jane-street-market-prediction)
- [Optiver Realized Volatility Prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction)
- [G-Research Crypto Forecasting](https://www.kaggle.com/competitions/g-research-crypto-forecasting)
- [Ubiquant Market Prediction](https://www.kaggle.com/competitions/ubiquant-market-prediction)
- [JPX Tokyo Stock Exchange Prediction](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction)
- [Optiver Trading at the Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close)
- [Jane Street Real-Time Market Data Forecasting](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting)
- [DRW Crypto Market Prediction](https://www.kaggle.com/competitions/drw-crypto-market-prediction)
- [MITSUI Commodity Prediction Challenge](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge)
- [Hull Tactical Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction)

Writeups cited:

- [Optiver Trading at the Close, 1st place (hyd)](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution)
- [Optiver Realized Volatility, 1st place (nyanp)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors)
- [Jane Street Market Prediction, 1st place](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s)
- [Ubiquant, 1st place (K I Y)](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy)

Third-party code:

- [Reimplementation of the Hull metric](https://github.com/datahubber/hull-tactical-market-timing)
