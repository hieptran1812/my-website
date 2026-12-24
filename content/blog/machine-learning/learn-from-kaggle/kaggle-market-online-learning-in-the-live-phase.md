---
title: "Online learning in the live phase: how Kaggle market teams keep a model fresh"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How teams in Optiver Trading at the Close, Jane Street Real-Time, Mitsui and older contests retrained models while the live phase was running: what each update method is worth, which data to feed it, how to fit it inside the time limit, and the bugs that turned fresh models into failed submissions."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "online-learning", "retraining", "concept-drift", "gradient-boosting", "time-series", "quantitative-trading"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 28
---

> **TL;DR.** In a live-scored market competition your code is locked, but your model does not have to be. If the API reveals yesterday's true answers, the notebook can learn from them. In the two contests where this was tested most carefully, it mattered as much as the model itself. Optiver's winner measured about 0.041 lower error from retraining, against a spread of 0.046 across the whole top 20. In Jane Street's 2024 contest, one gradient step a day turned a nearly dead model (0.0011) into a working one (0.0136). There are four main ways to do it: **retrain on a schedule**, **patch a tree model**, **take small daily gradient steps**, or simply **feed recent answers in as features**. The first retrain buys most of the gain. Step size, window and number of passes must be tuned together. And the most common way to lose is not a bad update rule but a crash, a timeout or a label joined to the wrong day.

![Three lines over sixty live days: a frozen model whose newest label gets one day older every day, a sawtooth for retraining every twelve days, and a flat line for daily updates](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-1.webp)

The chart above is the whole subject in one picture. It plots how old your model's freshest lesson is. A frozen model ages one day per day. A scheduled retrain resets the clock. A daily update never lets it run. Everything in this post is about how to stay on the lower lines without breaking the notebook.

This is a technique post in the market-prediction series. If words like "time-series API" and "forecasting phase" are new, start with [how these competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work). The full stories of the contests used most here are in [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) and [Jane Street Real-Time](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions).

## The setting: locked code, moving market

A live-phase competition has two clocks. On the first, you write code, submit it and compete on a public leaderboard. Then submissions close. On the second, Kaggle reruns your notebook for months on market data that did not exist when you wrote it. You cannot touch the code. The market keeps changing.

*Online learning* means the notebook changes its own model during that second period. The word covers two quite different things here. Some teams throw the model away and fit a new one every week or two. Others keep the model and nudge its weights every day. Both need the same raw material: **true answers for recent predictions**.

Not every contest provides them. This is the first thing to check, before any modelling.

| Contest | Are answers revealed live? | What teams did with them |
| --- | --- | --- |
| Two Sigma Financial Modeling (2016) | No, but the target could be partly recovered from the features | One top-20 team refitted a small Ridge |
| Two Sigma News (2018) | Not handed over; you can wait and compute the outcome from later prices | One documented attempt |
| Jane Street (2020), Optiver Volatility, G-Research, Ubiquant | No label feed used in any writeup I read | Frozen models |
| Optiver Trading at the Close (2023) | Yes, the previous day, at the first step of each day | Retraining across most of the top |
| Jane Street Real-Time (2024) | Yes, the previous day, all steps | Regular updates by every documented top team |
| Mitsui Commodity (2025) | Yes, in four tables by delay | Mostly as features; one top-20 team retrained |

![Calendar strips for each contest showing which past days already have known answers and which do not](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-2.webp)

The shaded cells are answers you may learn from. Their distance from "today" is a hard floor on freshness. If the target is a ten-day return, as in [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions), the newest finished answer is ten days old no matter how often you retrain. Optiver's target covers 60 seconds and Jane Street's hides a 20-step average, so there yesterday is complete by this morning. **Short targets are what make online learning attractive.**

## What going stale means

A model goes stale when the link between inputs and target moves. Statisticians call it *concept drift*. In markets it has ordinary causes: volatility rises, a new trading firm arrives, an old pattern gets crowded out.

The cleanest public measurement comes from HAO, who finished 9th in Jane Street Real-Time. He trained on days before 1339 and scored [three later stretches](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554730), with and without updates. The score is a form of R², where zero means no better than always predicting zero.

| Days scored | Frozen | Updated | Gain |
| --- | --- | --- | --- |
| 1339 to 1458 | 0.0204 | 0.0213 | +0.0009 |
| 1459 to 1578 | 0.0172 | 0.0233 | +0.0061 |
| 1579 to 1698 | 0.0040 | 0.0128 | +0.0088 |

![Bars for three successive periods, frozen score plus the extra earned by updating, with the extra part growing each time](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-3.webp)

Look at the top parts of the bars. In the first stretch the update is worth almost nothing. By the third, about a trading year after the training data ended, it is worth more than twice what the frozen model has left.

This has an uncomfortable consequence. **If you validate right after your training data ends, you will conclude that online learning is not worth the trouble.** The real private period starts months after your data stops. That is how a sensible team can test the idea properly and reject it. The [65th-place team](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/481600) in Optiver Close did an honest simulation over the last three months of training data, saw no improvement, and left updates out. They still think it was the right call, and they may be right for their model. But their test could only see the first bar.

Evgeniia Grigoreva, 8th in Jane Street Real-Time, [built the gap into her test](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution). In ordinary validation, daily updates raised her GRU from 0.0112 to 0.0190. On a test 200 days after training they raised it from 0.0011 to 0.0136. The first comparison says "nice improvement". The second says "without this you have no model". The companion post on [validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up) goes further into gapped tests.

**Assessment.** Decay speed is the number that decides everything else in this post, and it costs one evening to measure. Train once, score forward in blocks, and look at the slope. If the frozen score is flat over a stretch as long as your live phase, stop here and spend your time on features.

## The loop: cache, wait, join, update

Every method below sits on the same small loop. Get it wrong and nothing else matters.

1. When a batch of rows arrives, **predict**, and store the rows in a cache.
2. At the first step of the next day, the API hands over **yesterday's answers**.
3. **Join** those answers to yesterday's cached rows, by date, time and instrument.
4. **Update** the model on the joined table, drop what you no longer need, carry on.

![A two-day strip where Monday's features join Monday's answers when they are served on Tuesday, next to the wrong join with Tuesday's features](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-4.webp)

The trap is step 3. The answers arrive *today* but belong to *yesterday*. Join them to today's rows and the code still runs, the shapes still match, and the model learns noise. Here is that bug alone, in a small synthetic world where the starting model is already perfect:

```python
import numpy as np

rng = np.random.default_rng(0)
DAYS, ROWS, D = 400, 100, 5
w = np.array([0.3, -0.2, 0.1, 0.0, 0.2])
X = rng.normal(size=(DAYS, ROWS, D))
y = X @ w + rng.normal(size=(DAYS, ROWS))

def replay(join_on):
    """Start from the perfect model, then update it once a day as an API would allow."""
    beta, cache, sse, sst = w.copy(), {}, 0.0, 0.0
    for today in range(1, DAYS):
        served = y[today - 1]                  # the API reveals YESTERDAY's labels
        cache[today] = X[today]
        F = cache.get(today - 1 if join_on == "yesterday" else today)
        if F is not None:
            beta -= 0.05 * 2 * F.T @ (F @ beta - served) / ROWS
        pred = X[today] @ beta
        sse += ((y[today] - pred) ** 2).sum()
        sst += (y[today] ** 2).sum()
    return 1 - sse / sst

for join_on in ("yesterday", "today"):
    print(f"labels joined to {join_on}'s features: R2 = {replay(join_on):+.3f}")
```

```console
labels joined to yesterday's features: R2 = +0.148
labels joined to today's features: R2 = +0.005
```

No exception, no warning, and a perfect model is gone. In a real contest you would see "online learning does not help me" and give up.

There is a second, subtler version. Suppose yesterday's target is also one of your *input features*, which is common. When you build a training row for yesterday, its "yesterday's target" is the value from the day before that. A competitor known as linux.do (shiyili, 18th) [spelled this out](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554730) on the forum: `r6-lag-1` may only be the label, and the feature must be `r6-lag-2`. Use lag 1 for both and the model learns to copy an input it will never have.

**Assessment.** This is plumbing, and it is where I would spend the first two days. shiyili's [synthetic test set](https://www.kaggle.com/code/shiyili/js24-rmf-submission-api-debug-with-synthetic-test), which let people rehearse the API offline, was arguably worth more to the field than any single model. A good check costs nothing: replay your training history through the real loop and confirm that updating beats frozen *there* before trusting it live.

## Scheduled full retraining

**What.** Every N days, add the newly revealed rows to the training set and fit the model again. This is the natural choice for gradient-boosted trees, which have no cheap "continue a little" button.

**Who and how often.** Optiver Trading at the Close is the richest source:

| Final rank | Model | Schedule |
| --- | --- | --- |
| 1st, [hyd](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) | CatBoost, GRU and Transformer | every 12 days, five times planned |
| 9th, [ADAM.](https://github.com/ChunhanLi/9th-kaggle-optiver-trading-close) | XGBoost | twice: at the start and 30 days later |
| 10th, [HAO](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579) | CatBoost | every 10 days |
| 14th, [Clash Royale](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/clash-royale-14th-place-solution-for-the-optiver-t) | LightGBM and CatBoost | alternating, one of them every 6 days |
| 15th, [O Yuksel](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/o-yuksel-15th-place-solution) | one LightGBM among eight models | every 5 days, on the last 60 days |
| 20th, [Andrea Pranzo](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487276) | one LightGBM | from scratch every 22 days |
| 34th, [one model, one seed](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486228) | LightGBM | on the last 20 days, when labels arrive |

**What it is worth.** hyd published the table everyone else should have published. The error is mean absolute error on private data, so lower is better.

| Model | Never | Once | Five times |
| --- | --- | --- | --- |
| CatBoost | 5.4523 | 5.4291 | 5.4165 |
| GRU | 5.4690 | 5.4368 | 5.4259 |
| Transformer | 5.4678 | 5.4493 | 5.4296 |
| All three blended | 5.4438 | 5.4157 | 5.4030 |

![Waterfall from 5.4438 with no retraining, down 0.0281 for the first retrain and another 0.0127 for the later ones, to 5.4030](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-6.webp)

Work through the last row. The first retrain saves 5.4438 - 5.4157 = 0.0281. All later ones together save another 0.0127. So the first is 69% of the total. That makes sense: the first retrain closes a gap of months, and each later one closes a gap of days.

HAO's comparison points the same way. At the first live update, his *single* retrained CatBoost scored 4.6110. His *ten-model* frozen ensemble scored 4.6267. One fresh model beat ten stale ones, although the two entries also differed in how they were split.

**Why it works here.** The Optiver target is short-lived and driven by the state of the auction, so what the model needs is the current scale of things. New rows carry it. The signal does not have to be rediscovered, only recalibrated.

**Assessment.** For trees this is the default, and the schedule matters less than the fact that you have one. A single retrain at the start of the scored period captures most of the value at a fraction of the risk. Rank does not follow frequency: 9th place retrained twice, 20th three or four times, and features separated them. ADAM. himself guessed that [more frequent retrainers would benefit more](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579), and hyd's table supports him, but with quickly shrinking returns.

### The staggered schedule

Clash Royale's variant deserves a note. With X as the first scored day, they refitted LightGBM and CatBoost on day X, LightGBM on X+6, CatBoost on X+12, LightGBM on X+18, and so on. Each model is refreshed every 12 days, but the *blend* always contains something at most 6 days old. The cost per update is one fit, not two. They measured periodic refitting at -0.006 in cross-validation, the largest single item on their list.

**Assessment.** A free improvement for any ensemble on a budget. It also spreads risk: if one fit fails, half of the blend is still recent.

## How much history to train on

A retrain needs a training window. All of history, or only the recent part? Teams disagreed. hyd, ADAM. and HAO kept everything. The 34th-place model updated on just 20 days, starting from a base trained on all of them. O Yuksel used 60.

The honest answer is that it depends on how fast the market forgets, and a toy makes the trade-off visible. The world below has ten hidden weights that wander. The *half-life* is how long it takes for half of today's pattern to fade. We fit a Ridge regression on different windows, at different frequencies, and score 60 live days.

```python
import numpy as np

HIST, LIVE, N, D = 480, 60, 200, 10         # days, days, rows per day, features

def make(half_life, seed):
    """A market whose hidden weights forget themselves with a given half-life in days."""
    rng = np.random.default_rng(seed)
    keep = 0.5 ** (1 / half_life)
    w = rng.normal(0, 0.05, D)
    X = rng.normal(size=(HIST + LIVE, N, D))
    y = np.empty((HIST + LIVE, N))
    for t in range(HIST + LIVE):
        y[t] = X[t] @ w + rng.normal(size=N)
        w = keep * w + np.sqrt(1 - keep**2) * rng.normal(0, 0.05, D)
    A = np.cumsum(np.einsum("tni,tnj->tij", X, X), axis=0)   # running sums make any
    b = np.cumsum(np.einsum("tni,tn->ti", X, y), axis=0)     # training window cheap
    return X, y, A, b

def live_r2(X, y, A, b, every, window):
    """Refit every `every` days on the last `window` days. every=None: only at the start."""
    sse = sst = 0.0
    for day in range(HIST, HIST + LIVE):
        k = day - HIST
        if k == 0 or (every and k % every == 0):
            lo = day - window - 1                            # labels stop at yesterday
            gram = A[day - 1] - (A[lo] if lo >= 0 else 0)
            cross = b[day - 1] - (b[lo] if lo >= 0 else 0)
            beta = np.linalg.solve(gram + 200 * np.eye(D), cross)
        sse += ((y[day] - X[day] @ beta) ** 2).sum()
        sst += (y[day] ** 2).sum()
    return 100 * (1 - sse / sst)

for half_life in (600, 100, 20):
    runs = [make(half_life, s) for s in range(60)]
    print(f"half-life {half_life} days    refit every:  never     30     12      5      1")
    for window in (480, 60, 20):
        row = [np.mean([live_r2(*r, e, window) for r in runs]) for e in (None, 30, 12, 5, 1)]
        print(f"  train on last {window:3d} days     " + " ".join(f"{v:6.2f}" for v in row))
```

```console
half-life 600 days    refit every:  never     30     12      5      1
  train on last 480 days       1.36   1.42   1.46   1.47   1.48
  train on last  60 days       1.87   1.95   2.00   2.02   2.03
  train on last  20 days       1.81   1.88   1.93   1.95   1.96
half-life 100 days    refit every:  never     30     12      5      1
  train on last 480 days       0.06   0.18   0.26   0.30   0.32
  train on last  60 days       0.93   1.28   1.51   1.61   1.66
  train on last  20 days       1.13   1.49   1.73   1.82   1.89
half-life 20 days    refit every:  never     30     12      5      1
  train on last 480 days      -0.12  -0.06  -0.01   0.02   0.04
  train on last  60 days      -0.52  -0.10   0.30   0.50   0.63
  train on last  20 days      -0.46   0.16   0.78   1.10   1.31
```

![Three heatmaps for slow, medium and fast drift showing score by training window and refit frequency](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-5.webp)

Three things to notice. In the slow market, frequency barely matters. In the fast market, frequency is everything, but only with a short window: refitting daily on 480 days earns 0.04, on 20 days 1.31. And in the bottom map, a frozen model trained on a short window is the *worst* choice of all, because it bet everything on a pattern that is now gone. **A short window is only safe if you keep moving it.**

The toy flatters short windows. Its model has ten weights, so twenty days is plenty. A boosted tree with 300 features is hungrier, which is one reason the Optiver winner kept all of history.

A middle road is to keep old data and weight it down. ADAM. gave the latest 45 days a weight of 1.5. Patrick Yam, 2nd in Jane Street Real-Time, weighted day $d$ by $(200 + d)/(200 + d_{max})$, so with 1,698 as the last day, day 0 counts for about a tenth of the newest day.

**Assessment.** Treat the window as a parameter to replay, not a belief. If you cannot replay, keep everything and add a mild recency weight: it is the choice that is never terrible. Be careful with "recent is always better", too. In G-Research Crypto, Tom Forbes's [best single model](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions) was a network trained only on data ending more than two years before the live phase.

## Updating trees without starting over

A full fit is slow. Both big tree libraries offer cheaper ways to touch an existing model, and the difference between them is easiest to see on a single tree.

![Three small trees: one with the same splits and a leaf moved from 2.0 to 1.9, one with a new tree appended, one rebuilt from scratch](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-7.webp)

**Refit the leaves.** LightGBM's `booster.refit()` keeps every split and only re-estimates the numbers in the leaves, blending old and new: `new = k * old + (1 - k) * new`. With k = 0.9, a leaf that says 2.0 and would now say 1.0 becomes 0.9 × 2.0 + 0.1 × 1.0 = 1.9. The questions stay the same; the answers shift.

**Add trees.** `lgb.train(init_model=...)` freezes the existing trees and fits extra ones to the errors that remain on recent data. This can capture a new pattern, and can just as easily memorise three days of noise.

**Who used them.** The best account is a [public-board writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462743) from Optiver Close whose authors most likely finished 5th. They ran both methods in a blend with CatBoost, and warned that adding trees "requires highly specific parameter tuning". They gave no ablation. m-nagao, 251st in Two Sigma News, tried leaf refitting years earlier, one day of stocks at a time. In Jane Street, [MJeremy posted a daily `refit` demo](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554934) with a decay of 0.95, then reported that one day of data at a time did not look optimal.

**Mostly, it disappointed.** The failures are consistent enough to be a finding:

- The 65th-place Optiver team found `refit` moved predictions too much even with a high decay, while extra trees hardly moved them at all.
- One commenter under the Optiver post said both methods "destroyed the LB performance", even with only five extra trees.
- In Jane Street, Ethan, from the winning team, tried adding CatBoost trees and [saw no benefit](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544). JM mixed in old data, which improved validation but only slightly the leaderboard.

**Why it is hard.** A boosted model is a chain. Tree 500 was fitted to the errors left by trees 1 to 499. Shift all the leaves at once and those relationships loosen. And appended trees see only a thin slice of data, so they must be few and weak to be safe, which also makes them nearly useless.

**Assessment.** For trees, a full retrain is the better use of effort. It is slower, but it behaves like the thing you validated. If you must patch, refit on weeks of data and not a day, and replay it first.

## Splitting a retrain across calls

Jane Street Real-Time added a constraint: about one minute per call. A full CatBoost fit takes longer. Many concluded that trees could not learn online at all.

HAO found the way around it, and [posted the code](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544). A boosted model is a running sum of small trees. So stop after 300 of the 1,500, save the current prediction for every training row, and pass it to the next call as a starting *baseline*. After five calls the model is complete, and the old one kept answering in the meantime.

![Five bars growing from 300 to 1,500 trees over five calls, each adding 300 on top of the carried part](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-8.webp)

Does chopping change the result? With plain squared-error boosting it does not, at all:

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
X = rng.normal(size=(4_000, 10))
y = 0.3 * X[:, 0] * X[:, 1] + 0.2 * np.sin(2 * X[:, 2]) + rng.normal(size=4_000)

def grow(baseline, n_trees, lr=0.03, depth=5):
    """Boost n_trees on squared error, starting from an existing prediction."""
    current, trees = baseline.copy(), []
    for _ in range(n_trees):
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y - current)
        current += lr * tree.predict(X)
        trees.append(tree)
    return current, trees

one_go, trees = grow(np.zeros(len(y)), 100)
print(f"one call: {len(trees)} trees")

carried, model = np.zeros(len(y)), []
for api_call in range(1, 6):                    # each pass fits inside one predict() call
    carried, new = grow(carried, 20)            # resume from the carried predictions
    model += new
    print(f"call {api_call}: +{len(new)} trees, {len(model)} so far")

print(f"largest difference in predictions: {np.abs(one_go - carried).max():.1e}")
```

```console
one call: 100 trees
call 1: +20 trees, 20 so far
call 2: +20 trees, 40 so far
call 3: +20 trees, 60 so far
call 4: +20 trees, 80 so far
call 5: +20 trees, 100 so far
largest difference in predictions: 0.0e+00
```

With row sampling or other randomness switched on, the two versions would differ slightly, but not in quality.

His second trick was to **use fewer rows**. Neighbouring rows within a day are nearly copies of each other. Half of the rows from the last 600 days scored 0.0177 on average over three periods, against 0.0175 for all of them. That halves the fitting time for free. The full recipe, with 180 features and a refit every 7 days, reached above 0.008 on the public board, high for trees in that contest.

Amedeo Biolatti [adapted the idea](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556627) to LightGBM with a callback that stops when a time budget runs out, but could not submit it before the deadline.

**Assessment.** An elegant piece of engineering that applies to any system with a short response limit: do the slow work in slices between requests, and swap the finished model in at the end. For the contest itself it came second to neural networks. HAO's own networks were well ahead, and blending trees in [added little](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/553561) once they passed 0.01.

## Gradient updates: how much data per step

Neural networks do have a "continue a little" button. Compute the error on new data, take a small step. This is why networks took over once the API began revealing all of yesterday every morning.

But "we update daily" hides very different habits. Here is what teams fed the model in Jane Street Real-Time, by final rank.

| Rank | Data per update | Passes | Step size |
| --- | --- | --- | --- |
| 2nd, [Patrick Yam](https://www.youtube.com/watch?v=lfzzPZZyzjE) | yesterday | 3 steps | not stated |
| 8th, [Grigoreva](https://github.com/evgeniavolkova/kagglejanestreet) | yesterday | 1 step | 0.0003 |
| 14th, [AttentionIsAllWeNeed](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701) | last 15 days | about 2 | 0.00001 |
| 15th, [snehal](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556541) | last 7 days | 1 | 0.0001 |
| 58th, [Lecheng Yan and team](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) | yesterday plus random older rows, up to 300,000 | 5 | 0.0001 |
| 85th, [NTTDATA](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556558) | new rows plus as many random old ones | 1 | not stated |
| 162nd, [MAX ~ zeroday](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/max-abhi-private-lb-162nd-solution) | last 3 to 4 days, plus some old data | 10 | 0.00001 |

![A grid with one row per team and one column per day back, showing which days each team feeds into an update and which add random old rows](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-9.webp)

### A disagreement, and what resolves it

These teams contradict each other. Yam tested adding the two previous days and it got worse. NTTDATA said new data alone "did not work well". snehal found that a single step on the newest day "barely helped". Grigoreva took a single step on the newest day and it was the best thing she did.

They are all describing the same machine at different settings. The toy below is a small network in a market with three kinds of day. Each day shows only one kind, so a model that studies today too hard forgets the other two. That is *catastrophic forgetting*. The standard cure is *replay*: mix random old rows into each update.

```python
import numpy as np, torch
torch.set_num_threads(1)

def day(w, g, n=300):
    X = torch.randn(n, 8, generator=g)
    regime = torch.randint(0, 3, (1,), generator=g).item()   # each day shows ONE of 3 regimes
    X[:, 7] = float(regime)
    y = (X[:, :7] @ w[regime]) + torch.randn(n, generator=g)
    return X, y

def run(steps, lr, replay, seed):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    w = 0.25 * torch.randn(3, 7, generator=g)
    hist = [day(w, g) for _ in range(150)]
    net = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    HX, Hy = torch.cat([h[0] for h in hist]), torch.cat([h[1] for h in hist])
    for _ in range(600):
        i = torch.randint(0, len(Hy), (1024,), generator=g)
        opt.zero_grad(); ((net(HX[i])[:, 0] - Hy[i]) ** 2).mean().backward(); opt.step()
    sse = sst = 0.0
    for _ in range(120):
        w = 0.995 * w + (1 - 0.995**2) ** 0.5 * 0.25 * torch.randn(3, 7, generator=g)
        X, y = day(w, g)
        with torch.no_grad(): p = net(X)[:, 0]
        sse += ((y - p) ** 2).sum().item(); sst += (y ** 2).sum().item()
        if steps:
            opt = torch.optim.Adam(net.parameters(), lr=lr)      # fresh optimiser each day
            for _ in range(steps):
                Xb, yb = X, y
                if replay:
                    i = torch.randint(0, len(Hy), (replay * len(y),), generator=g)
                    Xb, yb = torch.cat([X, HX[i]]), torch.cat([y, Hy[i]])
                opt.zero_grad(); ((net(Xb)[:, 0] - yb) ** 2).mean().backward(); opt.step()
        HX, Hy = torch.cat([HX, X]), torch.cat([Hy, y])
    return 1 - sse / sst

for name, a in [("frozen", (0, 0, 0)), ("new day only, 3 steps, lr 1e-3", (3, 1e-3, 0)),
                ("new day only, 30 steps, lr 3e-3", (30, 3e-3, 0)),
                ("equal replay, 30 steps, lr 3e-3", (30, 3e-3, 1)),
                ("equal replay, 3 steps, lr 1e-3", (3, 1e-3, 1)),
                ("5x replay, 30 steps, lr 3e-3", (30, 3e-3, 5))]:
    print(f"{name:34s} R2 = {np.mean([run(*a, s) for s in range(8)]):+.3f}")
```

```console
frozen                             R2 = +0.169
new day only, 3 steps, lr 1e-3     R2 = +0.245
new day only, 30 steps, lr 3e-3    R2 = +0.156
equal replay, 30 steps, lr 3e-3    R2 = +0.235
equal replay, 3 steps, lr 1e-3     R2 = +0.204
5x replay, 30 steps, lr 3e-3       R2 = +0.220
```

Read it as two pairs. With **big** updates, new data alone (0.156) is worse than never updating (0.169), and replay rescues it (0.235). With **small** updates, replay *hurts* (0.204 against 0.245), because it dilutes the news while there was little forgetting to prevent. So replay is a brake. You need it if you drive fast. NTTDATA and Yam can both be right.

This is synthetic, so take the pattern and not the numbers.

**Assessment.** Start where the two highest-ranked documented solutions started: yesterday only, one to three steps, small rate. It is the simplest design, the cheapest, and it needs no storage. Move to a sliding window or replay if your model needs several passes to notice anything. snehal later found a further variant that beat his own: train on the last 56 days, once every 8 days, for about +0.0012. Each day is still seen seven times, but every step averages over more days.

### Step size decides whether it helps at all

In September 2026 Charles Weill [rebuilt Yam's method](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/742687) and tested the rate directly. Frozen scored 0.0194 on his development window. At a rate of 0.0001, updates lifted it to 0.0241. At 0.0005 they pushed it *down* to 0.0176. A factor of five separates "best idea in the contest" from "worse than nothing".

Forum reports from the time show the extreme end. One competitor went from 0.0045 with a pretrained model to [-0.21 with updates](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/549746), "like the model just loses its pretrained weights".

**Assessment.** The rate that trained the model is usually too high for updating it. snehal and Yan's team both dropped to a tenth of the original. Search at least two factors of ten *below* the training rate before deciding the idea fails.

### Reset the optimiser

Adam, the usual training algorithm, remembers a running average of past gradients. Should that memory survive from day to day?

leo, 7th, found that [creating a new optimiser every day](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556541) beat keeping one alive by about 0.001. Yam found that loading the state left over from offline training was "much worse". Grigoreva's code also builds a new one each day. Yam went a step further and shortened Adam's memory, with beta values of 0.8 and 0.95 where the defaults are 0.9 and 0.999.

*Why?* Adam divides each step by the recent size of the gradients. After weeks of training, that size describes a batch and a phase of learning that no longer exist. A fresh start means the first step has a predictable size, roughly the learning rate itself.

**Assessment.** Cheap, and three strong teams agree on it. But Weill's rebuild, at a small rate, saw almost no difference (0.02395 with the reset, 0.02405 without). So test it; do not expect a miracle.

### Beware of normalisation layers

Batch normalisation keeps running averages of its inputs, and it updates them whenever the model is in training mode. With PyTorch's default momentum of 0.1, five passes over one odd day leave only ${0.9^5 = 0.59}$ of the old average. Thirty passes leave 4%. The model's sense of "normal" has been replaced by one Tuesday.

A competitor called gezi hit this: updates on a batch-norm model gave [a local score near -0.78](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555919). HAO replied that every kind of normalisation layer failed for him, and layer normalisation was merely the least bad. Ahmet Erdem reported the opposite for his model. The practical advice from the thread was to freeze those layers during updates.

**Assessment.** Not a law, but a prime suspect. If online learning wrecks a network that validates well offline, switch the normalisation layers to evaluation mode first and see. For a related reason snehal chose GELU over ReLU: a ReLU unit that dies can never be revived by later updates.

## Letting answers in as features

You can use fresh answers without touching a single weight. Put them in the inputs.

- **Optiver Close.** Clash Royale's lagged targets, one to three days back for the same stock and second, were worth -0.005 in cross-validation. Periodic refitting was worth -0.006. Nearly the same size.
- **Mitsui.** Lagged labels were the most used signal of the contest. Sixth place blended the last known answer into the forecast, 8th fed the four-day-old label to its network, and a [self-reported 25th place](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/25th-place-silver-mitsui-commodity-prediction) called lag blending its biggest gain. Details are in the [Mitsui post](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions).
- **Two Sigma Financial Modeling.** No answers were served, but part of the target could be [recovered from two feature columns](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions). Team Rocket (12th) refitted a small Ridge on it every 100 steps. It got 5% of the blend, and Giba said of its effect that "it's not that much".

**Why it works.** A model with the input "yesterday's error level" can have a fixed rule and still adapt, because the input moves. It is the same reason a thermostat does not need reprogramming in winter.

**Assessment.** Try this first. It is the safest form of adaptation there is: no training code runs live, so nothing can diverge. Its limit is that the *rule* stays frozen. When the rule itself drifts, as it seems to in Jane Street, features alone are unlikely to be enough.

## Fresh data without any learning loop

Two contests offered a cheaper path.

**The refilled file.** In Ubiquant, `supplemental_train.csv` was replaced after the deadline with the period used for the public board. A notebook that trains when it runs therefore got newer data for free. Four of the top solutions used it. The winners' entry without it (which also differed in models and features) scored 0.1158 against 0.1270. See the [Ubiquant post](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions).

**The unscored gap.** In Optiver Close and Jane Street Real-Time, the API also serves days between the training file and the scored period. They are real data with real answers. The 23rd-place Optiver team had no online learning at all, but found that a model [trained with the gap data](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485993) beat the one without. Grigoreva's daily updates run over the unscored rows too, so her model reaches the first scored day already current.

**Assessment.** This is the "first retrain" from hyd's table, with most of the danger removed. If a full online pipeline is beyond your time budget, do this one thing.

## The budget: time and memory

Every live contest gives you a fixed number of hours for months of data. Updates compete with predictions for it.

![Two bars to scale: one day at 58.1 seconds of predicting and 3.6 seconds of updating, and 5.5 of 9 hours used over about 320 days](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-10.webp)

Grigoreva's numbers show the balance for a network. One prediction took 0.06 seconds, and a day has 968 of them: 58.1 seconds. The update took 3.6. So a day costs 61.7 seconds, and roughly 320 days cost about 5.5 of the 9 hours. **Learning is 6% of the bill; predicting is 94%.** To afford more learning, make prediction faster. Yam did exactly that by storing the GRU's memory between steps and running all 17 models in one batched operation.

For trees the balance flips, because each full fit is slow and gets slower as history grows. Here is a guard that every notebook with scheduled retraining should contain. Before each fit, it asks whether there will still be time to finish predicting.

```python
LIMIT = 540.0              # minutes the notebook may run
PREDICT = 6.0              # minutes to predict one live day (invented)
DAYS, EVERY = 60, 12

def fit_minutes(day):
    return 35.0 + day / 6  # history grows, so every retrain is a bit slower

def run(guard):
    clock, done, skipped = 0.0, [], []
    for day in range(DAYS):
        if day % EVERY == 0:
            still_to_predict = (DAYS - day) * PREDICT
            finish_if_we_train = clock + fit_minutes(day) + still_to_predict
            if guard and finish_if_we_train > 0.97 * LIMIT:
                skipped.append(day)          # keep yesterday's model, stay alive
            else:
                clock += fit_minutes(day)
                done.append(day)
        clock += PREDICT
    return clock, done, skipped

for guard in (False, True):
    clock, done, skipped = run(guard)
    verdict = "FAILED, no score" if clock > LIMIT else "scored"
    print(f"guard={guard!s:5}  {clock:.0f} of {LIMIT:.0f} min  retrained on days {done}  skipped {skipped}  -> {verdict}")
```

```console
guard=False  555 of 540 min  retrained on days [0, 12, 24, 36, 48]  skipped []  -> FAILED, no score
guard=True   512 of 540 min  retrained on days [0, 12, 24, 36]  skipped [48]  -> scored
```

The numbers are invented, but the story is hyd's. His winning notebook ran short of time at the last update. Because it was written to skip training past a time threshold, it did four retrains and not five, and still won. He estimated the fifth would have brought him to about 5.400.

**Memory is the other wall.** Joining new rows to old ones usually holds two copies of the data for a moment. hyd stored one file per day and filled a single preallocated array day by day, so the peak stayed near one copy. By my arithmetic, 481 days × 200 stocks × 55 steps × 300 features as 4-byte numbers is about 6.3 GB, and twice that is a different machine. He believed this is why he could keep 300 features when others doing online learning stopped near 200. Pranzo solved the same problem by dropping the first 100 days.

**Assessment.** Decide the number of retrains first, then the number of features. Most teams did it the other way round and found out at the deadline.

## Who did what

![Matrix of fifteen solutions by five techniques: scheduled retraining, daily gradient updates, leaf refits or added trees, old data mixed in, and a frozen part](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-11.webp)

Two blocks stand out. The Optiver rows sit under scheduled retraining and the Jane Street rows under daily gradient updates. The model family explains most of it: trees led in one contest and networks in the other. Daniel FG, 6th in Optiver Close with a pure network on 36 features, [updated daily](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486040) even there.

One team stands apart from everyone. ponythewhite, 10th in Jane Street Real-Time, said his transformer had no separate training phase at all. It starts empty and reads history one day at a time, one step per day, and the live period is simply more of the same. **Assessment:** the most consistent design of all, since training and live operation are the same process, and by his account a heavy engineering effort to keep stable.

## Telling a real gain from a calm market

Lonnie, 15th in Mitsui, retrained three neural networks every 7 days on newly revealed answers. Each new batch of models joined the ensemble, and the weighting favoured recency (0.9) over past performance (0.1). The three successive scores were 0.134, 0.110 and 0.445. The [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) reads the last jump as proof that continuous training adapted to the market.

Now look at 89th place. SangSong submitted [the average historical rank of each target](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution): one fixed answer, repeated every day, no inputs, no learning. The successive scores were -0.273, 0.171 and 0.387.

![Two lines over three successive Mitsui scores: a retrained ensemble and a constant answer that never changes, both ending much higher](/imgs/blogs/kaggle-market-online-learning-in-the-live-phase-12.webp)

The model that could not learn anything rose by 0.66. The one that kept learning rose by 0.31. The final period was simply kinder to almost everybody. This does not show that Lonnie's retraining was useless. It shows that **a score that rises over time is not evidence for online learning.** The only valid comparison is the same model, over the same days, with updates on and off. hyd, Grigoreva and HAO published that comparison. In Mitsui I found nobody who did, and [one competitor reported](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/606728) that updating did worse for him on the public data.

**Why Mitsui may differ.** Jane Street gives a network tens of thousands of new rows every day. Mitsui gives one new day with 424 related targets. Seven of those are not much to learn from.

## What did not work

- **Crashing on real data.** The 30th-place Optiver team had updates that worked on the public period and [failed as soon as the live data began](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462650). They never located the bug. Among the things they list: stocks missing from some steps, and days without exactly 55 of them. A commenter fixed a similar crash by forcing the answer column to numbers with `pandas.to_numeric(..., errors="coerce")`. They shipped a frozen model instead and still won silver.
- **Depending on live training alone.** Lonnie's second pipeline was lighter and scored better in the first two rounds (0.196 and 0.357, against 0.134 and 0.110). In the third it died. The writeup blames growing memory and the absence of any saved base model to fall back on.
- **Debug code left in.** One Hull Tactical entrant found that a shorter retraining window gave [a good boost in backtests](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043), left the work to the last day, forgot to comment out debug cells, and saw those submissions fail.
- **Updating on one day of a slow target.** One day of stocks is one market outcome repeated many times. m-nagao's 2018 attempt refitted leaves on exactly that.
- **Choosing the model before choosing the update.** Without updates, a plain MLP beat Grigoreva's GRU. With them the order reversed. If you will update live, compare candidates *with updates on*.
- **Believing a quiet validation window.** Covered above, and worth repeating, since it is the most respectable way to be wrong.

## A decision guide

| Your situation | Do this |
| --- | --- |
| No answers revealed during the live phase | Freeze the model, train on everything at the end, add features that adapt |
| Trees, answers revealed, long time limit | One full retrain at the start of the scored period, then every 10 to 20 days if time allows |
| Trees, about one minute per call | Split the fit across calls and sample half of the rows |
| Neural network, thousands of new rows a day | One to three small steps on yesterday, fresh optimiser each day |
| Neural network that needs many passes | Sliding window of 7 to 15 days, or mix in old rows |
| Few new rows, long target | Use lagged answers as features; retrain rarely or not at all |
| Little time left before the deadline | Train once on the unscored gap data and stop there |

And whatever you choose, four safeguards:

1. **Keep the old model until the new one is ready**, and return to it if a fit fails.
2. **Wrap every update** so that an exception costs you one update and not the whole submission.
3. **Check the clock before each fit**, counting the predictions still to come.
4. **Submit one frozen entry.** You normally have two final submissions. A frozen twin protects you from your own pipeline.

## What does not transfer to a real trading desk

- **Nobody can intervene in a Kaggle notebook.** On a desk, a retrained model is checked against the old one before it trades, and a person can roll it back. Automatic, unreviewed daily updates are a product of the locked-code format.
- **Answers are clean and punctual here.** In production, labels arrive late, get corrected, and depend on your own trading.
- **Turnover is free.** A model that changes its mind every day trades more. No metric in these contests charges for that.
- **Retraining on your own impact.** If your orders move prices, tomorrow's training data contains you. Kaggle predictions move nothing.

What does transfer is most of the rest: measure decay before choosing a schedule, replay history through the exact production loop, keep a fallback, tune the update as carefully as the model, and compare it with a frozen twin. Those habits cost little and are rarer than they should be.

## References

Ranks are final private-leaderboard ranks unless marked as self-reported; scores are as stated by each author. Toy results are mine.

**Competitions**

- [Optiver retraining poll](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579)
- [Frozen against online scores by period](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554730)
- [Online learning, V. Shlepov](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/549746)
- [Batch norm and online learning](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555919)
- [Daily LightGBM refit demo](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554934)
- [HAO on blending trees](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/553561)
- [Is online learning possible in Mitsui?](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/606728)
- [Hull Tactical pre-deadline writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043)

**Optiver Trading at the Close writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | hyd | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) |
| 5th (likely) | Public-board post | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462743) |
| 6th | Daniel FG | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486040) |
| 9th | ADAM. | [code](https://github.com/ChunhanLi/9th-kaggle-optiver-trading-close) |
| 14th | Clash Royale | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/clash-royale-14th-place-solution-for-the-optiver-t) |
| 15th | O Yuksel | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/o-yuksel-15th-place-solution) |
| 20th | Andrea Pranzo | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487276) |
| 23rd | No online learning | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485993) |
| 30th | Crashed updates | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462650) |
| 34th | Single LightGBM | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486228) |
| 65th | Rejected updates | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/481600) |

**Jane Street Real-Time writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 2nd | Patrick Yam | [talk](https://www.youtube.com/watch?v=lfzzPZZyzjE) |
| 2nd, rebuilt | Charles Weill | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/742687) |
| 8th | Evgeniia Grigoreva | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) · [code](https://github.com/evgeniavolkova/kagglejanestreet) |
| 9th | HAO LI | [online CatBoost](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544) |
| 14th | AttentionIsAllWeNeed | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701) |
| 15th | snehal | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556541) |
| 18th | shiyili | [synthetic test set](https://www.kaggle.com/code/shiyili/js24-rmf-submission-api-debug-with-synthetic-test) |
| 58th | Lecheng Yan and team | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) |
| 85th | NTTDATA | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556558) |
| 162nd | MAX ~ zeroday | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/max-abhi-private-lb-162nd-solution) |
| 941st | Amedeo Biolatti | [LightGBM notes](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556627) |

**Mitsui writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 15th | Lonnie | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) |
| 25th (self-reported) | Halil İbrahim Akça | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/25th-place-silver-mitsui-commodity-prediction) |
| 89th (self-reported) | SangSong | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution) |

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Jane Street Real-Time](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [Mitsui Commodity](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions)
- [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions)
- [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions)
- [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions)
- [Validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up)
