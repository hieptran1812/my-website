---
title: "Optiver Realized Volatility: the competition that was won by un-shuffling time"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Every published solution writeup from Kaggle's Optiver Realized Volatility Prediction: nyanp's tick-size price recovery, time ordering and nearest-neighbour features, the ablation table that prices each piece, the runners-up who published, the neural nets, and the bugs and stock splits that moved people thousands of places."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "volatility", "order-book", "feature-engineering", "lightgbm", "nearest-neighbors", "data-leakage"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 28
---

> **TL;DR.** Optiver asked 3,852 teams to predict how much a stock's price would shake over the next 10 minutes, given the order book of the previous 10. The host shuffled the time windows so nobody could use one window to predict another. The winner, nyanp, undid most of that: recover real prices from the one-cent tick, order the windows with t-SNE, and average the features of similar windows. Their own late-submission ablation says a single LightGBM with those neighbour features scores 0.19699 (first place), and the same model without them scores 0.22492 (1,358th). Only three of the top 10 published a writeup, and this post covers all 21 writeups I could find.

![One 10-minute window of prices that you can see, followed by a hidden 10-minute window whose realized volatility you must predict](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-1.webp)

The figure above is the whole game. You get the left half. You owe a single number about the right half, roughly 150,000 times. It sounds like a time-series problem, and the twist that decided the leaderboard is that the host had taken the time series away. This post is part of the market-prediction series; the [series opener on how these competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) covers the submission API and live forecasting phases in general.

## The game in plain words

A few terms first, because everything else depends on them.

An **order book** is the list of resting offers for a stock. A **bid** is an offer to buy, an **ask** is an offer to sell, each with a price and a size (number of shares). The best bid and best ask are the two prices closest to each other. A **trade** happens when someone crosses that gap.

The **weighted average price** (WAP) is a fairer "current price" than the last trade. It leans towards the side with less size:

$$\text{WAP} = \frac{\text{bid price} \times \text{ask size} + \text{ask price} \times \text{bid size}}{\text{bid size} + \text{ask size}}$$

A **log return** is $\log(\text{WAP}_t / \text{WAP}_{t-1})$. **Realized volatility** (RV) is the square root of the sum of squared log returns over a window. It measures how much the price moved around, regardless of direction. A stock that drifts 1% smoothly has a small RV. One that ticks up and down all the time has a large one.

The task, per the competition's [overview page](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction): for each pair of `stock_id` and `time_id`, predict the RV of the next 10 minutes from the previous 10 minutes of book and trade data. There were about 112 stocks and about 3,830 `time_id` values in training.

The data:

| File | Content | Note |
| --- | --- | --- |
| `book_train.parquet` | 1-second snapshots of the top two bid and ask levels with sizes | prices are **normalized** per window |
| `trade_train.parquet` | per-second average trade price, size, order count | sparse compared with the book |
| `train.csv` | the target RV per `(stock_id, time_id)` | about 112 by 3,830 rows |

Two details in that table matter enormously. Prices are normalized, so you do not know whether a stock trades at 40 dollars or 3,000. And `time_id` is "not necessarily sequential but consistent across all stocks". The host shuffled time on purpose. Window 5 and window 6 are unrelated in calendar time, but window 5 for stock A and window 5 for stock B are the same moment.

## The metric, with a worked number

The score is **root mean square percentage error** (RMSPE), lower is better:

$$\text{RMSPE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}\left(\frac{y_i - \hat{y}_i}{y_i}\right)^2}$$

The division by $y_i$ is the whole personality of this metric. Take three rows with true volatility 0.0010, 0.0040 and 0.0200, and miss each one by exactly 0.0002. The relative errors are 20%, 5% and 1%. Their squares are 0.04, 0.0025 and 0.0001. The mean of the squares is about 0.0142, so RMSPE is about 0.119.

![The same absolute miss of 0.0002 on three volatility levels gives relative errors of 20 percent, 5 percent and 1 percent](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-2.webp)

The calmest row supplies 94% of the squared error. So a good model cares most about quiet windows, and a window that suddenly goes from wild to quiet is a disaster for it. Most teams trained squared error with sample weight $1/y^2$, which is the same objective written another way (noted in [the worst-buckets thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/271920)).

## Data, validation and the shake-up

This was a **code competition** with a **forecasting phase**: your notebook was submitted, then re-run months later on data that did not exist yet.

- Training data was released on 2021-06-28. Final submissions closed on 2021-09-27.
- The public leaderboard scored a held-out historical period, padded with filler rows.
- The private leaderboard scored roughly three months of new market data. The host states that public and private have zero overlap.
- The competition ended on 2022-01-10, with the leaderboard updating about every two weeks until then.

![Timeline from training data ending March 2021, through the September submission deadline, to three months of live scoring ending January 2022](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-3.webp)

Three consequences follow. First, cross-validation (CV, your own offline estimate of the score) had to stand in for a future you could not see. Second, the public leaderboard was noisy, and top public scores near 0.183 ended up far below typical private scores near 0.195. Third, your code had to survive events that were not in any file you had: a missing stock, a stock split, a trading halt. Each of those appears below with a named victim.

### The final top 10

Ranks and scores are the final private leaderboard.

| Rank | Team | Private RMSPE | Writeup |
| --- | --- | --- | --- |
| 1 | nyanp | 0.19548 | yes |
| 2 | YoonSoo | 0.19720 | no writeup |
| 3 | Eduardo Peynetti | 0.19883 | no writeup |
| 4 | [PKSHA]life is volatile | 0.19899 | yes |
| 5 | jiebao | 0.19905 | no writeup |
| 6 | Light | 0.19960 | no writeup |
| 7 | Michael Poluektov | 0.20013 | yes |
| 8 | Hantian Zheng | 0.20126 | no writeup |
| 9 | 冯博小迷弟&KT | 0.20238 | no writeup |
| 10 | keks | 0.20418 | no writeup |

Tenth place is 0.20418 and eleventh is 0.21018. There is a cliff right after the top 10, and it is about the size of the neighbour-feature gain described next. I do not know what the seven silent teams did, and I will not guess.

## 1st place: nyanp, nearest neighbours in shuffled time

nyanp's [first-place writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors) and [public notebook](https://www.kaggle.com/nyanpn/public-2nd-place-solution) (they were second on the public board) describe three things: time-series cross-validation built by reverse engineering the order of `time_id`, nearest-neighbour aggregation features ("boost from 0.21 to 0.19"), and a blend of LightGBM, an MLP and a 1D-CNN. nyanp says they had never analysed financial data before.

The pipeline runs in this order: recover real prices, order the windows, build about 600 features of which 360 are neighbour features, then train three model families inside the submission notebook.

### Step 1: the one-cent tick gives back the price

US stocks move in steps of at least one cent. The host divided every price in a window by a reference price, so one cent becomes a small, stock-specific number: the smallest gap between two distinct normalized prices. Divide 0.01 by that gap and you have the reference price back.

nyanp's code is three lines:

```python
def calc_price_from_tick(df):
    tick = sorted(np.diff(sorted(np.unique(df.values.flatten()))))[0]
    return 0.01 / tick
```

![A ruler of normalized prices whose smallest gap of 0.00005 equals one cent, giving a real price of 200 dollars](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-4.webp)

In the figure the smallest gap is 0.00005, so the stock trades around $0.01 / 0.00005 = 200$ dollars. It works even if no two consecutive seconds differ by one cent, as long as *some* pair of observed prices in the 10 minutes does. nyanp makes this point in a comment under the writeup.

The idea was not theirs. It came from a forum post (discussion 256725) by an account that was later deleted, as the 7th place writeup records.

**Assessment.** This is a data leak in the plain sense: a property of the preprocessing reveals what the preprocessing was meant to hide. It costs almost nothing to run. It would not exist on a real desk, where you already know the price.

### Step 2: put the windows back in order

Now you have a table with one row per `time_id`, one column per stock, and a real price in each cell. Prices move slowly over months, so windows that are close in calendar time have similar rows. nyanp scaled each column to 0 to 1 and ran **t-SNE** (a method that places similar points near each other) down to **one** dimension, with perplexity 400 and 2,000 iterations. Sorting by that single coordinate gives a time order. The direction is ambiguous, so they fixed it with one known stock: id 61, identified as AMZN, whose price rose over the period.

![Recovered price of one stock is a scatter under shuffled time_id and becomes a smooth path after one-dimensional t-SNE ordering](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-5.webp)

nyanp checked the result against real market data from yfinance and found that training covered 2020-01-01 to 2021-03-31. They credit the t-SNE idea to a [notebook by Stas Sl](https://www.kaggle.com/stassl/recovering-time-id-order?scriptVersionId=71499310), and mention that a follower pointed out the problem can also be posed as a travelling salesman problem.

The writeup counts 443 trading days and 3,833 windows, about 8.65 per day, and from that guesses the host cut the middle of each day (10:30 to 15:00) into 30-minute buckets. The day count looks wrong: those dates span only 456 calendar days, and I count 314 US trading days, or about 12.2 windows per day. That average cannot fit nine slots a day, but it does fit 30-minute buckets across nearly the whole session, which has 13. Both versions are guesses. The important implication if the 30-minute spacing is right: shortly after a window's target ends, the next window's features begin.

What the order was used for:

- **Time-series CV.** Four folds, each validating on 10% of the data, always forward in time. They report "good enough (though not perfect)" agreement with the leaderboard.
- **Adversarial validation.** Train a classifier to tell early rows from late rows; whatever it relies on is drifting.
- **Not as a feature on test.** t-SNE gave no guarantee of ordering unseen windows correctly, so test predictions never depended on it directly.

**Assessment.** The restraint in the third bullet is the best engineering decision in the writeup. The order is valuable for measurement and risky as an input, and nyanp kept it on the measurement side.

### Step 3: nearest neighbours, the core

Volatility clusters. A market that is jumpy now was probably jumpy half an hour ago and will probably be jumpy half an hour from now. So for each `(stock, time_id)`, find the N most *similar* windows and average their features, including their RV. nyanp used N of 2, 3, 5, 10, 20 and 40, several distance measures, and also neighbours across stocks. They even stacked the two, for example the average tau (a trade-count feature) of 20 similar stocks across the 5 closest windows.

![One target cell in a time by stock grid borrows realized volatility from its most similar time windows and most similar stocks](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-6.webp)

Note what "similar" means here. It is not "adjacent in the recovered order". It is closeness in price, volatility or trade size, so it works on test rows too, as long as the whole test set arrives in one batch. That is why all training ran inside the submission notebook: the test rows had to be present to be neighbours.

The seven neighbour definitions, from their [ablation thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/302626):

| # | Search across | Measured by | Distance | N |
| --- | --- | --- | --- | --- |
| 1 | time_id | real price | Canberra | 2 to 40 |
| 2 | time_id | real price | Mahalanobis | 2 to 40 |
| 3 | time_id | volatility | Manhattan | 2 to 40 |
| 4 | time_id | trade size | Canberra | 2 to 40 |
| 5 | time_id | trade size | Mahalanobis | 2 to 40 |
| 6 | stock_id | real price | Manhattan | 10, 20, 40 |
| 7 | stock_id | volatility | Manhattan | 10, 20, 40 |

**Why it beat rank 2.** I cannot say what YoonSoo did. What nyanp's numbers do say is that their margin over second place (0.19548 against 0.19720, a difference of 0.00172) is smaller than what any one of several pieces contributes.

### The ablation: what each piece is worth

After the competition, nyanp re-ran variants as late submissions, all with a single LightGBM. This is the most useful table the competition produced.

| Neighbours used | CV scheme | Private RMSPE | Rank it would get |
| --- | --- | --- | --- |
| none | GroupKFold | 0.22492 | 1,358 |
| volatility only | GroupKFold | 0.21135 | 12 |
| trade size only | GroupKFold | 0.20798 | 10 |
| volatility and size (no tick-size leak) | GroupKFold | 0.20367 | 9 |
| real price only | GroupKFold | 0.19999 | 7 |
| all three | GroupKFold | 0.19734 | 2 by the rank column |
| all three | time-series | 0.19699 | 1 |

All numbers are from nyanp's writeup. GroupKFold means folds split by `time_id` without regard to order.

![Seven ablation bars falling from 0.22492 with no neighbour features to 0.19699 with all neighbour types and time-series validation](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-7.webp)

Read it from the top. Neighbour features are worth $0.22492 - 0.19699 = 0.02793$, which is the difference between 1,358th and 1st. The price leak matters, but less than people assume: dropping it (row 4) costs $0.20367 - 0.19734 = 0.00633$ and still finishes 9th. Time-series CV is worth only 0.00035 in this comparison, though its real value was steering three months of decisions, which a late rerun cannot measure.

One wrinkle: the thread gives the "all three, GroupKFold" score as #1 in one table and #2 in another. 0.19734 is worse than YoonSoo's 0.19720, so #2 is consistent with the leaderboard.

A second table splits by axis. Stock-to-stock neighbours alone score 0.22018, window-to-window alone 0.19948, both 0.19734. The information is in the other *windows*.

### Feature processing and models

Adversarial validation showed that aggregates of `order_count` and total book volume changed a lot over time, so nyanp replaced them with **ranks within the same window**, and applied `log1p` to skewed features. They admitted this did little on the public board and was insurance. The late ablation agrees: removing rank normalization moves the score from 0.19699 to 0.19708. They suggest why: the dominant features were short-range neighbours of volatility, which already track any long-term shift.

The models were LightGBM, an MLP, and a simplified version of the 1D-CNN from a Mechanisms of Action second-place solution. The NNs were unstable, so they trained 10 seeds and kept the best 5 by validation. (The ablation describes the final ensemble as 5 LightGBMs, 3 CNNs and 3 MLPs.)

| Model | Public | Private |
| --- | --- | --- |
| 1 LightGBM | not reported | 0.19699 |
| 5 LightGBM | 0.18506 | 0.19675 |
| 3 CNN | 0.18495 | 0.19644 |
| 3 MLP | 0.18523 | 0.19772 |
| Full ensemble | 0.18324 | 0.19545 |

**Assessment.** The ensemble buys 0.00154 over one LightGBM. nyanp's own conclusion is the right one: feature diversity mattered more than model diversity. There was no compute trick here. The one constraint that shaped the design was fitting all training into the notebook, which is also why TabNet was dropped as too slow.

### What nyanp tried that failed

Domain features such as beta, TabNet (not bad, too slow), an NN trained on the residual (target minus current RV), and dimensionality-reduction features. Ideas they had no time for: a 300-second sub-window model, raw-sequence LSTMs and RNNs, and an autoencoder. The first of those is exactly what the 4th place team built.

### A runnable toy

The mechanism is small enough to reproduce on synthetic data. The script below invents 40 stocks and 600 windows sharing a slow volatility regime, normalizes and shuffles them as the host did, then recovers the price, orders the windows and tests neighbour features with a linear model fitted directly on RMSPE.

```python
import numpy as np
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(0)
T, S, N = 600, 40, 100          # buckets, stocks, price samples per 10 minutes

# Hidden truth: one slow market volatility regime shared by all stocks.
logv = np.zeros(T)
for t in range(1, T):
    logv[t] = 0.97 * logv[t - 1] + 0.12 * rng.standard_normal()
base = rng.uniform(0.0015, 0.004, S)          # per-stock volatility level
price = rng.uniform(40, 300, S)               # real dollar prices

books, rv_now, rv_next = [], np.zeros((T, S)), np.zeros((T, S))
first = np.zeros((T, S))
def window(p, vol):
    r = vol / np.sqrt(N) * rng.standard_normal((N, S))
    return p * np.exp(np.cumsum(r, axis=0))
def rv(path):
    return np.sqrt((np.diff(np.log(path), axis=0) ** 2).sum(axis=0))

for t in range(T):
    vol = base * np.exp(logv[t])
    feat = np.round(window(price, vol), 2)    # 10 min of features, 1 cent tick
    targ = window(feat[-1], vol)              # next 10 min, the thing to predict
    first[t] = feat[0]
    books.append(feat / feat[0])              # host publishes normalised prices
    rv_now[t], rv_next[t] = rv(feat), rv(targ)
    price = window(targ[-1], vol)[-1]         # 10 unseen minutes, then next bucket

shuf = rng.permutation(T)                     # host shuffles time_id
books = [books[i] for i in shuf]
X, y = rv_now[shuf], rv_next[shuf]

# 1. Tick size: the smallest gap between distinct normalised prices is 0.01 / price.
def real_price(col):
    u = np.unique(col)
    return 0.01 / np.diff(u).min()
P = np.array([[real_price(b[:, s]) for s in range(S)] for b in books])
err = np.abs(P / first[shuf] - 1)
print("median recovered price error: %.4f%%" % (100 * np.median(err)))

# 2. Order the buckets: squeeze the T x S price matrix onto one line.
Z = (P - P.min(0)) / (P.max(0) - P.min(0))
emb = TSNE(n_components=1, perplexity=100, random_state=0).fit_transform(Z)[:, 0]
corr = np.corrcoef(np.argsort(np.argsort(emb)), shuf)[0, 1]
print("rank correlation of recovered vs true order: %.3f" % abs(corr))

# 3. Nearest-neighbour features, then a linear model fitted directly on RMSPE.
def nn_mean(space, k):
    idx = NearestNeighbors(n_neighbors=k + 1, metric="manhattan").fit(space)
    idx = idx.kneighbors(space, return_distance=False)[:, 1:]   # drop self
    return X[idx].mean(axis=1)

vol_space = X / X.mean(0)
sets = {
    "own RV only": [X],
    "+ volatility neighbours": [X] + [nn_mean(vol_space, k) for k in (3, 10, 40)],
    "+ price neighbours": [X] + [nn_mean(Z, k) for k in (3, 10, 40)],
    "+ both": [X] + [nn_mean(sp, k) for sp in (vol_space, Z) for k in (3, 10, 40)],
}
fold = rng.integers(0, 5, T)                  # group folds by time_id
for name, cols in sets.items():
    F = np.stack([np.ones_like(X)] + cols, axis=2)
    pred = np.zeros_like(y)
    for f in range(5):
        tr, va = fold != f, fold == f
        A = (F[tr] / y[tr][..., None]).reshape(-1, F.shape[2])
        w = np.linalg.lstsq(A, np.ones(len(A)), rcond=None)[0]
        pred[va] = F[va] @ w
    print("%-26s RMSPE %.4f" % (name, np.sqrt(np.mean(((y - pred) / y) ** 2))))
```

```console
median recovered price error: 0.0000%
rank correlation of recovered vs true order: 1.000
own RV only                RMSPE 0.1088
+ volatility neighbours    RMSPE 0.0861
+ price neighbours         RMSPE 0.1013
+ both                     RMSPE 0.0859
```

The price and order come back almost perfectly, which is expected because the toy is clean. Neighbour features cut the error by about a fifth. One difference from the real competition is worth noticing: here volatility neighbours beat price neighbours. The toy has a single market factor, so averaging windows with a similar volatility profile across 40 stocks recovers it very well. The real market has many factors and nyanp found price neighbours strongest. The toy shows the mechanism, not the magnitudes.

### The uncomfortable part

"Leak-free" needs care. A [forum thread on leaks](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/276804) separates three things: recovering the price, reverse engineering the order, and using future information. Neighbour averaging does the third *implicitly*, with or without the first two, because the most similar window is often one that happens later. The same is true of the `time_id` aggregations in popular public notebooks. nyanp says in comments that the method is legal under the rules but probably not what the host wanted, and that neighbours restricted to the past would still be useful in a real model. Nobody measured how useful.

## 4th place: PKSHA, the same neighbours and two other ideas

Tomomu Iwai and A.Sato's [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio) is titled "tentative 3rd" because it was posted while they held third; they finished 4th with 0.19899, after 6th on the public board.

**Neighbours found independently.** Their largest gain also came from `time_id` nearest neighbours, motivated simply as "find windows with similar market conditions". They did not know the order could be recovered. They added one feature nyanp did not list: the ratio of the distance to the nearest window against the distance to the k-th nearest, which tells the model whether the neighbourhood is tight or lonely.

**A ratio target.** Instead of predicting RV, predict the next RV divided by the current one. Their argument is that the level of volatility drifts over time while its relative change is more stable. That is a claim about stationarity, and it matters when you will be scored on months you have never seen. It also suits RMSPE, since a relative target makes squared error behave like percentage error.

**A 300-second model that learns from test data.** This is the idea I would steal. Cut every 10-minute window in half. Train a model that uses features from seconds 0 to 300 to predict RV over seconds 300 to 600. Both halves exist for **test** rows too, so the model trains on the new regime without seeing a single test target. Then feed it seconds 300 to 600 to forecast 600 to 900, and pass that forecast to the main model as a feature.

![Each 600 second window is split in half so a model can learn from test rows, then slid forward to forecast the unseen next half](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-8.webp)

**A macro estimate.** A separate model predicts the average RV of all stocks in a window, and its output becomes a feature. The final model was a "simple stacking model of LightGBM x ANN".

**Assessment.** No ablation is reported, so I cannot say how the 0.19899 divides between these ideas. The ratio target has mixed support elsewhere: nyanp's residual NN failed, and a public-39th team found ratio and raw targets scored almost identically. The 300-second model is the most transferable thing here, because "predict a shorter horizon from the first part of each window" works on any live system that receives unlabeled recent data. They had no time-series CV, so they could not check drift directly, and relied on the ratio target and test-window training for robustness.

## 7th place: Michael Poluektov, and features that summarise a trend

Poluektov's [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/michael-poluektov-7th-place-main-ideas) opens with a refreshingly direct admission: their public placement "can be mostly attributed to 'The Leak'". They used nyanp-style `time_id` aggregations, plus a re-ordering of each row's neighbour windows with features derived from that order. They started from a public LightGBM baseline and finished with a 50/50 blend of LightGBM and a feed-forward network. Then they spent the writeup on everything that was not the leak.

**Trend compression.** Many public solutions computed a statistic over 100-second buckets and passed all the values as separate features. Poluektov fitted a least-squares line through them and passed three numbers: the level, the slope and the fit error.

```python
def get_dir_stats(arr):
    mat = np.array([np.ones(len(arr)), np.arange(len(arr))]).transpose()
    coefs, err, _, _ = lstsq(mat, arr)
    return np.array([coefs[0] + (len(arr)/2)*coefs[1], coefs[1], err])
```

![Six volatility buckets replaced by a fitted line described by its level, slope and residual error](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-9.webp)

For bucket values 3, 4, 4, 5, 6, 7 (in thousandths) the mean is 4.83, the slope is 0.77 per bucket and the residual sum of squares is 0.42. A tree would need many splits to discover "rising" from six separate columns; the slope hands it over in one. (Strictly, their first output is the fitted line at index `len/2`, a little past the centre, not the arithmetic mean.) They report it improved CV and LB by about 0.001.

**Dropping `stock_id`.** A categorical stock identity lets a model memorise each name's habits. Poluektov removed it, arguing that habits change, with GameStop as the example, and used stock-level aggregates only over the N closest windows.

**Feature selection.** They ran BorutaShap (which keeps features that beat shuffled copies of themselves) with XGBoost overnight. Most features it rejected were the domain-flavoured ones, such as quarticity, not the aggregations.

**Assessment.** The 0.001 from trend features is small next to 0.028 from neighbours, but it is free of any leak and would work on a desk. Dropping `stock_id` is a bet on robustness that cannot be checked from the data, and it turned out to be a popular and sensible one. Poluektov says themselves they do not know where they would rank without the neighbour features.

## 18th place: H2O Trader, from an ideal network to what trained

KazAnova, Trushant Kalyanpur and khyeh finished 18th (12th public). Their [short writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/h2o-trader-public-12-place-short-solution) is a clean record of how the leak changed a good design.

Their validation was GroupKFold by `time_id`, since the windows had no declared order. The rule: keep a change only if CV holds or improves and the leaderboard also improves, treating the leaderboard as one extra fold closer to the future.

The **ideal design** was an RNN that encodes each stock's book and trades within a window, followed by a Transformer across stocks so each stock can see what the others are doing. It trained too slowly, so they replaced the RNN with handmade features, with "almost no difference". That gave CV 0.211 and LB about 0.200 (writeup). Adding averages over the top-N closest `time_id`s took them to CV about 0.198 and LB about 0.189. The final entry blended a Transformer, TabNet and an NN on different feature sets.

![Cross validation and leaderboard scores both drop sharply when nearest time window averages are added](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-10.webp)

**Assessment.** This is an independent measurement of the neighbour gain: about 0.013 CV and 0.011 LB, on a completely different model family. It also says that a learned sequence encoder added little over good handmade aggregates here. The gap between their 0.21308 and nyanp's score shows that having neighbours was not enough; the variety of neighbour definitions mattered.

## The other writeups

Here are the remaining 17 writeups, grouped by approach. Ranks marked "public" are the public board at the time of writing and are not final results.

### Neural nets on sequences and across stocks

**Stas Sl, 1st public to 154th final** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/kaggle-is-hard-my-journey-1st-public-154-private), [code](https://www.kaggle.com/stassl/rnn-stock-attention)). An RNN with attention over stocks, in three sizes: one stock at a time (public about 0.215, 20 minutes per fold), all 112 stocks together (about 0.200, 4 hours), and all stocks across neighbour windows (about 0.185, 24 hours). The model had only about 60,000 parameters, because with all stocks in one sample there are only about 3,830 independent samples. What helped: fewer parameters, per-stock standard scaling, log-transformed sizes, and LayerNorm over stocks and features. What did not: shifting stocks in time and multiplying prices by a constant as augmentation. Their best neighbour-free submission scored 0.198 public.

They dropped to 1,259th at the first live update (the title records 154th). Their leading hypothesis is that stock 31 matched General Electric, which did a **1-for-8 reverse split** on 2021-07-30: eight old shares became one, so share sizes shrank to an eighth. About a quarter of their input features were sizes. To test it they divided stock 31's sizes by 8 in their own data and the model's score went from 0.198 to 0.22, close to the live damage.

![A reverse split cuts share sizes to an eighth, and simulating it moves the model score from 0.198 to 0.22](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-12.webp)

**Assessment.** A hypothesis with a matching experiment, not a proof. The lesson holds either way: size features depend on units that corporate actions can change.

**Fritz Cremer, public 37th to private 2,786th** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/fritz-cremer-public-37th-solution), [post-mortem](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/300746)). Order book and trades cut into 60 frames of 10 seconds with 15 features each, an LSTM, dense and GRU stack, a small separate network producing 30-dimensional embeddings of every other stock, attention over them by `stock_id` (worth about 0.002), and the 40th percentile of the fold predictions at inference.

The fall was a bug. Missing stocks were meant to be filled with the average of the present ones. The code used `np.arange(112)[np.arange(112) != setOfIds]` where a boolean mask was needed, and in their environment that selected *every* stock whenever any was missing. Stocks 26 and 58 were present in under 40% of private windows, so most rows were wrecked: about 0.246 instead of about 0.195. The fixed code scores 0.21828, around 76th. A [follow-up thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/301294) identifies the vanished names as MXIM and ALXN, both acquired.

![Correct masking fills only the two missing stocks, while the comparison bug overwrote all 112 encodings](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-13.webp)

**Assessment.** One unit test that drops a stock from a batch would have caught it. It is the cheapest lesson in the competition and it cost the most places.

**max2020's graph network** ([thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275185), [notebook](https://www.kaggle.com/max2020/0928-trans-5-topn-2)). Windows are graph nodes, edges link near windows, and TransformerConv layers pass information along them. Reported public scores went from 0.187 (GraphSAGE, 5 neighbours) to 0.1840 (TransformerConv, 2 neighbours, 5 seeds), blending to 0.18345. The title claims a private 0.20139, but the team is not in the final top 20 and a comment mentions an appeal, so treat that score as **unverified**. Conceptually it is the neighbour idea with learned weights in place of an average.

**Gunes Evitan, no feature engineering** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/stonks-no-feature-engineering-nn-only-solution), [code](https://github.com/gunesevitan/optiver_realized_volatility_prediction)). 600 one-second steps of 25 raw sequences into a small 1D-CNN with [non-local blocks](https://arxiv.org/abs/1711.07971) (OOF 0.2289) and a GRU with self-attention (OOF 0.2290), blended to 0.2270 with GroupKFold. Gradients of the sequences, squared log returns, [MLP-Mixer](https://arxiv.org/abs/2105.01601), [gMLP](https://arxiv.org/abs/2105.08050) and pretraining did not help. Read it next to nyanp's 0.22492 no-neighbour LightGBM: a raw-sequence net lands in the same place, so without cross-window information there was a floor that model choice did not break.

**Public 32nd, conan1024hao and resistance0108** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/guardian-deity-public-32nd-place-solution-lb-0-195)). Five networks (FFN, 1D-CNN, TabNet, with and without a log-target loss that exponentiates `y_pred - 6`), then a second stage that predicts a correction from the state of the whole market: the window's features for all stocks, compressed by PCA. A k-means split of windows made validation windows unlike training ones. CV went from 0.2081 (base ensemble) to 0.2057 with the adjustment; the final blend scored 0.1953 public.

### Robustness bets and leak-free entries

**Republic of Shigerunia, public 1,398th to private 24th** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/republic-of-shigerunia-public-1398th-private-24th-), [code](https://www.kaggle.com/shigeria/optiver-lgbm-tabnet-nn)). Features from three public notebooks plus the recovered price, then a deliberate gamble: keep leak-affected features that did not help the public board, expecting them to matter on private data. NN 0.4, TabNet 0.4, LightGBM 0.2. The authors themselves call it possibly a fluke.

**39th at the first rerun, no leaks** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/shake-in-first-rerun-39th-solution-in-private), [code](https://www.kaggle.com/leolu1998/lgbm-tabnet-nn-no-leaks-stratifiedgroupkfold)). TabNet, LightGBM and an NN with stratified group folds, inference from pre-trained weights to avoid timeouts. They report no-leak variants scoring better on private than leak variants (0.191+ against 0.195+). Those are early live-period values and not comparable with the final table.

**51st at the first rerun, isa-k** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/isa-k-dsmlkz-51st-place-solution-after-1st-rerun), [code](https://www.kaggle.com/isakev/opt-09-25-seeds3-time-id-kmeans-noaug-groupkfold?scriptVersionId=75813300)). Built around drift: dropped `stock_id` in one model, quantile-transformed train and test together, used GroupKFold, added k-means labels, blended three seeds. Several of these made the public score worse, which the author accepted on purpose. Price-amplitude augmentation failed.

**Public 39th, yu, nelsonyhy and lightsoutjames** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/tang-tun-yu-public-39th-solution-10-folds-lgbm), [training](https://www.kaggle.com/tangtunyu/10-fold-lgbm)). A 10-fold `dart` LightGBM with no test aggregation and no leak features, public 0.20018. They used extra short and late windows, winsorized (capped) the top 0.01 of features and top 0.02 of the target, and dropped rows where target over current RV was 3 or more.

### Feature and post-processing notes

**Jacoby Jaeger** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/jacoby-jaeger-15th-place-interesting-features-no-p), [notebook](https://www.kaggle.com/jacobyjaeger/15th-place)). The title says 15th, but they are not at that rank in the final table. WAP is the price that minimises a log penalty on distance to each quote, which extends it to every book level. The value at that minimum measures **liquidity**, roughly size divided by distance, summed. Trade volume per unit of liquidity then tracks volatility strongly: a correlation of about 0.88 between its log and log volatility (writeup).

![A two level order book with the weighted average price marked, and liquidity as the sum of size over distance](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-14.webp)

**Assessment.** The best microstructure idea in the corpus: a large order flow into a thin book moves price. Liquidity is stable, so it can be measured over only the last part of the window while volume uses the whole window.

**Public 23rd** ([writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275140)). Their own features over five 2-minute slices plus a public set and a public TabNet, with time-split folds over several random seeds. Their best single models, MLP and 1D-CNN, scored 0.1962 public and blended to 0.1954.

**Public 20th** ([thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275543)). A blend of public models, then predictions shrunk by 0.00375 times their mean, public 0.19501 to 0.19476. The authors were not sure it was real.

**Advanced features, a top-100 entry without the tick size** ([thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/291020)). Size and order count multiplied by price change, mean and spread of first and second differences, the position of the minimum and maximum within each minute, a Bollinger-band style crossing rate and a Shapiro normality test, about a thousand statistics with selection and about 20 GroupKFold models.

### Tooling, experiments and honest dead ends

**Giba's RAPIDS solution** ([thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/273343), [code](https://www.kaggle.com/titericz/rapids-gpu-accelerated-from-scratch-solution?scriptVersionId=75212731)). About 300 features for all stocks in 160 seconds on GPU, then XGBoost, CatBoost and LightGBM, CV 0.2171 and LB 0.2173. A comment links a [variant with an autoencoder](https://www.kaggle.com/bobber/gpu-rapids-xgb-lgb-cat-nnbase-autoencoder).

**Models off the beaten path** ([thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274852)). One network taking all stocks of a window at once (CV 0.2150), a CNN plus trade features (0.2165), and a 5-minute two-stage model (0.2236) that is the same trick as PKSHA's.

**Three ways of volatility prediction** ([thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/267761), [notebook](https://www.kaggle.com/denisvodchyts/lgbm-slightly-different-features)). A trimmed 60-feature LightGBM (0.20939), a [network predicting all 112 stocks at once](https://www.kaggle.com/denisvodchyts/tf-model-predict-all-stocks-in-one-shot) that did not work well, and features from the raw series.

**Things I tried** ([thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274884)). Over 1,000 aggregations that mostly did nothing, per-stock and per-cluster models that lacked data, and a candid note that features they could not explain gave their best score.

Also in the threads: one commenter in the [solution compilation](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275825) says they placed 26th by feeding 5-minute models into 10-minute ones, but did not publish details.

## Technique matrix

![Grid of which techniques each of five writeups used, from neighbour aggregates to price recovery and model families](/imgs/blogs/kaggle-optiver-realized-volatility-solutions-11.webp)

The top row is the finding: every one of these five used cross-window neighbour aggregates. A question mark means the writeup does not say, not that the team skipped it. Only three columns are top-10 finishers, so read the matrix as a description of published work and not of the winning set.

## What did not work

Collected across writeups and the [ideas that failed thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275466):

| Idea | Who reports it | Likely reason |
| --- | --- | --- |
| Market-microstructure measures (Kyle's lambda, VPIN, Corwin-Schultz spread and others) | Yirun Zhang in the thread; Poluektov via BorutaShap; nyanp on beta | they re-describe the current window, which RV already summarises |
| One model per stock | Zhang; the "things I tried" author | too little data each; trees can already split by stock |
| Fancy architectures (NODE, GrowNet, tabular transformers) | Zhang | a few thousand independent windows cannot feed them |
| Augmentation by shifting time or scaling price | Stas Sl; isa-k | RV does not change under price scaling, so it adds no information |
| Post-processing and stock-level rescaling | Gunes Evitan, Zhang | no stable bias to correct |
| Removing the worst outlier windows | Evitan, another commenter | cross-validation got worse, so those windows carried signal for other stocks |

That last row deserves a sentence. The [worst-bucket thread](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/271920) shows that the largest errors come from windows that were very volatile and then became about ten times calmer, mostly on stock 31. Commenters suspected circuit breakers. No model should be expected to foresee that, and dropping the rows did not help.

## How it was won, and what I would take away

**Verified how it was won:** nyanp's feature set, especially the neighbour variety, with a LightGBM alone enough to take first place. **Best public idea that does not depend on anything being wrong in the data:** PKSHA's 300-second model and Jaeger's liquidity features. **Unknown:** what ranks 2, 3, 5, 6, 8, 9 and 10 did.

Lessons for practitioners:

1. **Look for cross-sectional structure before tuning.** The biggest step in this competition was a new source of information, not a better learner.
2. **If order is hidden, recover it for validation even if you will not use it as a feature.** It tells you what drifts.
3. **Normalize away units that can change.** Per-window ranks and per-stock scaling survive splits and regime shifts better than raw sizes.
4. **Test inference on broken inputs.** Missing stocks, a scaled stock, a window with no trades. The host posted an error-handling reminder a week before the deadline for a reason.
5. **Report a clean version of your result.** nyanp's 0.20367 without the price leak says more about the market than 0.19548 does.
6. **Treat a noisy public board as one fold, not the target.** The movement from 1,398th to 24th and from 37th to 2,786th happened in the same competition.

What does **not** transfer to a real trading desk: recovering prices and order (you already have both), neighbour windows that come from the future (you do not have them at decision time), and training on the whole test batch at once. RMSPE is also a research metric; a desk cares about the money lost when a volatility estimate misprices an option, which is not symmetric and not percentage-based. What does transfer: volatility clusters, information from other names matters, short-horizon models can be retrained on fresh unlabeled data, and order flow relative to book depth is a strong input.

For a related problem where the host kept time order and the model had to trade live, see the [Trading at the Close solutions](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions). The same family of anonymised-data problems shows up in [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions), [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) and [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions).

## References

Ranks and scores come from the final private leaderboard; other scores are quoted from the linked writeups.

**Competition**

- [Overview](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | nyanp | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors) |
| 4th | [PKSHA]life is volatile | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio) |
| 7th | Michael Poluektov | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/michael-poluektov-7th-place-main-ideas) |
| 18th | H2O Trader | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/h2o-trader-public-12-place-short-solution) |

**Other writeups**

- [1st public to 154 private (Stas Sl)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/kaggle-is-hard-my-journey-1st-public-154-private)
- [Public 37th solution (Fritz Cremer)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/fritz-cremer-public-37th-solution)
- [Drop from 37th to 2786th explained](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/300746)
- [GNN solution (max2020)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275185)
- [No feature engineering NN](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/stonks-no-feature-engineering-nn-only-solution)
- [Public 32nd solution](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/guardian-deity-public-32nd-place-solution-lb-0-195)
- [Public 1398th to private 24th](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/republic-of-shigerunia-public-1398th-private-24th-)
- [39th at first rerun, no leaks](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/shake-in-first-rerun-39th-solution-in-private)
- [51st after first rerun (isa-k)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/isa-k-dsmlkz-51st-place-solution-after-1st-rerun)
- [Public 39th, 10-fold LightGBM](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/tang-tun-yu-public-39th-solution-10-folds-lgbm)
- [Interesting features (Jacoby Jaeger)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/jacoby-jaeger-15th-place-interesting-features-no-p)
- [Public 23rd solution](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275140)
- [Public 20th post-processing](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275543)
- [Advanced features without tick size](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/291020)
- [RAPIDS solution (Giba)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/273343)
- [Models off the beaten path](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274852)
- [Three ways of volatility prediction](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/267761)
- [Things I tried](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274884)

**Other threads**

- [1st place ablation study](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/302626)
- [Solutions without leak](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/276804)
- [Worst predicted time buckets](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/271920)
- [Ideas tried that did not work](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275466)
- [Solution compilation](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/275825)
- [Filler data and two missing stocks](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/301294)

**Code**

- [1st place notebook](https://www.kaggle.com/nyanpn/public-2nd-place-solution)
- [Time order recovery](https://www.kaggle.com/stassl/recovering-time-id-order?scriptVersionId=71499310)
- [RNN with stock attention](https://www.kaggle.com/stassl/rnn-stock-attention)
- [GNN notebook](https://www.kaggle.com/max2020/0928-trans-5-topn-2)
- [No feature engineering repository](https://github.com/gunesevitan/optiver_realized_volatility_prediction)
- [Shigerunia final notebook](https://www.kaggle.com/shigeria/optiver-lgbm-tabnet-nn)
- [No-leak LightGBM, TabNet, NN](https://www.kaggle.com/leolu1998/lgbm-tabnet-nn-no-leaks-stratifiedgroupkfold)
- [isa-k notebook](https://www.kaggle.com/isakev/opt-09-25-seeds3-time-id-kmeans-noaug-groupkfold?scriptVersionId=75813300)
- [10-fold LightGBM](https://www.kaggle.com/tangtunyu/10-fold-lgbm)
- [15th place notebook](https://www.kaggle.com/jacobyjaeger/15th-place)
- [RAPIDS notebook](https://www.kaggle.com/titericz/rapids-gpu-accelerated-from-scratch-solution?scriptVersionId=75212731)
- [RAPIDS autoencoder variant](https://www.kaggle.com/bobber/gpu-rapids-xgb-lgb-cat-nnbase-autoencoder)
- [Trimmed-feature LightGBM](https://www.kaggle.com/denisvodchyts/lgbm-slightly-different-features)
- [All stocks in one shot](https://www.kaggle.com/denisvodchyts/tf-model-predict-all-stocks-in-one-shot)

**Papers**

- [Non-local Neural Networks](https://arxiv.org/abs/1711.07971)
- [MLP-Mixer](https://arxiv.org/abs/2105.01601)
- [Pay Attention to MLPs](https://arxiv.org/abs/2105.08050)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
