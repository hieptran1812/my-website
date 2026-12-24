---
title: "Kaggle G-Research Crypto Forecasting: a leaked leaderboard, a residual target, and every published solution"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A plain-language synthesis of all eight published writeups from the G-Research Crypto Forecasting competition: how the 15-minute residual target works, why one missing minute silently changed the label for 2.6 days, how rank 2 and rank 3 validated and built features, and why the winner's method is still unknown."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "crypto", "lightgbm", "time-series", "cross-validation", "feature-engineering", "transformers"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 33
---

> **TL;DR.** G-Research asked for the next 15 minutes of 14 cryptocurrencies, minus the part explained by the overall crypto market. 1,946 teams entered between November 2021 and May 2022. The public leaderboard was useless on purpose, because its answers were inside the training file, so only three months of live data counted. The top score was a correlation of **0.0326**, which explains about 0.1% of the variance. I found **8 writeups, all covered here** (ranks 2, 3, 7, 9, 13, 14, 23 and 37). The winner, Meme Lord Capital, published nothing; the host confirms only LightGBM and feature engineering. **The lesson:** when signal is this thin, the work is in reading the label, building features that look like the label, and trusting a validation scheme more than a leaderboard.

![Coin price paths moving together with a thick market line, and the small leftovers after the market move is removed](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-1.webp)

Everything in this competition follows from the right-hand panel above. Coins move together. The host removed that shared move and scored you on what was left. This post explains the game, the score, the data traps and then each published solution in turn. It belongs to a series that starts with [how Kaggle market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work).

## The game in plain language

Imagine a table that gains 14 rows every minute, one per coin: Bitcoin, Ethereum, Dogecoin and eleven others. Each row holds the minute's opening, highest, lowest and closing price, the volume traded, the number of trades, and the volume-weighted average price. You get this table [from 2018 onward](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data). No column is anonymised, and there is no news.

For every row you must output one number: how much this coin will move over the next 15 minutes, **relative to the rest of the market**. If you expect everything to rise 1% and Dogecoin to rise 1.4%, the interesting part is the leftover 0.4%, after allowing for the fact that Dogecoin usually swings harder than the average coin.

The [host's tutorial](https://www.kaggle.com/code/cstein06/tutorial-to-the-g-research-crypto-competition) writes it in three steps. First, the forward return of coin $a$ from its closing price $P^a$:

$$
R^a(t) = \log \frac{P^a(t+16)}{P^a(t+1)}
$$

Second, the market return $M(t)$, a weighted average of all 14 coin returns. Third, the target, with the coin's usual sensitivity to the market taken out:

$$
\text{Target}^a(t) = R^a(t) - \beta^a(t)\, M(t), \qquad \beta^a = \frac{\langle M R^a \rangle}{\langle M^2 \rangle}
$$

The brackets are rolling averages over 3,750 minutes, about two and a half days. Beta is the slope of "coin move against market move". A beta of 1.3 means the coin tends to move 1.3% when the market moves 1%. Subtracting $\beta M$ is called **residualisation**, and it is standard practice at quantitative funds, because the shared move is easy to buy cheaply and hard to predict.

One small difference between text and data: Tom Forbes's [reconstruction notebook](https://www.kaggle.com/code/tomforbes/target-engineering) uses simple returns, price ratio minus one, not logs. Over 15 minutes the two are almost identical. A much bigger difference is hiding in how missing minutes are handled, and it gets its own section below.

### The budget

This was a [code competition](https://www.kaggle.com/competitions/g-research-crypto-forecasting/overview/code-requirements). You submit a notebook; it runs offline for at most 9 hours, on CPU or GPU. A [time-series API](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data) feeds it one minute at a time, and you must answer before you see the next one. Nathaniel Maddux reports a 16 GB memory limit.

The 9 hours sound generous until you count. Ninety days hold 129,600 minutes. Nine hours are 32,400 seconds. That leaves **0.25 seconds per minute** to update history, build features for 14 coins and run every model. Kirderf quotes exactly this figure, and it shaped nearly every solution.

Prizes totalled USD 125,000: 50,000 for first, 20,000 for second, 15,000 for third, 10,000 for fourth, and 5,000 each for fifth to tenth.

## The metric, with a worked number

The score is one [weighted Pearson correlation](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/291845) over all rows. The host's clarification matters: it is "weighted correlation as opposed to a weighted mean of correlation". You do not get one score per coin that is then averaged. All coins and all minutes go into a single scatter plot.

Each row's weight depends only on its coin. The host set the weights from [the logarithm of each coin's market value](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/286778), so Bitcoin gets 6.78 and Ethereum 5.89, and the small coins get less. The log keeps Bitcoin from swallowing the whole score.

Take four rows:

| Coin | Weight | Prediction | Target (basis points) |
| --- | --- | --- | --- |
| BTC | 6.78 | 2 | 12 |
| ETH | 5.89 | 1 | -4 |
| BTC | 6.78 | -1 | -9 |
| ETH | 5.89 | 1 | 3 |

The weighted correlation is **0.897**. Without weights it is 0.887, so the weights themselves change little. Predictions can be in any unit, because multiplying all of them by the same positive number changes nothing.

![Four predictions against targets in one scatter plot, with two large Bitcoin moves dominating the score](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-2.webp)

Look at which rows carry the score. The two Bitcoin rows with moves of 12 and -9 dominate, and we were on the right side both times. The Ethereum row we got wrong hardly hurts. In a pooled correlation, **the turbulent minutes and the jumpy coins decide the result**. This is a real contrast with [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions), where every time step was scored alone and then averaged with equal weight.

Two consequences follow:

1. **Prediction size matters across rows.** A model should predict larger numbers when it expects larger moves. Ranking coins within a minute is not enough.
2. **Final scores depend on the weather.** Tom Forbes [warned before the deadline](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/297131) that the same model scored above 0.07 in some three-month windows and below 0.03 in others.

### How good is 0.0326?

Square it and you get 0.00106. The winning model explained about one tenth of one percent of the variance in the target. That is not a failure. It is what a real short-horizon signal looks like.

It also says something about ranking noise. The competition record lists 1,709,333 solution rows. If they were all independent, the random error on a correlation would be about 0.0008. They are not independent: each 15-minute target overlaps its neighbours. Dividing the row count by 15 raises the error to about 0.003, and shared shocks across coins would raise it further. The gap between first and second was 0.0043. The gap between fourth and fifth was 0.0004. This is my own rough arithmetic, but it says the same as the competitors did: **first place looks solid, and most of the order below it is close to a coin toss.**

## The data, and a leaderboard that meant nothing

![Timeline with the public leaderboard window inside the training file and six live score updates after the lock](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-3.webp)

`train.csv` runs from January 2018 to September 21, 2021. The public leaderboard scored you on June 13 to September 21, 2021. Yes, the second window is inside the first. Crypto prices are public anyway, so the host did not try to hide them and [said so plainly](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data): the public board "was not meaningful", and people should expect "perfect submissions for fun".

They got them. The honest scores had to be exchanged by hand in a [forum thread](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/290265), under a rule proposed by Julián Peller: train only on data before June 13, 2021. His plain LightGBM notebook showed what the leak was worth. It scored **0.0417** with the overlap and **0.018** [without it](https://www.kaggle.com/code/julian3833/proposal-for-a-meaningful-lb-strict-lgbm). The best honest scores posted in that thread ranged from 0.0226 to 0.0403.

After the lock on February 1, 2022, the chosen notebooks were rerun on fresh data. Scores came out in six updates: February 17, March 2, March 16, March 30, April 13, and the final one after the competition closed on May 3.

### The shake-up

The first update was a shock. [Many notebooks failed](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/308221), many scores were negative, and a notebook submitting **random numbers** sat in the top 37%. One participant, jagofc, had submitted a simple recalculation of the most recent known target, with the sign flipped. It scored -0.0350 at first and [-0.0053 after the second update](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/308564). Several people suspected a scoring glitch, such as beta being computed from an empty history at the start of the test period. The thread never got a confirmed answer, so I leave it as an open suspicion.

![Histogram of final scores with most entries between 0 and 0.005 and medal cutoffs marked](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-4.webp)

I counted the [final leaderboard](https://www.kaggle.com/competitions/g-research-crypto-forecasting/leaderboard) file. Of 1,947 entries, 125 show -1 or lower, which is how failed runs appear. Of the rest, 334 finished below zero, and 1,233 landed between 0 and 0.005. Only 75 entries reached 0.01, and only 8 reached 0.02. A gold medal needed 0.0187, silver 0.0083, bronze 0.0063.

![Rank trajectories of five teams over the last updates, with several large jumps into gold](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-5.webp)

Fritz Cremer tracked the jumps [before](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/319511) and [after](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/323055) the last update. Stamford009 went from 97th to 33rd to 5th in the last two updates. bturan19 went from 191st to 28th to 9th. marketneutral, by their own account inside the top 150 at every earlier update, [fell about 1,200 places](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/323055) at the end. Only one team looked calm throughout. A commenter on the [final analysis](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/322899) described Meme Lord Capital as "in their own league consistently".

### The label that is really two labels

This is the most instructive trap in the dataset, and it was found by participants, not announced.

Beta is a rolling average over 3,750 minutes. In the host's [published function](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/286778), if any value needed for that average is missing, the whole calculation fails, and the code replaces beta with zero. The comment in the code reads "if regression fell over, use beta of 0". So when a coin loses a single minute, its target stops being "coin minus market" and becomes the plain coin return. It stays that way until the hole leaves the window.

Alex Fir's [reconstruction](https://www.kaggle.com/code/alexfir/recreating-target) and Gengdai Wang's [notebook on the inconsistency](https://www.kaggle.com/code/gengdaiziwang/are-we-training-models-on-an-inaccurate-target) worked this out. I rebuilt it in a small simulation to see how large the effect is: three coins, one deleted bar.

```python
import numpy as np, pandas as pd

rng = np.random.default_rng(3)
T, W = 12_000, 3_750                                  # minutes, beta window
market = rng.normal(0, 1e-3, T)
coins = market[:, None] * [0.9, 1.1, 1.4] + rng.normal(0, 5e-4, (T, 3))
P = pd.DataFrame(100 * np.exp(coins.cumsum(0)), columns=["BTC", "ETH", "DOGE"])
P.loc[6_000, "DOGE"] = np.nan                         # one lost minute

R = P.shift(-16) / P.shift(-1) - 1                    # forward 15-minute return
w = np.array([3, 2, 1])
M = (R.fillna(0) * w).sum(axis=1) / w.sum()
num = R.mul(M, axis=0).rolling(W).mean()              # one NaN empties the window
beta = num.div((M * M).rolling(W).mean(), axis=0).fillna(0)
target = R - beta.mul(M, axis=0)

b = beta["DOGE"].iloc[W + 20:-20]
off = b.index[b == 0]
print("beta before the gap:", round(b.iloc[0], 2))
print("minutes with beta=0:", len(off), "from", off[0], "to", off[-1])
for name, idx in (("beta on ", b.index[b != 0]), ("beta off", off)):
    t, m = target.loc[idx, "DOGE"], M.loc[idx]
    print(f"{name}: label std {t.std()*1e4:.0f} bp, corr with market {t.corr(m):+.2f}")
```

```console
beta before the gap: 1.27
minutes with beta=0: 3765 from 5984 to 9748
beta on : label std 21 bp, corr with market -0.06
beta off: label std 60 bp, corr with market +0.94
```

![One missing minute switches the label from coin minus market to raw return for 3,765 minutes](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-12.webp)

Three things stand out. One lost minute changed 3,765 labels, about 2.6 days' worth. The switched labels are nearly three times as large, so in a pooled correlation they weigh far more. And the switch begins 16 minutes **before** the missing bar, because the target looks forward. For those few minutes, nobody can know which label applies. After that, you can see the hole in the live feed and act on it. Two teams did, and we will meet them at ranks 13 and 23.

## Rank 1: Meme Lord Capital, what is actually known

Jose Antonio Alatorre and Eduardo Peynetti won with 0.0326. **They published no writeup**, and a thread [asking for one](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/325776) got no answer from them.

The only first-hand source is G-Research's [wrap-up article](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/). The host interviewed the winners and reports two facts. All of the top three used a LightGBM model. And all of the top competitors believed that feature engineering "contributed most to their wins", far more than model development. Which features, which validation and how many models: unknown.

One popular [summary table](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/327751) links the winner to Jane Street's supervised autoencoder. A commenter asked how the author knew that, and nobody replied. The linked thread is only [a public notebook](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/286676) porting the [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) winner to this dataset, posted in the first weeks by someone else. It also conflicts with the host's statement. Treat that attribution as wrong.

So the best public explanations start at rank 2, and that is where this post goes deepest.

## Rank 2: Nathaniel Maddux, one LightGBM and a serious validation scheme

Maddux scored 0.0283 with a [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution) that openly holds something back. He will not share features or code, because "when a good financial indicator becomes common knowledge, everyone uses it, therefore it loses profitability". What he gives instead is his method for deciding what to believe. With a signal this weak, that may be the more useful half.

### The folds

He used 6-fold, walk-forward, grouped cross-validation. Unpacked:

- **Walk-forward** means each test period lies after its training period, as in real life.
- **Grouped** means all 14 coins of the same minute stay on the same side of the split. Coins move together, so splitting a minute would leak the answer.
- Typical fold: **40 weeks of training, a 1-week gap, 40 weeks of test.**
- Each new fold starts **20 weeks** later, so neighbouring folds overlap by half.

![Six overlapping folds of 40 training weeks, one gap week and 40 test weeks, each shifted by 20 weeks](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-6.webp)

The arithmetic explains the overlap. Six such folds span 40 + 1 + 40 + 5 × 20 = **181 weeks**, about three and a half years, which is nearly everything in the training file. Without overlap you could fit only three folds of the same length, or more folds that are much shorter.

Why care? Many folds make the average score less noisy. Long folds make the model behave more like the final one, which will see all the data. He wanted both, so he let folds share weeks.

The one-week gap stops a subtler cheat. The first days after the training period look a lot like its last days, so without a gap a model gets credit for remembering the recent past. In the final fit he removed the gap, since there the freshest data is an advantage.

### Does overlap really help? A small test

He gives no ablation, so I ran one on synthetic data: 181 weeks, a weak stable signal, and random weekly changes on top. The same model is scored under three fold designs, over 150 repeated histories.

```python
import numpy as np

WEEKS, ROWS, P, SEEDS = 181, 100, 20, 150
beta = np.random.default_rng(42).normal(0, 0.015, P)      # weak, stable signal
designs = {"6 overlapping 40/1/40": (40, 40, 20),         # train, test, stride (weeks)
           "3 disjoint 40/1/40":    (40, 40, 40),
           "8 short 20/1/20":       (20, 20, 20)}
scores = {k: [] for k in designs}
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    wobble = rng.normal(0, 0.03, (WEEKS, 1, P))           # each week has its own regime
    X = rng.normal(size=(WEEKS, ROWS, P))
    y = (X * (beta + wobble)).sum(-1) + rng.normal(size=(WEEKS, ROWS))
    G = np.einsum("wri,wrj->wij", X, X)                   # weekly sums: enough to refit
    b, s = np.einsum("wri,wr->wi", X, y), (y ** 2).sum(1)
    for name, (train, test, stride) in designs.items():
        fold = []
        for t0 in range(0, WEEKS - train - 1 - test + 1, stride):
            tr = slice(t0, t0 + train)
            te = slice(t0 + train + 1, t0 + train + 1 + test)      # one-week gap
            w = np.linalg.solve(G[tr].sum(0) + np.eye(P), b[tr].sum(0))
            fold.append(w @ b[te].sum(0) / np.sqrt(w @ G[te].sum(0) @ w * s[te].sum()))
        scores[name].append(np.mean(fold))
for name, m in scores.items():
    print(f"{name:<22} mean CV = {np.mean(m):.4f}   spread = {np.std(m):.4f}")
```

```console
6 overlapping 40/1/40  mean CV = 0.0349   spread = 0.0107
3 disjoint 40/1/40     mean CV = 0.0341   spread = 0.0122
8 short 20/1/20        mean CV = 0.0272   spread = 0.0098
```

![Mean score and spread of three fold designs on synthetic data](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-7.webp)

The result is more modest than the idea sounds, and worth knowing. Overlap cut the spread from 0.0122 to 0.0107, about 12%. It cannot do more, because folds that share weeks also share luck. Short folds look the steadiest of all, but they understate the model by about a fifth, since each one trains on half the data. That can mislead you: a feature that needs a lot of history will look useless in short folds. So overlap is a cheap improvement, not a cure. Notice too that even the best design has a spread of about a third of its mean. **One cross-validation number, in this game, is a rough estimate.**

### Checking whether the ruler is good enough

His most portable advice is a test of the validation itself. Pick one parameter, such as the number of leaves, and plot the score against it. A trustworthy setup gives a smooth curve with a bend and a plateau, or a clear peak. If the curve is jagged, rerun with other seeds. If the shape changes, your scores are mostly noise, and you need more folds or averaged repeats before you decide anything.

He warns about the cost of skipping this: you can "waste days optimizing your model, only to find that your early decisions were based on noise".

### Reading a broken leaderboard

Maddux still wanted to know where he stood. So he looked for people who were skilled but had **low** public scores, reasoning that masters and grandmasters with modest numbers had probably kept the leaked period out of training. He sorted their scores and saw a flat stretch "around 0.08, as I recall". That became the bar for his local validation. It was only ever a rough reference: he made **two submissions in total** and never tuned on the board.

In hindsight, 0.08 was far above what anyone earned live. The honest scores swapped in the forum were about half that. The habit of building a reference from credible people was sound; the number itself was not a forecast.

### Features and model

The features are secret, but the way he chose them is not. He watched feature importance and invested where it paid. If a family of features ranked high, or a small transformation raised its importance quickly, he made more of that kind. When a commenter asked whether selection was just adding and removing columns, he answered that it was ["more sophisticated"](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/323098) and that he had chosen not to discuss it. In the same thread he says his result was "mostly feature engineering", and that this was still the best way to improve on the last day.

The model was, in his word, trivial:

- one LightGBM regressor with squared-error loss;
- only three settings changed: number of trees, number of leaves, learning rate;
- no ensemble, no regularisation, no data augmentation, no feature neutralisation.

He tested each of those extras, found no gain, and left them out. In the comments he adds a careful footnote: with more computing power, the validation noise would shrink, and he might find that regularisation helps a little after all. "No gain" meant "no gain I can measure".

### Memory and speed

His folds told him that scores "just kept improving with longer training data", so he wanted all of it in the notebook. The 16 GB limit fought back. The culprit was hidden copies made by pandas, mainly `df.update()`. His fix was to update small pieces, collect them in a list, and join once at the end.

Everything else was fast because the feature code was compiled with Numba. Loading, features and training took **25 minutes**. Prediction ran at about 50 minutes of market time per second. Two weeks of data are 20,160 minutes, so that is roughly 7 minutes of pure prediction, and about 10 with overhead. The purpose was not the time limit. Fast features meant more ideas tested per day.

**Assessment:** the evidence points to features as the source of the score, and we cannot see them, so nobody can reproduce this result. What we can take away is why the features could be trusted: a noise-aware validation, a refusal to tune on the board, and a model simple enough that experiments stayed quick. Compared with rank 3 below, his validation respects time order and looks clearly safer. He was also frank about luck. He put a 60% chance on falling below second at the last update, and a 75% chance on Meme Lord Capital keeping first at an imaginary seventh.

## Rank 3: GABA (sugghi), closing prices and one good subtraction

sugghi scored 0.0232 in the third machine learning competition of their life. This is the highest-ranked solution with **full public code**: a [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/gaba-3rd-place-solution), a [training notebook](https://www.kaggle.com/code/sugghi/training-3rd-place-solution) and an [inference notebook](https://www.kaggle.com/code/sugghi/inference-3rd-place-solution). It is the best place to study something that works from end to end.

### Features that copy the target

sugghi threw away everything except the closing price, because the target is computed from closing prices alone. That freed memory and time for a more valuable idea: let every coin see the whole market.

Per coin, for windows of 60, 300 and 900 minutes, there are two basic features:

- the log of the current price over its average in the window;
- the log of the current price over the price one window ago.

Then each is averaged across the 14 coins, and that average is subtracted from each coin's own value.

![Fourteen coin returns in one minute, their average as a line, and the gap for one coin highlighted](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-8.webp)

Count them up from the code: 2 features × 3 windows × 14 coins gives 84 columns, the averages add 6, and the gaps add another 84. That is **174 columns**, and each coin's model sees all of them, so the Bitcoin model can also watch Ethereum.

The third group is the clever one. The target is "coin minus market, in the future". The gap is "coin minus market, in the past". It is the same quantity seen earlier in time. sugghi says it "seems to have worked well" but gives no ablation, so I tested the principle on synthetic data where a coin's own past move partly reverses.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GBM

N, COINS, SEEDS = 90_000, 14, 8
names = ["coin alone", "14 raw coins", "coin + average", "coin + average + gap"]
res = {n: [] for n in names + ["ceiling"]}
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    market, own = rng.normal(size=(N, 1)), rng.normal(size=(N, COINS))
    past = 1.5 * market + own                          # past return of each coin
    y = -0.05 * own[:, 0] + rng.normal(size=N)         # the coin's own part reverts
    c, avg = past[:, :1], past.mean(1, keepdims=True)
    tr, te = slice(0, 45_000), slice(45_000, None)
    res["ceiling"].append(np.corrcoef(-own[te, 0], y[te])[0, 1])
    for n, X in zip(names, (c, past, np.c_[c, avg], np.c_[c, avg, c - avg])):
        m = GBM(max_depth=5, learning_rate=0.03, max_iter=60, min_samples_leaf=50)
        m.fit(X[tr], y[tr])
        res[n].append(np.corrcoef(m.predict(X[te]), y[te])[0, 1])
for n, r in res.items():
    print(f"{n:<22} corr = {np.mean(r):.4f}")
```

```console
coin alone             corr = 0.0156
14 raw coins           corr = 0.0301
coin + average         corr = 0.0345
coin + average + gap   corr = 0.0381
ceiling                corr = 0.0503
```

A single coin's return is mostly market noise, so alone it does poorly. The 14 raw coins contain everything needed, and the average is in principle just their sum. But a decision tree cuts one column at a time, and it wastes most of its few cuts trying to build a sum. Handing it the average helps, and handing it the finished subtraction helps again. **When trees work with weak signals, do the arithmetic for them.**

### Model and validation

There is one LightGBM model per coin, all with the same feature list. The trees are shallow (depth 5), with a learning rate of 0.03 and the `extra_trees` option, which picks split points at random and adds stability. The writeup calls it a "single model" with no ensemble. The code shows a little more: each coin has **7 models**, one per fold, and the prediction is the **median** of the seven. That is 98 small models in all, and the median quietly protects against one bad fold.

The folds come from a [public notebook by nrcjea001](https://www.kaggle.com/code/nrcjea001/lgbm-embargocv-weightedpearson-lagtarget) and are called embargo cross-validation.

![Embargo cross-validation trains on both sides of the test block while walk-forward trains only on the past](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-9.webp)

History is cut into 7 blocks. Each block is the test once, and the model trains on all the others, **including later ones**. A 3,750-minute embargo on both sides removes rows whose beta window touches the test block. That handles direct overlap, but the model still learns about the past from the future. In a market whose habits change, this tends to flatter the score. The training rounds are also stopped by watching the same block that is then scored, which flatters it a bit more.

Two data choices deserve a note. Training starts on January 12, 2019, when enough coins existed for the market average to mean the same thing as in 2022. sugghi picked the date by comparing validation scores and later called that a mistake, since each start date changes the data being scored. Missing prices are filled forward for at most 100 minutes in training, so that long holes do not become fake flat lines, and without a limit at inference.

A commenter also found a small bug: the fast NumPy version uses `np.roll`, which wraps around, so the first rows of history borrow values from the end. sugghi drops the early data before training, so in this pipeline the damage is probably nil. It is still a classic way to leak the future.

### Time

The inference code recomputed features over the 900 minutes of kept history at every step, instead of updating a single row. It finished near the 9-hour limit, and sugghi was "quite worried about the timeout at the final update". The first successful submission came one week before the deadline.

**Assessment:** the subtraction carries this solution, and it transfers anywhere a target is defined relative to a group. Validation is the weak part, and I would swap in Maddux's folds. One can fairly ask how much was luck, and the author asks it too. Still, the rank was stable over the last few updates, and the core idea matches the target by design.

## Rank 7: Patrick Yam, let attention find the market

Patrick Yam scored 0.0202 with the only pure deep-learning solution among the writeups. He describes it as ["99% on modeling"](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/patrick-yam-7th-place-solution), with a single added feature: the time of day. The text is two sentences long, but the architecture diagram attached to it is detailed, and his [answers in the comments](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/323250) fill in the rest.

The input for one prediction is a block of numbers: **90 minutes × 14 coins × 9 features**. A small network turns the 9 features of each cell into 64 numbers, and a two-dimensional position code tells each cell its minute and its coin.

![A grid of 14 coins by 90 minutes with attention along one row and one column, then pooled into 14 predictions](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-10.webp)

Next comes an **axial transformer**. Plain attention would let each of the 90 × 14 = 1,260 cells look at all the others, which means about 1.6 million pairs. Axial attention splits this in two. A cell first looks along its own row, the same coin at other minutes, and then along its own column, the other coins at the same minute. That is about 1,260 × (90 + 14), or 131,000 pairs, twelve times fewer. After that the time axis is pooled, so each coin becomes one vector of 64 numbers. A second transformer lets the 14 coins compare notes, and a final layer outputs **all 14 predictions at once**.

**Why it fits.** The column step is where the network can learn the market average for itself. GABA computed "coin minus average" by hand; here, attention across coins can build that, or a better weighted version of it.

**The scaling trick.** Each feature is standardised with the mean and spread of **its own 90-minute window for its own coin**. No statistic comes from the training set. Bitcoin at 60,000 and Dogecoin at 0.2 look alike, and so do 2020 and 2021. The price is that the network cannot see whether today is calm or wild compared with last month.

The final entry averages **4 models trained with different sequence lengths**. He validated with 3-fold cross-validation grouped by timestamp. His rule for features is a good one: add one only when the model cannot see the information in its input, for example long-term history beyond the window.

**Assessment:** this is the most elegant fit between model and problem in the whole competition. It is also evidence that hand-made features were not strictly required. But it is one entry, with no ablation and no public code, and the final margin over the next ranks is tiny. I would try it as a second opinion next to a LightGBM model, where its different errors are most useful.

## Rank 9: bturan19, a faster moving average

bturan19 scored 0.0194 with three LightGBM models, and the [inference notebook](https://www.kaggle.com/code/bturan19/lgb-3fold-rollingagg-lagtarget-submissioninference) was public long before the end. The [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/bturan19-9th-place-solution-inference) singles out one "most precious" feature: the distance between the price and its **Hull moving average**.

A normal moving average is smooth but late: an average over 240 minutes describes the price about two hours ago. The Hull version corrects the delay. Take the 120-minute average, double it, and subtract the 240-minute average. This pushes the line forward to where the trend seems to be heading. Then smooth the result over 15 minutes, the square root of 240, rounded down.

![A price that turns down, a late simple moving average, and a Hull moving average that follows the turn](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-11.webp)

The feature is the closing price minus this line. It asks "has the price just jumped away from its own current trend?", which is a cleaner question than "is the price above where it was two hours ago?". One flaw is visible in the code: the distance is in **dollars**, not percent. A gap of 100 is nothing for Bitcoin and impossible for Dogecoin. Dividing by the price would be the obvious repair.

The other ingredients:

- **Window lengths** of 55, 210, 340, 890 and 3,750 minutes, "with a Fibonacci sequence", because traders are said to watch such numbers. 55 is a Fibonacci number, and 210, 340 and 890 are Fibonacci numbers times ten. What probably helps is the roughly geometric spacing, plus the fact that 3,750 matches the beta window.
- **A simple stand-in for the last known target.** After failing to rebuild the official formula live, the author used the plain 15-minute return.
- **A market indicator**, the average of that return over all coins. In the code it comes from the **previous** minute's batch, because coins are handled one by one. It is one minute stale, which hardly matters at this horizon.
- **Three models** trained for rising, falling and calmer markets. The writeup says they are averaged. The code uses weights of 0.5, 0.25 and 0.25.

Comparing the notebook's two feature functions reveals a trap. The function for historical data divides the average trade **count** by the closing **price**, while the live loop divides it by the current count. The training notebook is not public, so I cannot say which version the models learned from. If it was the first, three features meant different things in training and in production.

**Assessment:** the solution reached rank 9 with near-default settings in about 6 hours of run time. The regime idea is sensible, but blending with fixed weights means the models do not switch with the market; they act as an ordinary ensemble. Remember the path as well: 191st, 28th, 9th. The features are reasonable, and the timing was kind.

## Rank 13: Tom Forbes, two models for two labels

Tom Forbes led the board six weeks into the live phase and finished 13th with 0.0187. He missed the prizes but took the last gold medal. His [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f) is the most complete of all, and it was published while he was still in first place.

**The key idea** goes straight at the hidden switch in the label. He rebuilt two clean targets from prices, as shown in his [target notebook](https://www.kaggle.com/code/tomforbes/target-engineering):

- **TargetZero**, the plain 15-minute return, which is what you are scored on after a gap;
- **TargetBeta**, the return minus beta times market, with gaps filled so that beta always exists.

He trained separate models on each. Live, he watched the feed. When a coin went missing, its next **3,750 predictions** came from the TargetZero model, and then he switched back. He reports a gain of roughly **0.01** on his original test period, varying a lot in other periods. Against final scores near 0.02, that is large.

Why it helps is clear from the simulation above. When beta is off, the label follows the market almost completely. A model trained on a mixture must guess which regime it is in; two models never have to. Claudiu, a commenter, tried a softer route and fed the model an estimate of beta as a feature. Forbes had tried that too and "didn't get a lot out of it".

**Seventeen features.** Eight are per-coin: a mix of exponential moving averages, past returns and past volatility. Eight more are the same values averaged over all coins at that minute, the same market view that GABA used. The last is the coin's ID. Adding or removing any of them seemed to hurt across periods. He also rounded features to 500 to 1,000 distinct values, which gives LightGBM fewer places to split on noise.

**Two model families.** LightGBM with near-default settings, plus a Keras network based on [Lucas Morin's notebook](https://www.kaggle.com/code/lucasmorin/online-fe-nn-loss-shap), which trains directly on weighted correlation and adds random noise between layers. Blending them added about 0.005. CatBoost and XGBoost made predictions too similar to LightGBM's to help.

**Outside data.** Prices came from free exchange feeds. Training on extra coins outside the competition, such as XRP and Zcash, gave a small, consistent gain. Adding copies of the same coin from other exchanges did not. That makes sense: a new coin is a new example, while a second feed of Bitcoin is a repeat.

**An odd result.** His best single model was a network trained only on fold 0, whose data ends on October 2, 2019. That is more than two years before the live phase. None of his final models trained past early January 2021. Compare Maddux, who found that more data always helped. Both can be true: they describe different models, features and test windows. It is a good reminder that "recent data is better" is a hypothesis to test.

**Assessment:** reading the label this closely is the best single piece of detective work in the competition, and the most reusable: before modelling, check whether your target is one thing or several. The switch is specific to this dataset. His reported test scores of 0.0565 and 0.0475 against a live 0.0187 show how far even careful offline numbers can sit above reality. The whole submission used lists and NumPy, avoided pandas "at all costs", and ran for about 7 hours.

## Ranks 14, 23 and 37: three more LightGBM recipes

### Rank 14: T. Morimura, local and global

The [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/t-morimura-14th-place-final-submission) (0.0187) is three sentences long and says most of the effort went into run time. The [linked notebook](https://www.kaggle.com/code/takeshimorimura/14th-place-final-submission) says more. It averages two kinds of LightGBM model:

- **one model per coin**, with 22 features;
- **one model for all coins**, with the same 22 plus the coin's ID.

The per-coin model can learn that Dogecoin behaves strangely. The shared model sees fourteen times more data and is steadier. Averaging them is a simple way to get some of both. The features are 20 chart indicators, such as RSI, Bollinger bands, directional movement and the last three 15-minute returns, plus the hour and the minute. Windows grow by factors of four, up to 6,144 minutes, a little over four days. There are no market-average features, unlike in most of the other LightGBM solutions here.

He rewrote each indicator by hand to compute only the newest value, and a comment in the code admits that the fast Bollinger version differs slightly from the exact one. If a prediction fails, it returns zero instead of crashing. **Assessment:** the local and global blend is cheap and transfers well to any problem with a handful of related series. The author's own verdict on the rank is "maybe I was lucky".

### Rank 23: liyang.chen, noise as a tool

This [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/liyang-chen-calm-down-even-if-you-got-negative-sco) is easy to miss, since it was posted on February 18, just after the first update, under a title telling people to stay calm. The entry was showing -0.0025 then and finished **23rd with 0.0162**.

It contains the same insight as Forbes: one group of models for periods when beta is zero, and another for normal periods. The features are the coin's return, the market portfolio's return, the difference between them, and moving-average versions, over eleven windows from 1 to 60 minutes.

The special part is the ensemble: **12 × 5 = 60 LightGBM models**, each trained on data with random noise added to every feature and to the target. Trees produce step-shaped predictions, and those steps partly follow noise. Shake the inputs differently each time, average the results, and the steps blur into a smoother curve. The score kept rising for the first 40 models or so and then levelled off. In the discussion, another participant objected that plain regularisation is a better tool, and the author conceded that a noise-free model should have been in the mix.

**Assessment:** averaging over noise is close to ordinary bagging, and 60 models is a high price for smoothing. The two-label split is the valuable part. The trajectory carries the bigger lesson: careful three-month tests at about 0.05, a negative first update, and then a silver medal.

### Rank 37: Kirderf, indicators tuned per coin

Kirderf (0.0145) calls the work ["99% feature engineering"](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/kirderf-37th-place-approach-in-the-g-research-cryp): classic chart indicators, tuned separately for each of the 14 coins and computed on several timeframes, up to 1,440 minutes to stay within the time limit. For Litecoin and IOTA the classic indicators barely worked, so those two got a broad mix instead. Outliers were clipped at per-coin quantiles. Two XGBoost and two LightGBM models were averaged.

The two final submissions shared one pipeline but used different training data: one only the recent public window, tuned for a rising market, and one the full history. Kirderf later [compared them across updates](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/317569). The bullish one did better while prices rose, and the other did better while they fell. **Assessment:** spending the two slots on two market scenarios is a neat hedge. Tuning indicators for each coin is the risky part, since it multiplies the chances to fit noise by fourteen.

## Notebooks and threads that are not final writeups

These were posted by participants without a ranked solution writeup. They are worth knowing, but I do not count them among the eight.

- **A silver medal in 26 seconds.** Marco Gorelli [pointed to](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/325280) a public notebook that submits an exponential moving average of `High / Close - 1` and nothing else. It scored 0.0145, the same as Kirderf. Lucas Morin's reply is the right caution: its weekly correlation swung between -0.1 and 0.1, so it was "a high variance solution that got lucky". The signal itself is plausible, because a close well below the minute's high often bounces a little.
- **A trader's feature list.** Rafal Radwanski [shared indicators](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/308100) such as z-scores of price, candle shadows and range, with a score of 0.0356 in training. Another participant got 0.023 from them without overlap.
- **Purged folds and market types.** BiteMe [described a pipeline](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/299458) with purged K-fold and hand-labelled bull, bear and neutral periods.

## The technique matrix

![Matrix of techniques against the eight teams with writeups](/imgs/blogs/kaggle-g-research-crypto-forecasting-solutions-13.webp)

Read the matrix by row. Empty means "not reported", not "tried and rejected". Seven of the eight teams used LightGBM. The exception is Patrick Yam's transformer.

Four of the eight gave the model an explicit market average, and Yam's network could learn one. That is the clearest common thread, and it follows directly from the target. Six of the eight blended several models or variants. The two best-ranked ones did not blend different models at all, although GABA took a median over folds.

The two-label split appears only at ranks 13 and 23. It gave a large offline gain and did not lead to a top finish. One possible reason, which nobody has confirmed, is that gaps had become rarer. Forbes himself notes that the most recent data had the fewest.

| Team | Time reported | Rough time per market minute |
| --- | --- | --- |
| Maddux (2nd) | 25 min setup, 50 minutes of data per second | 0.02 s |
| bturan19 (9th) | about 6 hours | 0.17 s |
| Forbes (13th) | about 7 hours | 0.19 s |
| GABA (3rd) | near 9 hours | 0.25 s |

The last column is my division by 129,600 minutes, a 90-day estimate. The gap between 0.02 and 0.25 seconds decided who could afford experiments and ensembles.

## What did not work

- **Tuning on the public board.** It held the answers. The same LightGBM fell from 0.0417 to 0.018 once the overlap was removed.
- **Hyperparameter tuning.** Forbes found gains small and inconsistent across periods. Maddux stopped early, because validation showed little effect. bturan19 and Kirderf barely tried.
- **Ensembles of similar models.** CatBoost and XGBoost next to LightGBM gave Forbes nothing. A neural network did.
- **Treating it as classification.** Forbes reports poor results. Predicting up or down discards the size of the move, and the metric rewards size.
- **PCA features and stacking.** Neither helped Forbes. A second-level model on top of noisy predictions mostly learns their noise.
- **One wide row with all 14 coins and 14 outputs.** This failed for Forbes with his models. GABA used all coins as inputs but one output per model, and Yam used 14 outputs with attention. So the lesson is about his setup, not about the idea.
- **Regularisation, augmentation and neutralisation** gave Maddux nothing he could measure.
- **The same coin from more exchanges** gave Forbes no significant gain.

## Lessons

1. **Read the label before the features.** The formula told GABA which features to build. The bug in it told Forbes and liyang.chen to train two models.
2. **Build inputs that look like the target.** If you are scored on "coin minus market", give the model "coin minus market" from the past.
3. **Measure your ruler.** Plot the score against one parameter. If the curve is jagged, fix the validation first.
4. **Prefer a simple model with fast experiments.** Two single-recipe LightGBM solutions took second and third.
5. **Budget the live loop early.** A quarter of a second per step rules out many designs. Check that live features equal training features, line by line.
6. **Discount offline scores.** Forbes went from about 0.05 to 0.019, and liyang.chen from about 0.05 to 0.016.
7. **Use the second slot as a hedge.** Two copies of one bet waste it. Two different training periods do not.

## What does not transfer to a real trading desk

- **There are no costs.** Suppose the leftover move has a typical size of 20 basis points, as in my toy example. A correlation of 0.0326 then predicts about 0.65 basis points for a one-sigma signal. Exchange fees alone are commonly several basis points per trade. A correlation this small can still be useful, but only with very cheap execution, longer holding periods, or as one signal among many.
- **The prediction is about a hedged position.** Earning "coin minus beta times market" means shorting a basket of up to 14 coins and adjusting it as beta moves. That is costly, and borrowing small coins is not always possible.
- **The beta switch is an artefact.** No market sets your exposure to zero because a data feed lost one bar. Its analogue in practice is a stale or broken feed, which you should detect and not trade on.
- **The metric ignores drawdowns.** A pooled correlation can look fine while all the profit comes from one wild week.
- **One three-month run is one sample.** A desk would ask for years and several market regimes. On this board, a good fortnight moved teams by hundreds of places.

What does transfer is the core discipline: walk-forward tests with gaps, residual targets, group-relative features, and suspicion of any single number. The same themes return in a second crypto competition, [DRW Crypto Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions), where the features were anonymous, and in [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions), where the metric itself became the story.

## References

Ranks and scores come from Kaggle's final private leaderboard; every other number is reported by the linked author or computed in this post.

**Competition**

- [Overview](https://www.kaggle.com/competitions/g-research-crypto-forecasting)
- [Data](https://www.kaggle.com/competitions/g-research-crypto-forecasting/data)
- [Code requirements](https://www.kaggle.com/competitions/g-research-crypto-forecasting/overview/code-requirements)
- [Leaderboard](https://www.kaggle.com/competitions/g-research-crypto-forecasting/leaderboard)
- [Host tutorial](https://www.kaggle.com/code/cstein06/tutorial-to-the-g-research-crypto-competition)
- [Evaluation metric clarification](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/291845)
- [Eval metric, target, weights](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/286778)
- [G-Research wrap-up article](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | Meme Lord Capital | no writeup |
| 2nd | Nathaniel Maddux | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution) · [comments](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/323098) |
| 3rd | GABA (sugghi) | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/gaba-3rd-place-solution) · [training](https://www.kaggle.com/code/sugghi/training-3rd-place-solution) · [inference](https://www.kaggle.com/code/sugghi/inference-3rd-place-solution) |
| 4th | cmanning | no writeup |
| 5th | Stamford009 | no writeup |
| 6th | yuto | no writeup |
| 7th | Patrick Yam | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/patrick-yam-7th-place-solution) · [comments](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/323250) |
| 8th | 404NOTFOUND | no writeup |
| 9th | bturan19 | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/bturan19-9th-place-solution-inference) · [inference](https://www.kaggle.com/code/bturan19/lgb-3fold-rollingagg-lagtarget-submissioninference) |
| 10th | mark4h | no writeup |
| 13th | Tom Forbes | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f) · [target notebook](https://www.kaggle.com/code/tomforbes/target-engineering) |
| 14th | T. Morimura | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/t-morimura-14th-place-final-submission) · [inference](https://www.kaggle.com/code/takeshimorimura/14th-place-final-submission) |
| 23rd | liyang.chen | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/liyang-chen-calm-down-even-if-you-got-negative-sco) |
| 37th | Kirderf | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/kirderf-37th-place-approach-in-the-g-research-cryp) |

**Discussion threads**

- [Top scores without future data](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/290265)
- [Expected private scores](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/297131)
- [First update posted](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/308221)
- [The glitch hypothesis](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/308564)
- [Analysis of the updates](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/317569)
- [Before the final update](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/319511)
- [Analysis of the final update](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/322899)
- [The final shakeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/323055)
- [Is there any info on the winning solution](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/325776)
- [Third-party solution summary](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/327751)
- [Jane Street winner ported to crypto](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/286676)
- [Moving-average silver notebook](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/325280)
- [List of features](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/308100)
- [Share my own pipeline](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/299458)

**Code and earlier work**

- [Strict LightGBM baseline](https://www.kaggle.com/code/julian3833/proposal-for-a-meaningful-lb-strict-lgbm)
- [Recreating the target](https://www.kaggle.com/code/alexfir/recreating-target)
- [Are we training on an inaccurate target](https://www.kaggle.com/code/gengdaiziwang/are-we-training-models-on-an-inaccurate-target)
- [Embargo cross-validation](https://www.kaggle.com/code/nrcjea001/lgbm-embargocv-weightedpearson-lagtarget)
- [Neural network on the weighted correlation](https://www.kaggle.com/code/lucasmorin/online-fe-nn-loss-shap)

**Related posts on this blog**

- [How Kaggle market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [DRW Crypto Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions)
