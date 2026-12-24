---
title: "Kaggle market competitions: cross-validation, leaked leaderboards and the shake-up"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How the best teams in Kaggle's trading competitions decided what to believe: purged and walk-forward folds, gap sizes, leaks that happen before the split, public leaderboards that meant nothing, and simulations of how much of a live ranking is luck."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "cross-validation", "purged-cross-validation", "data-leakage", "overfitting", "sharpe-ratio", "backtesting"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 32
---

> **TL;DR.** In a market competition you choose a model with one score and get ranked by another, months later. Three things sit between the two. **Leakage** makes your own score too high: in the toy below, features with no information at all reach a correlation of 0.72 under a random split and about zero under a walk-forward one. **Selection** makes the public score too high: the best of 300 worthless submissions looks great on 60 public days and earns nothing on the next 60. **Luck** moves everyone at the end: with 2,000 teams and a 60-day Sharpe metric, the best team in my simulation finishes in the top 10 between 7% and 27% of the time. The first two you can fix, with folds that respect time, a gap at least as long as the label, and few looks at the board. The third you can only measure. This post covers the techniques, the teams that used them, and where each one fails.

![Two entrants' ranks across successive leaderboards, each swinging by more than a thousand places](/imgs/blogs/kaggle-market-cv-and-the-shake-up-1.webp)

Look at the two lines above. In Jane Street's 2020 contest, Fred Farrell reported [about 3,217th on the public board and 17th](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/fred-farrell-3217th-17th-place-simple-lstm-model-w) on an early live rerun. The final board has him 1,174th. In Ubiquant, one entrant went from [10th to 1,850th to 50th to 134th to 19th](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327574). Neither changed a line of code after the deadline. Only the days being scored changed.

This is called a *shake-up*. The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) lists the famous cases. Here we take the thing apart: which part is a mistake, which part is chance, and what a careful team does about each.

## Three scores for one model

Every entrant deals with three numbers:

1. **The local score.** You hide part of the training data, train on the rest, and score yourself on the hidden part. Doing this several times with different hidden parts is *cross-validation*, or CV. Each hidden part is a *fold*.
2. **The public leaderboard score.** Kaggle scores your submission on data you do not see (or are not supposed to use).
3. **The private score.** It decides the ranking. In most of these contests it comes from market days that had not happened when you submitted.

You want the first number to predict the third. A useful way to think about the difference between them:

$$
\text{local} - \text{private} \approx \text{leakage} + \text{selection} + \text{change} + \text{noise}
$$

- **Leakage**: your model saw something about the hidden part that it will not see in real life.
- **Selection**: you tried many versions and kept the one with the best score, and part of that best score was luck.
- **Change**: the market behaves differently later.
- **Noise**: the private period is short, so its score is partly random even for a perfect process.

The first two are always positive, so they always flatter you. The last two can go either way. That difference matters, because averaging more folds shrinks noise and does nothing for leakage.

## Why a random split lies

The default in most machine learning courses is to shuffle the rows and cut them into five folds. With market data this fails for two separate reasons.

**Reason one: rows from the same moment are related.** On a day when the market falls 3%, nearly every stock falls. If half of that day's stocks are in training, the model learns "this was a bad day" and looks brilliant on the other half.

[Winton's 2015 contest](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016) is the clean example. An anonymous column called `Feature_7` turned out to be [a date identifier](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645), confirmed by the host after the close. Random folds let a model memorise each date. Splitting by `Feature_7` ["killed most increases"](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584), as one participant put it. In Ubiquant, one person reported [about 0.16 when grouping folds by time step and 0.23 to 0.24](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/303627) when grouping by stock, on the same data. The final winning score was 0.127.

**Reason two: labels overlap.** Many targets are returns over several days. If the target is the return over the next 10 days, then today's target and tomorrow's cover nearly the same stretch.

![Two rows of day cells: a ten-day label made on day 1 and one made on day 2 share nine of their ten days](/imgs/blogs/kaggle-market-cv-and-the-shake-up-2.webp)

Nine of ten days are shared. Put today in training and tomorrow in validation, and the model has almost seen the answer. The same thing happened without any calendar in the 2012 [bond contest](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016): each row held the last ten trades of a bond, so neighbouring rows shared nine of them. The fix there was to [hold out whole bonds](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833), because the test set contained different bonds.

That gives the general rule: **split along whatever separates your training data from the real test.** If the test is the future, split by time. If it is new bonds, split by bond.

### Four splits, one worthless dataset

How large is the effect? The script below builds a market where nothing can be predicted. There are 20 stocks, 600 days and a 10-day label. The features are three random walks unrelated to the label, plus the stock's number. Any score above zero is an artefact of the split.

```python
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, GroupKFold

H, DAYS, STOCKS = 10, 600, 20                    # label horizon, days, stocks

def make(seed):
    rng = np.random.default_rng(seed)
    daily = rng.normal(0, 1, (DAYS + H, 1)) + rng.normal(0, 1, (DAYS + H, STOCKS))
    label = np.stack([daily[t + 1:t + 1 + H].sum(0) for t in range(DAYS)])
    slow = rng.normal(0, 1, (DAYS, 3)).cumsum(0)  # three slow, useless series
    X = np.stack([np.column_stack([np.tile(slow[t], (STOCKS, 1)),
                                   np.arange(STOCKS)]) for t in range(DAYS)])
    day = np.repeat(np.arange(DAYS), STOCKS)
    return X.reshape(-1, 4), label.reshape(-1), day

def walk_forward(day, gap, n=5, test=80):
    for k in range(n):
        start = DAYS - (n - k) * test
        yield (np.where(day < start - gap)[0],
               np.where((day >= start) & (day < start + test))[0])

def score(X, y, folds):
    out = []
    for tr, te in folds:
        m = ExtraTreesRegressor(60, min_samples_leaf=5, n_jobs=-1, random_state=0)
        out.append(np.corrcoef(m.fit(X[tr], y[tr]).predict(X[te]), y[te])[0, 1])
    return np.mean(out)

rows = {k: [] for k in ("random rows", "whole days, shuffled",
                        "walk-forward, no gap", "walk-forward, 10-day gap")}
for seed in range(12):
    X, y, day = make(seed)
    rows["random rows"].append(score(X, y, KFold(5, shuffle=True, random_state=0).split(X)))
    d = np.random.default_rng(seed).permutation(DAYS)[day]        # shuffle whole days
    rows["whole days, shuffled"].append(score(X, y, GroupKFold(5).split(X, y, d)))
    rows["walk-forward, no gap"].append(score(X, y, walk_forward(day, 0)))
    rows["walk-forward, 10-day gap"].append(score(X, y, walk_forward(day, H)))
for k, v in rows.items():
    print(f"{k:26s}{np.mean(v):+.3f}  +/- {np.std(v, ddof=1) / len(v)**.5:.3f}")
```

```console
random rows               +0.715  +/- 0.005
whole days, shuffled      +0.582  +/- 0.011
walk-forward, no gap      +0.003  +/- 0.023
walk-forward, 10-day gap  -0.025  +/- 0.022
```

![Bars of the four split scores: 0.715 and 0.582 for the shuffled splits, close to zero for the two walk-forward ones](/imgs/blogs/kaggle-market-cv-and-the-shake-up-3.webp)

The second bar is the one to remember. Keeping whole days together is the standard advice, and here it removes only a fifth of the fake score. The features are slow, so a day's values look like those of the day before. The label is slow too, because of the overlap. The model finds the nearest training day and copies its answer.

The last two rows are both zero within their error bars, so in this setup the gap made no visible difference. That is worth explaining, and the next section does.

## Technique 1: walk-forward validation

**What it is.** Train on the past, test on the block that follows, move forward, repeat. The model never sees anything later than its test block. If the training window grows each time it is called *expanding*; if it slides with a fixed length it is *rolling*.

**Why it suits these contests.** It copies what the final ranking does. It also punishes a model that relies on a relation that is fading, which a shuffled split rewards.

**Who used it, and how:**

- **Two Sigma Financial Modeling, 2nd.** [Four folds](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing), all validating on later timestamps. One of them trained on 0 to 658 and validated on 1249 to 1812, skipping the middle third entirely.
- **G-Research, 2nd.** Nathaniel Maddux used [six folds](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution), typically 40 weeks of training, a 1-week gap and 40 weeks of testing, each starting 20 weeks after the last. The span is 40 + 1 + 40 + 5 × 20 = 181 weeks, nearly the whole file.
- **Jane Street 2024, 2nd and 8th.** Both tested on the last few hundred days and replayed them as if live, including the daily model updates. More on that below.
- **Optiver Trading at the Close, 1st.** The plainest version: [train on 400 days, hold out the last 81](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution). No folds at all. The author, hyd, said it tracked the leaderboard well.

**Assessment.** This should be your default when the test is in the future. Its cost is data: early folds train on little history, and the first stretch is never tested. Maddux's overlapping folds are a sensible answer. He wanted many folds for a steady average and long folds so that each model resembles the final one, and he paid with folds that are not independent. So six overlapping folds carry less evidence than six separate ones, and an error bar computed as if they were independent is too narrow.

**When it fails.** When the test period is not simply "the next bit of the future". In Winton the test days were mixed in among the training days, so several top finishers [distrusted local CV](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) and leaned on the public board. That was reasonable there and would have been a disaster in most of the later contests.

## Technique 2: purging and the embargo

Walk-forward uses each stretch of history as a test only after everything before it. If you want every block to serve as a test, you need training data on both sides of it. Then both edges can leak, and you must clean them.

![A test block with a purged strip on each side and an extra embargo strip after it, with one training label reaching into the test](/imgs/blogs/kaggle-market-cv-and-the-shake-up-4.webp)

- **Purging** deletes training rows whose label period overlaps the label period of a test row. With a 10-day label, that is the days just before the block (their labels reach into it) and just after it (the test labels reach into them).
- **The embargo** deletes a further strip after the block. A training row from just after the test may use rolling features that still contain test days, and markets have some memory of their own.

Both terms are usually credited to Marcos López de Prado's book *Advances in Financial Machine Learning* (2018).

**A worked example.** The label on day $t$ covers days $t+1$ to $t+10$. The test block is days 100 to 119. Its first label covers 101 to 110. A training row from day 91 covers 92 to 101, which touches it, and day 90 covers 91 to 100, which does not. So strictly you drop days 91 to 99, nine rows. Dropping ten is the usual rounding, and it costs one day. On the other side, the last test label covers 120 to 129, so days 120 to 128 go as well. If your slowest feature is a 20-day average, a training row on day 129 still contains test days 110 to 119. Extend the cut to day 138 if you want that gone too.

### How big a gap, and when does it matter?

The first toy found no benefit from the gap. The reason is geometry. The leak sits at the edge of the test block, and those blocks were 80 days long. Ten contaminated days get averaged with seventy clean ones, and in walk-forward there is only one edge.

This script changes the block length. Blocks of consecutive days are dealt out to five folds, first with no purge and then with ten days removed on each side.

```python
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
DAYS, STOCKS = 600, 20

def make(horizon, seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 1, (DAYS + horizon, 1)) + rng.normal(0, 1, (DAYS + horizon, STOCKS))
    y = np.stack([r[t + 1:t + 1 + horizon].sum(0) for t in range(DAYS)])
    slow = rng.normal(0, 1, (DAYS, 3)).cumsum(0)         # no link to y at all
    return np.repeat(slow, STOCKS, 0), y.reshape(-1), np.repeat(np.arange(DAYS), STOCKS)

def block_cv(X, y, day, block, gap, n_folds=5):
    """Blocks of consecutive days dealt to folds; drop `gap` days beside each test block."""
    fold = (np.arange(DAYS) // block) % n_folds
    out = []
    for f in range(n_folds):
        test = fold == f
        near = np.convolve(test, np.ones(2 * gap + 1), "same") > 0
        tr, te = ~near[day], test[day]
        if tr.sum() < 1000:
            return np.nan
        m = ExtraTreesRegressor(40, min_samples_leaf=5, n_jobs=-1, random_state=0)
        out.append(np.corrcoef(m.fit(X[tr], y[tr]).predict(X[te]), y[te])[0, 1])
    return np.mean(out)

print("block (days)   1-day label   10-day label   10-day label, purged")
for block in (1, 5, 20, 60, 120):
    v = [[block_cv(*make(h, s), block, g) for s in range(12)]
         for h, g in ((1, 0), (10, 0), (10, 10))]
    print(f"{block:12d}" + "".join(f"{np.mean(c):+14.3f}" for c in v))
```

```console
block (days)   1-day label   10-day label   10-day label, purged
           1        -0.001        +0.533          +nan
           5        +0.013        +0.379          +nan
          20        +0.007        +0.161        -0.017
          60        -0.012        +0.056        +0.008
         120        -0.012        +0.009        -0.005
```

![Leaked correlation falling from 0.53 to 0.01 as the test block grows from 1 to 120 days, with the one-day label flat at zero](/imgs/blogs/kaggle-market-cv-and-the-shake-up-5.webp)

Three lessons are in that table:

1. **The leak depends on label length divided by block length.** A 10-day label with 20-day blocks leaves a fake 0.16, larger than the winning Ubiquant score. With 120-day blocks it is within noise.
2. **Purging works where it can be applied.** The `nan` rows are blocks so short that every training day lies within ten days of some test day. Nothing is left to train on.
3. **If the label does not span days, there is nothing to purge.** The one-day column is flat.

The third point settles an old argument. In Jane Street 2020, most people purged. Dmitry Yudin, 39th, [tested whether he had to](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code). He grouped consecutive days into blocks and varied the length from 1 day to 100. If there were a leak between days, short blocks would score higher. After "tons of experiments" he saw no such effect, and concluded that the features were probably intraday. Mixing rows from the *same* day did leak, visibly. He settled on 50-day blocks with no gap.

**Assessment.** Yudin's experiment is one of the most reusable ideas in the whole set of writeups. It costs one loop, and it measures the leak instead of assuming it. If your score falls as blocks get longer, you have a leak, a relation that decays, or both. A purge at fixed block length tells the two apart.

### Gaps teams really used

![Bars to scale of validation gaps from 2.6 days to 200 days](/imgs/blogs/kaggle-market-cv-and-the-shake-up-6.webp)

| Team | Gap | What it protects against |
| --- | --- | --- |
| G-Research 3rd (sugghi) | [3,750 minutes](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/gaba-3rd-place-solution), about 2.6 days, both sides | the rolling beta window inside the target |
| G-Research 2nd (Maddux) | 1 week | overlap plus slow features |
| Ubiquant 5th (ricopue) | [10 time steps](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/ricopue-5th-place-solution-single-nn-model), 20 folds | overlap |
| Jane Street 2020 1st (Yirun) | [31 days](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s), 5 folds | unknown rolling features in anonymous data |
| DRW 1st | [about two months](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st) each side | patterns that only hold nearby in time |
| Jane Street 2024 2nd (Patrick Yam) | [120 days](https://www.youtube.com/watch?v=lfzzPZZyzjE) of unscored online learning | the months between training and live scoring |
| Jane Street 2024 8th (Evgeniia Grigoreva) | [200 days](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) as a stress test | a model that goes stale |

The short gaps and the long ones do different jobs. A gap of days removes overlap. A gap of months asks a harder question: does this still work when the model has seen nothing recent?

Grigoreva's result shows why the second question is worth asking. A frozen model, tested 200 days after its training ended, scored **0.0011**. The same model with daily updates scored **0.0136**. An ordinary test that begins the day after training would have hidden most of that. The [competition post](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) has the full table, and the [online learning post](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase) covers the updates themselves.

**When it fails.** A long gap throws away recent data, which is often the most relevant. It also makes the model look worse than it will be, if you plan to retrain right up to the deadline. Use the long gap to *choose* between designs. Do not read it as a forecast of the final score.

## Technique 3: training on the future, on purpose

Blocked K-fold trains on data from after the test block. Purging removes the direct overlap, but the model still learns about 2019 partly from 2020. sugghi's [embargo cross-validation](https://www.kaggle.com/code/nrcjea001/lgbm-embargocv-weightedpearson-lagtarget) in G-Research and Davide Stenner's [purged K-fold](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg) in Ubiquant both work this way, and they finished 3rd and 2nd.

Is that wrong? It depends on what the folds are for. The Ubiquant winners, K I Y, [separated the two jobs](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy) more clearly than anyone:

- **To choose features and settings**, they used purged group splits and time-series splits. Here an honest score matters.
- **To train the final models**, they used plain K-fold. The test set lies entirely in the future, so every training row is legitimately past data. K-fold gives several models that have each seen most of history.

The danger is in the second step. Each fold decides when to stop training by watching its hidden block, and in a leaky fold the score keeps improving too long. So they capped the number of boosting rounds and epochs, which they called "limited training KFold". They checked the scheme on a self-made test: train on time steps 0 to 1000, test on 1001 to 1202.

Their second submission is the nearest thing to a control. It had more features, no cap, and no supplemental data. It scored 0.115796, silver range, against 0.126987 for the winner.

**Assessment.** The separation is right and most people miss it. The control is weaker evidence than it looks, because three things changed at once, and the authors themselves said so. They also said they were ["lucky enough that the market conditions made our model smile"](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy).

Stenner's detail deserves copying too. He picked the number of trees from the CV correlation *across* folds instead of letting each fold stop at its own best moment. Stopping each fold at its own peak and then averaging the peaks is a small act of selection repeated five times.

### Combinatorial purged CV

A walk-forward test gives one path through history: one sequence of test results. Combinatorial purged cross-validation (CPCV) gives several. Cut history into $N$ blocks and test on every possible choice of $k$ of them.

![A grid of 15 columns and 6 rows: each column is a split with two test blocks, and every block is tested five times](/imgs/blogs/kaggle-market-cv-and-the-shake-up-7.webp)

With $N=6$ and $k=2$ there are $\binom{6}{2}=15$ splits. Each block is tested in $15 \times 2/6 = 5$ of them, so you can assemble five complete test histories instead of one.

It appears in three writeups I know of: [Erik's LSTM](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/the-moomins-my-perhaps-over-complicated-lstm-solut) in Jane Street 2020 (final rank 2,267), the [62nd place](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/370161) in JPX, and [15th](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) in Mitsui.

**Assessment.** The attraction is a distribution of outcomes instead of one number. The catch is that all five histories come from the same six blocks of market. They show how sensitive your result is to the *training* sample. They cannot tell you about conditions that never occurred. And with 15 fits per idea, it is expensive. No top-five team in these contests reported using it, which proves little, but suggests that it is not the missing ingredient.

## Technique 4: fit everything inside the fold

A perfect split does not help if information crosses before the split is made. These leaks are harder to spot, since the fold code looks right.

### The encoder that saw the answers

This is the most valuable leak fix in the series. In Jane Street 2020 a popular public notebook compressed the features with a small neural network, trained with the labels, and only then ran cross-validation. The network had already seen the validation labels, and it could pass them on through the compressed features.

Yirun noticed, and [trained the encoder together with the main model inside each fold](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s). His team won, and he reports that this model alone would still have been first. The [competition post](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) reproduces the leak on pure noise: a validation AUC of 0.823 with the encoder outside the fold and 0.496 inside, where 0.5 is a coin flip.

The rule covers more than neural networks. Anything that *learns* from rows belongs inside the fold: feature selection by correlation with the target, target encoding, clustering, PCA, scaling. The amount of damage differs. Scaling with full-sample statistics is usually minor. Selecting 100 features out of 1,000 by their correlation with the full-sample target is not.

### Filling holes with the future

![A price row with two missing days: forward fill repeats Monday, while backfill copies Thursday's price into Tuesday and Wednesday](/imgs/blogs/kaggle-market-cv-and-the-shake-up-8.webp)

On Tuesday nobody knew Thursday's price. Backfill puts it there, so a feature such as "one-day return" suddenly predicts the week. The 163rd-place team in Hull Tactical reported that [backfilling cost them about 0.6](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/163th-place-solution-sharpe-ratio-2-16) of score, against a final 2.16.

Other versions from the same family:

| Leak | Where | What happened |
| --- | --- | --- |
| `ffill` and `bfill` on a whole table | [JPX winner](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) | a stock with no price inherited the price of the company in the row above, so scores depended on row order |
| `np.roll` instead of a shift | G-Research, in the public fold code | the array wraps round, so the first rows borrow values from the end |
| Shuffling with a guessable seed | [DRW](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions) | participants recovered the order of the test rows and scores reached 0.95, where honest ones were near 0.1 |
| Distillation target built on all data | Jane Street 2020, 39th | Yudin found it hours before the deadline and went back to an older model |

**A test that catches most of these.** Take any date $t$. Compute your features from the full file, then again from a file cut off at $t$. The values at $t$ must be identical. If they differ, something looked ahead. It takes ten lines, needs no model, and would have caught the backfill, the roll and the row-order bug.

**Assessment.** For real work this is the most transferable section of the post. Split schemes are a matter of degree. A feature that reads the future is simply wrong, and live trading will show it on the first morning. The [reverse engineering post](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data) covers the opposite case, where teams looked for such holes on purpose.

## The public leaderboard: four kinds, four levels of trust

"Trust your CV, not the leaderboard" is good advice that hides an important detail. How much a public score is worth depends on which rows it uses.

![Four time lanes showing the public window inside training, after training, interleaved with the private rows, and mixed by date](/imgs/blogs/kaggle-market-cv-and-the-shake-up-9.webp)

**Inside the training file.** In G-Research, JPX, Mitsui and Hull the public period was part of the data you had downloaded. The hosts said so. Mitsui's was the last 90 training dates, and Hull's the last 180. A model trained on everything has seen the answers.

Julián Peller measured the effect in G-Research. The same LightGBM scored [0.0417 with the overlap](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/290265) and **0.018** [without it](https://www.kaggle.com/code/julian3833/proposal-for-a-meaningful-lb-strict-lgbm). More than half the score was memory. The useful response was social: participants agreed to train only on earlier data and swapped honest scores by hand in a forum thread. What the board still tells you is whether your notebook runs, and that has real value.

**Hidden history.** In both Jane Street contests, Ubiquant and Optiver, the public rows were later than training and not visible. This is an honest test on one period. Treat it as one more fold: worth something, but not worth more than your own folds put together. In Jane Street 2020, Martin BB finished third after using it as a stopping rule. He [picked the number of epochs](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) by retraining and submitting, and defended this on the grounds that a million rows is a large sample. One setting with a smooth effect, judged on a million rows, is a mild use. Hundreds of ideas judged the same way is not.

**Shuffled together.** In DRW the public and private rows came from the same stretch, with 49% used for the public score. In principle that is the most informative kind. Of the top 100 public teams, 50 stayed in the private top 100. At the very top it was less helpful: public 1st finished 2nd, but public 8th finished 809th.

**Dates mixed with training.** Winton again. The test days came from the same period as the training days, so the board was a fair sample of the final exam.

### When the board pointed the wrong way

In [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions), Paul Perry reran ten public models and [listed](https://github.com/paulperry/kaggle/tree/master/two-sigma-financial-modeling) their holdout, public and private scores. The rank correlation with the private score was **+0.27** for the simple holdout and **-0.42** for the public board. Ten hand-picked models are weak evidence. But the public top three [fell to 925th, 948th and 912th](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29524), which agrees.

It is fair to add a counterweight. Across more than a hundred Kaggle contests of all types, [Roelofs and colleagues](https://papers.nips.cc/paper_files/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html) found little evidence of substantial overfitting to the public board. Market contests break the condition that makes this true. In an image contest the public and private rows are usually drawn from the same pool. Here they are different months.

### Every look costs

Now the selection term. Suppose you have no skill whatsoever and submit $n$ random strategies, scored by a daily Sharpe ratio (average daily result divided by its standard deviation) on 60 public days. You keep the best.

```python
import numpy as np
rng = np.random.default_rng(0)
PUB, PRI, SIMS = 60, 60, 4000
print("submissions  public score of pick  private score of pick")
for n in (1, 10, 100, 300):
    pub = rng.normal(0, 1, (SIMS, n)) / PUB ** 0.5
    pri = rng.normal(0, 1, (SIMS, n)) / PRI ** 0.5
    i = pub.argmax(1); r = np.arange(SIMS)
    print(f"{n:11d}  {pub[r, i].mean():20.3f}  {pri[r, i].mean():21.3f}")
```

```console
submissions  public score of pick  private score of pick
          1                -0.002                  0.002
         10                 0.199                  0.003
        100                 0.323                 -0.002
        300                 0.372                 -0.000
```

![The public score of the best pick climbs with the number of submissions while its private score stays at zero](/imgs/blogs/kaggle-market-cv-and-the-shake-up-10.webp)

With 300 tries you reach 0.372 in public, close to the score that won JPX, from pure noise. Nothing carries over. Your local CV has the same problem if you run it 300 times, only less severe, because it normally covers many more days.

What teams did about it:

- **Do not look.** Yudin decided at the start to use the board only to check that code ran. Otherwise, he wrote, the temptation would be "too difficult to resist". Maddux made [two submissions in total](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution).
- **Raise the bar for accepting a change.** The second-placed Two Sigma team kept a new model only if [the cumulative score curve was above the old one at every timestamp, in all four folds](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing). A lucky week cannot pass that.
- **Only record real improvements.** The [Ladder](https://arxiv.org/abs/1502.04585) by Blum and Hardt does this formally: the board shows a new best score only when it beats the old one by a set margin. You can run it on yourself, with a holdout script that prints "no change" unless the gain exceeds one standard error.

**Assessment.** Discipline of this kind is cheap and dull, and the results suggest that it pays: the examples above finished 39th, 2nd and 2nd. That is survivorship, of course. Plenty of people ignored the board and finished nowhere, and they did not write about it.

## Technique 5: read the folds, not the average

You have clean folds and two candidates. Which is better? Usually people compare averages. Morim, 97th in Mitsui, published [all ten fold scores](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/97th-place-solution) for two submissions, so we can see how little an average can say. Each fold is 73 days, the length of the live period.

![Ten pairs of fold scores for two submissions, beside their averages and their live scores, which come out in the opposite order](/imgs/blogs/kaggle-market-cv-and-the-shake-up-11.webp)

| | CV mean | Standard deviation across folds | Live score |
| --- | --- | --- | --- |
| Sub 1 | 0.304 | 0.162 | 0.242 |
| Sub 2 | 0.194 | 0.175 | 0.385 |

By the averages, Sub 1 wins easily, 0.304 against 0.194. Live, the order flipped.

Now do the comparison properly, fold by fold. The mean difference is 0.110. The standard deviation of the ten differences is 0.276, so the standard error is $0.276/\sqrt{10} = 0.087$. The difference is 1.26 standard errors from zero, and Sub 1 won only six folds of ten. That is no evidence worth acting on. For the same gap to reach two standard errors you would need about $(2 \times 0.276/0.110)^2 \approx 25$ folds, or 1,825 days, roughly seven years of trading.

So the flip was not bad luck in a clear case. The case was never clear. (My calculation treats the folds as independent, which is generous.)

The same reading applied to the DRW winner: six fold scores of [0.196, 0.160, 0.034, 0.142, 0.146 and 0.111](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st). Their mean is 0.131 and the live result was 0.140. But one block scored 0.034, and nothing said the live period would not resemble that one.

Practical habits from the writeups:

- **Compare in pairs.** Subtract fold by fold before averaging. Both models face the same market in each fold, so much of the noise can cancel. In Morim's case it did not, because the two submissions behaved oppositely (their fold scores correlate at -0.34).
- **Repeat over seeds.** Martin BB [reran each experiment up to eight times](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-), because the random starting weights alone moved the score.
- **Test the validation itself.** Maddux's advice: plot the score against one parameter, such as the number of leaves. A smooth curve with a bend or a peak means your setup can measure something. A jagged one means that most of your decisions so far were noise.
- **Match the fold to the exam.** Morim used 73-day folds because the live window was that long. The [10th-placed Mitsui entry](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668589) did the same. The *spread* of such folds is then a direct forecast of how lucky or unlucky you may be.

**Assessment.** If you take one habit from this section, make it the paired difference with its standard error. It needs no new model runs, and it stops the most common mistake, which is to treat 0.304 against 0.194 as a result.

## Live-phase luck: how much of a rank is skill?

Assume now that you did everything right. The live period still has to be long enough to tell good from lucky.

### The noise floor

Suppose a strategy has no skill. Its Sharpe ratio measured over $T$ independent days is still not zero. It scatters around zero with a standard deviation of about $1/\sqrt{T}$. For 60 days that is $1/\sqrt{60} = 0.129$ per day, or about 2.05 when annualised.

![A bell curve of no-skill scores over 60 days, with the JPX winning score of 0.381 to the left of the best score expected from 2,000 random entries](/imgs/blogs/kaggle-market-cv-and-the-shake-up-12.webp)

Two thousand teams each draw once from that curve. The best draw will be about 3.4 standard deviations out, near 0.44. [JPX](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) was scored on roughly 60 trading days, had 2,033 teams, and was won with **0.381**. A contest where nobody had any skill could easily have produced a higher winning score. That does not prove that the winner had none. It says the ranking cannot show it.

Now try the same check on [Mitsui](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions). Over 73 days the noise is about 0.117, and the best of 1,711 no-skill entries should land near 0.40. The winner had 0.638, and the top four were all above 0.54. That looks like more than chance, with two warnings. The targets there overlap across days, so the true noise is larger than 0.117. And a [constant ranking](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution) that ignored all inputs scored 0.387. It went from -0.273 to 0.171 to 0.387 over the updates without changing a single prediction.

### How long a contest must be

Next question: if some teams really are better, will the ranking find them? In this simulation each of 2,000 teams gets a true daily Sharpe drawn from a bell curve with a given spread. Then we add measurement noise and look for the best team.

```python
import numpy as np
rng = np.random.default_rng(0)
TEAMS, SIMS = 2000, 2000

def contest(days, spread):
    """Daily-Sharpe contest. True skill ~ N(0, spread), measured over `days`."""
    best, top10, overlap, win = [], [], [], []
    for _ in range(SIMS):
        skill = rng.normal(0, spread, TEAMS)
        score = skill + rng.normal(0, days ** -0.5, TEAMS)   # SE of a daily Sharpe
        rank = (-score).argsort().argsort() + 1
        order = (-skill).argsort()
        best.append(rank[order[0]])
        top10.append(rank[order[0]] <= 10)
        overlap.append((rank[order[:100]] <= 100).mean())
        win.append(score.max())
    return np.median(best), np.mean(top10), np.mean(overlap), np.mean(win)

print("days  spread  best team's median rank  in top 10  top-100 kept  winning score")
for days in (60, 250, 1000):
    for spread in (0.0, 0.05, 0.10):
        b, t, o, w = contest(days, spread)
        print(f"{days:4d}  {spread:5.2f}  {b:23.0f}  {t:9.0%}  {o:12.0%}  {w:13.3f}")
```

```console
days  spread  best team's median rank  in top 10  top-100 kept  winning score
  60   0.00                      983         0%            5%          0.444
  60   0.05                      205         7%           17%          0.476
  60   0.10                       38        27%           32%          0.560
 250   0.00                     1019         0%            5%          0.217
 250   0.05                       35        29%           33%          0.277
 250   0.10                        4        73%           55%          0.406
1000   0.00                      982         0%            5%          0.109
1000   0.05                        4        71%           55%          0.203
1000   0.10                        1        96%           75%          0.361
```

![Grid of the chance that the best team finishes in the top 10, rising from 7% at 60 days to 96% at 1,000 days with wide skill](/imgs/blogs/kaggle-market-cv-and-the-shake-up-13.webp)

Read the row for 60 days and a spread of 0.05. That spread is not small: one team in six has a true annualised Sharpe above 0.8, relative to the field's average. The best team of all 2,000 typically finishes around 205th. Only 17 of the 100 best teams make the top 100.

Look also at the last column. **Shorter contests have higher winning scores.** The no-skill winner gets 0.444 over 60 days and 0.109 over 1,000. An impressive number from a short window is a warning.

Real teams' errors are correlated, because they hold similar positions, so this simulation is only a rough guide. Shared errors move everyone together and shuffle the ranks less than my independent ones do.

### Why some contests hold still

Not every market contest is a lottery. In [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) the top three kept their exact places through all six live updates. The most likely reason is the metric. It adds up squared errors over millions of rows, so each day contributes thousands of partly independent observations. A Sharpe-type score collapses each day into one number.

| Score type | One observation is | Contests | Ranking |
| --- | --- | --- | --- |
| Sum of errors over rows | one stock at one moment | Jane Street 2024, Optiver Close | steady at the top |
| Correlation per time step, averaged | one time step | Ubiquant | large moves early, calmer later |
| Sharpe of daily results | one day | JPX, Mitsui, Two Sigma News | mostly noise over 60 to 130 days |

This table is my reading of the evidence, not a controlled comparison. The contests differ in much else, including whether models could update.

One more trap: a live board looks more stable than it is. Every update rescores all days so far, so consecutive boards share most of their data. For pure noise with equal-length updates, the correlation between the score after $k$ periods and after $k+1$ is $\sqrt{k/(k+1)}$: 0.71, then 0.82, then 0.87. The [observed values in JPX](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/350470) were 0.58, 0.79 and 0.81. "The ranking is settling down" is exactly what noise looks like on a cumulative board.

### The part that looks like luck and is not

Some of the wildest moves were software failures:

- **A missing stock.** Fritz Cremer went from 37th to 2,786th in [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions). One line misbehaved whenever any stock was absent. His [post-mortem](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/300746) puts the fixed version around 76th.
- **A rescaled stock.** Stas Sl fell from 1st to 1,259th at the first update of the same contest and ended 154th. His [leading suspect](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/kaggle-is-hard-my-journey-1st-public-154-private) was a reverse split that cut one company's share sizes to an eighth.
- **Plain crashes.** Kaggle staff reported that roughly 15% of Ubiquant submissions [failed at the first live update](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/324898). hyd's was among the failures, then recovered to finish third.
- **Slow leaks of memory.** The 15th-placed Mitsui team's other pipeline scored 0.357 in one round and [failed in the next](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th).

**Assessment.** These are the cheapest places to find. Before you submit, replay your last fold through the real API with one stock removed, one stock's sizes divided by eight, a day with no data, and twice as many days as expected. No modelling idea in this series has as good a ratio of effort to places.

## Technique 6: choosing the final two

Most contests score your best of two selected submissions. That makes the choice a small betting problem.

![Three panels comparing the chance of passing the medal bar: 7.9% for a blend, 15.9% for one model, 29.2% for two separate submissions](/imgs/blogs/kaggle-market-cv-and-the-shake-up-14.webp)

Say you have two equally good, uncorrelated models, and the medal bar sits one standard deviation above the score you expect.

- **One model alone** clears the bar with probability 15.9%.
- **An equal blend** has the same expected score and only $1/\sqrt{2}$ of the noise. The bar is now 1.41 standard deviations away, and the chance falls to **7.9%**.
- **Both, submitted separately**: at least one clears it with probability $1-(1-0.159)^2 = $ **29.2%**.

This ignores that blending two good models usually also raises the expected score, which is the reason to blend in the first place. When that gain is small, variance is your friend. Morim did this openly: two unrelated submissions, not blended, "to increase the probability of ranking high when luck was on my side". The eighth-placed [Ubiquant entry](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution) used its two slots for one model tilted towards falling markets and one towards rising ones, with a reported gain of 0.001 to 0.002.

The opposite mistake is common too. After Two Sigma Financial Modeling closed, people [posted better submissions they had not selected](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29546). John Ma finished 8th with 0.02895 and had one at 0.0336. That feels painful, but with hundreds of attempts, one of them will always look better afterwards. It is the selection effect again, seen from behind.

**Assessment.** As a contest tactic this is correct. As an investment habit it is exactly backwards. A contest pays for being extreme and charges nothing for being terrible. A fund pays for both.

## Who did what

![Ten teams as columns and six validation habits as rows, with filled cells where the team reported the habit](/imgs/blogs/kaggle-market-cv-and-the-shake-up-15.webp)

An empty cell means that the team did not mention it, not that they did not do it. Two patterns stand out. Leaving a gap is close to universal among teams that wrote anything about validation. Judging by the whole curve, or matching folds to the live window, is rare, although both are cheap.

I should be clear about what this evidence is. These are teams that finished well and chose to write. Third place in JPX [selected its settings on rows inside the training data](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions), which is as wrong as validation can be. Over 60 days, good practice improves your odds and guarantees nothing.

## What did not work

- **Shuffled folds, even over long chunks.** Patrick Yam tried grouped K-fold over 100-day chunks in Jane Street 2024 and [dropped it](https://www.youtube.com/watch?v=lfzzPZZyzjE), because it disagreed with the leaderboard. Rewarding a model for knowing the future is a poor guide when models must adapt day by day.
- **Any single scheme in DRW.** Experienced people [reported](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/583000) that neither plain nor time-ordered folds tracked the board. The published teams each chose a different compromise.
- **Reading a contaminated board by its skilled users.** Maddux estimated an honest score of about 0.08 from experts with modest public numbers. The winning live score was 0.0326. The idea was clever, and the number was more than double what anyone achieved.
- **Complex models with excellent CV.** In Winton, Willie Liao's boosted ensemble ["worked great in cv but failed on both"](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) boards. A weighted median placed 52nd.
- **Tuning the start date of the data.** sugghi chose where training begins by comparing validation scores and later called it a mistake, since each start date changes which data is being scored.

## A procedure you can copy

1. **Write down how the test differs from training.** Later in time? New assets? A gap of months? Split along that line.
2. **Find the label's horizon and the slowest feature.** Purge at least the horizon. Add the feature window if you train on both sides of the test.
3. **Run the block-length experiment.** Score 1, 5, 20 and 60-day blocks with no gap. A slope means a leak or decay. Add the purge to find out which.
4. **Run the cut-off test on every feature.** Same value at $t$ with and without the later rows.
5. **Set the fold length to the live window** and look at the spread, not only at the mean.
6. **Accept changes on paired differences** larger than their standard error, over several seeds.
7. **Add one long-gap test** to see how fast the model goes stale.
8. **Classify the public board** into one of the four kinds, and decide in advance how much you will look at it.
9. **Rehearse the live phase** with missing, rescaled and extra data.
10. **Refit on everything**, with the number of training rounds fixed by your folds and not tuned again.

## What transfers to a real desk, and what does not

**Transfers directly:** purging, fitting inside the fold, the cut-off test, paired comparisons, and rehearsing bad data. Real desks learned these the hard way too. Our post on [purged CV and the deflated Sharpe ratio](/blog/trading/quantitative-finance/overfitting-purged-cv-deflated-sharpe-quant-research) covers the professional version, including how to correct a Sharpe ratio for the number of things you tried.

**Transfers with changes:** the long live phase. It is the best feature of these contests and real research rarely has it so clean. But a desk never gets one frozen exam. It sizes positions up slowly, watches, and stops early, so it need not decide after 60 days who is best.

**Does not transfer:** picking high-variance entries, using leaked structure, and the ranking itself. A leaderboard gives nothing for being honestly uncertain. On a desk, "I cannot tell these two apart, so I will hold a small amount of both" is often the right answer, and there is no button for it on Kaggle.

The losses that feed these scores are covered in [metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses). For shake-ups outside finance, see [metric exploits and shake-ups in the LLM contests](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups).

## References

Ranks and scores are from final private leaderboards unless the text says public or interim. Teams' own validation scores are as reported in their writeups. The simulations are mine.

**Competition threads**

- [Ubiquant: public 10th, first rerun 1,850th](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327574)
- [Winton: what Feature_7 was](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645)
- [Winton: how solutions compared](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584)
- [Ubiquant: CV against leaderboard](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/303627)
- [Bond Trade Price: hold out whole bonds](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833)
- [G-Research: honest score exchange](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/290265)
- [Two Sigma Financial Modeling: the public top three](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29524)
- [JPX: correlation between updates](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/350470)
- [Ubiquant: first live update](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/324898)
- [Two Sigma Financial Modeling: unselected submissions](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29546)
- [DRW: validation thread](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/583000)

**Team writeups cited**

| Competition | Rank | Team | Writeup |
| --- | --- | --- | --- |
| DRW Crypto | 1st | Tony271YnoT | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st) |
| G-Research Crypto | 2nd | Nathaniel Maddux | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution) |
| G-Research Crypto | 3rd | GABA (sugghi) | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/gaba-3rd-place-solution) |
| Hull Tactical | 163rd | team writeup | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/163th-place-solution-sharpe-ratio-2-16) |
| JPX Tokyo | 62nd | Linear-Tree entry | [discussion](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/370161) |
| Jane Street 2020 | 1,174th | Fred Farrell | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/fred-farrell-3217th-17th-place-simple-lstm-model-w) |
| Jane Street 2020 | 1st | Cats Trading (Yirun) | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s) |
| Jane Street 2020 | 2,267th | Erik (The Moomins) | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/the-moomins-my-perhaps-over-complicated-lstm-solut) |
| Jane Street 2020 | 39th | Dmitry Yudin | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) |
| Jane Street 2020 | 3rd | Martin BB | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) |
| Jane Street 2024 | 2nd | Patrick Yam (talk) | [talk](https://www.youtube.com/watch?v=lfzzPZZyzjE) |
| Jane Street 2024 | 8th | Evgeniia Grigoreva | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) |
| Mitsui Commodity | 10th (inferred) | Regularized-naive | [discussion](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668589) |
| Mitsui Commodity | 15th | Lonnie | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) |
| Mitsui Commodity | 89th | SangSong | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution) |
| Mitsui Commodity | 97th | Morim | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/97th-place-solution) |
| Optiver Close | 1st | hyd | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) |
| Optiver Realized Volatility | 154th | Stas Sl | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/kaggle-is-hard-my-journey-1st-public-154-private) |
| Optiver Realized Volatility | 2,786th | Fritz Cremer | [discussion](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/300746) |
| Two Sigma Financial Modeling | 2nd | Wall Street Wolves | [writeup](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing) |
| Ubiquant | 1st | K I Y | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy) |
| Ubiquant | 2nd | Davide Stenner | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg) |
| Ubiquant | 5th | ricopue | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/ricopue-5th-place-solution-single-nn-model) |
| Ubiquant | 8th | kaggle doer | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution) |

**Code**

- [G-Research: embargo CV notebook](https://www.kaggle.com/code/nrcjea001/lgbm-embargocv-weightedpearson-lagtarget)
- [G-Research: strict LightGBM without the overlap](https://www.kaggle.com/code/julian3833/proposal-for-a-meaningful-lb-strict-lgbm)
- [Two Sigma Financial Modeling: Paul Perry's model table](https://github.com/paulperry/kaggle/tree/master/two-sigma-financial-modeling)

**Papers and books**

- [A meta-analysis of overfitting in machine learning (Roelofs et al., 2019)](https://papers.nips.cc/paper_files/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html)
- [The Ladder: a reliable leaderboard (Blum and Hardt, 2015)](https://arxiv.org/abs/1502.04585)
- Marcos López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Early market competitions, 2011 to 2016](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016)
- [Jane Street Real-Time (2024)](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase)
- [Jane Street Market Prediction (2020)](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [DRW Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions)
- [Reverse engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data)
- [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions)
- [Mitsui Commodity](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Purged CV and the deflated Sharpe ratio](/blog/trading/quantitative-finance/overfitting-purged-cv-deflated-sharpe-quant-research)
- [Metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses)
- [Metric exploits and shake-ups in LLM contests](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups)
