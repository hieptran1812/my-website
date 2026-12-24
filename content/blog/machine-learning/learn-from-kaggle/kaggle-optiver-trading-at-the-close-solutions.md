---
title: "Kaggle Optiver Trading at the Close: online learning, index-weighted post-processing and the top solutions"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A synthesis of every published writeup from Optiver's Nasdaq closing auction competition: hyd's CatBoost, GRU and Transformer ensemble that retrained on revealed targets, the index-weighted zero-sum trick, deep learning on 36 features, XGBoost with two retrains, and what each of those was worth on a private leaderboard where the top 20 sat within 0.046 MAE."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "time-series", "online-learning", "gradient-boosting", "transformer", "market-microstructure", "optiver"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 30
---

> **TL;DR.** Optiver's Trading at the Close competition (2023 to 2024, 4,436 teams) asked for the 60-second move of each Nasdaq stock relative to a synthetic index during the closing auction, scored by mean absolute error on three months of live data that did not exist when code was frozen. The winner, hyd, blended CatBoost, a GRU and a Transformer on one set of 300 features (private MAE 5.4030) and **retrained all of them on the revealed targets as the live period went on**. By hyd's own ablation table, those retrains were worth about 0.041 MAE, while the whole private top 20 spans 0.046. The second repeated idea was almost free: **subtract the index-weighted mean from the predictions**, because the target is defined against that index. The lesson is that in a live-scored forecasting competition the pipeline that can keep learning beats a better frozen model, and keeping it alive under memory and runtime limits is most of the work.

Every afternoon, Nasdaq ends the day with an auction. For ten minutes before the close, buy and sell orders destined for the closing price pile up in a separate book, and the exchange publishes running hints about where that price would land and how much demand is left unmatched. Optiver, a market maker, turned those ten minutes into a prediction game: every ten seconds, for about 200 stocks, say where each one will move over the next minute compared with the market.

![The closing auction window: the auction book with reference, near and far prices and an imbalance bar across 55 snapshots](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-1.webp)

The figure shows what a model sees at one instant and how that instant sits inside the ten-minute window. This post is part of a series on market-prediction competitions; the [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) explains the time-series API and the forecasting phase that shape everything below. Optiver's previous Kaggle competition, on [realized volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions), is the natural companion.

## The task, in plain words

Each row describes one stock at one moment of one day's closing auction. The moments are labelled by `seconds_in_bucket`, running 0, 10, 20, up to 540, so a day has 55 snapshots per stock. The training file covers about 481 days. The columns fall into three groups.

The **auction book** says what would happen if the auction ran right now:

- `reference_price` is the price at which the most shares can be paired, kept between the best bid and ask.
- `matched_size` is how much would trade at that price, and `imbalance_size` how much would be left over.
- `imbalance_buy_sell_flag` says which side is left over: 1 for buyers, -1 for sellers, 0 for neither.
- `near_price` is the crossing price using auction and continuous orders together, and `far_price` the one using auction orders only.

The **continuous book**, the ordinary market still trading alongside, gives `bid_price`, `ask_price`, `bid_size`, `ask_size` and the weighted average price:

$$\text{WAP} = \frac{BidPrice \cdot AskSize + AskPrice \cdot BidSize}{BidSize + AskSize}$$

The WAP leans toward the side with less size behind it, which is usually the side about to give way. All prices are expressed relative to the stock's own WAP at the start of the auction, so they hover around 1.0, and all sizes are in US dollars.

Finally there is the **target**. It is not the stock's return. It is the stock's 60-second move minus the 60-second move of an index that Optiver built from Nasdaq stocks, in basis points (one basis point is 0.01%):

$$\text{Target} = \left(\frac{StockWAP_{t+60}}{StockWAP_t} - \frac{IndexWAP_{t+60}}{IndexWAP_t}\right) \times 10000$$

![Worked target example: a stock up 12 basis points while the index is up 9 gives a target of plus 3](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-2.webp)

So a stock that rallies 12 basis points while the index rallies 9 has a target of +3, and a stock that rallies 4 in the same minute has a target of -5 even though it went up. That single definition produces the competition's most repeated trick, so keep it in mind.

### The metric, with numbers

Submissions are scored by mean absolute error:

$$MAE = \frac{1}{n}\sum_{i=1}^{n} |y_i - x_i|$$

Suppose three stocks have true targets +8, -3 and +1 basis points and you predict +2, -1 and 0. The errors are 6, 2 and 1, and the MAE is (6 + 2 + 1) / 3 = 3.0. Each error counts in proportion to its size, so one wild move matters less than it would under squared error. Predictions that minimise MAE aim at the conditional median, which for a noisy, roughly symmetric return sits close to zero. That is why winning predictions are small and why differences between teams appear in the third decimal.

### Why it is hard

The auction columns are informative, but the thing being predicted is a one-minute relative move, which is mostly noise. The best private score was 5.4030 basis points of average error, and rank 2 was 5.4041, a gap of 0.0011. The whole private top 20 spans 5.4030 to 5.4488.

## The data, the phases and the shake-up

Unlike many Kaggle market competitions, the features were not anonymised. Stock identities were numbered, but competitors published a [de-anonymisation notebook](https://www.kaggle.com/code/lognorm/de-anonymizing-stock-id), and at least two finishers used it. There was no news or text, only order-book numbers.

Code was submitted through a time-series API that serves one (date, second) step at a time, so a model cannot look ahead. At the first step of each day the API also delivers `revealed_targets`: the true targets for the whole previous day. That one design choice turns a static regression problem into one where a submitted notebook can keep training, within a 9-hour runtime budget.

![Timeline: 481 training days, the public leaderboard window, an unscored gap, and about three months of private live data with retrain ticks](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-3.webp)

The calendar matters. The competition opened on 2023-09-20 and final submissions closed on 2023-12-20. The public leaderboard was computed on a stretch after the training data (one team put its start at 2023-07-02 and its length at about 45 trading days, a claim from [their post](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462664), not from the host). In November the host pushed an [interim data update](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/454103) adding roughly seven weeks of unscored data, so teams could stress-test their pipelines, plus a `currently_scored` flag. The private leaderboard was then computed on about three months of real market data gathered after the deadline, released in updates until March 2024. Nobody could fix a bug once that period began.

Two things follow. First, the private period was harder than the public one for everyone: one team's [score path](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486666) went 4.6337, 4.7876, 4.9845, 5.2112 across the four updates and 5.4621 at the end. Treat those as cumulative snapshots of a period that grew more volatile, not as a model decaying. Second, the leaderboard moved, but not randomly. The winner and the 9th place both said local cross-validation tracked the leaderboard closely. The large jumps came from pipeline behaviour: one solution went from public rank 1,000+ to 34th by retraining whenever new labels arrived, while another team with no retraining slid from the silver zone to bronze.

## The technique matrix

Six teams in the top ten left something describing their method: a writeup, a forum post, or for 10th a single comment. Ranks 2, 3, 4 and 8 published nothing.

![Technique matrix: teams as columns, techniques as rows, showing online learning and index-neutral post-processing across the field](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-4.webp)

The one row that fills completely is retraining on revealed targets. Some form of forcing predictions to sum to zero is confirmed for four of the six and unknown for the other two. Model family does not fill up: gradient-boosted trees, a mixed ensemble and pure deep learning all reached the prize zone.

**How it was won versus the best public material.** The first is verified here: rank 1 published a full writeup with an ablation table and feature code. The winning inference notebook is not linked from it, so details such as layer widths and the exact retrain triggers are unknown. The most complete runnable code from a high finisher comes from 7th, 9th, 14th and 15th.

## How it was won: hyd's three models that kept learning

hyd entered solo and describes this as their second solo win. They also finished 3rd in [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions), another live-scored market competition. Their [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) is short and unusually precise.

### The pipeline

The final submission was a weighted average of CatBoost (weight 0.5), a GRU (0.3) and a Transformer (0.2), with weights searched on the validation set. All three consumed the same 300 features. Around that core sat two things: a retraining schedule and a post-processing step.

Validation was deliberately plain: train on the first 400 days, hold out the last 81. No purged folds, no walk-forward grid. hyd reports that the holdout score tracked the leaderboard closely enough that they expected little shake-up and spent their effort improving the holdout.

**Assessment.** A single holdout is normally risky in finance. It was defensible here because the holdout was long (81 days, more than the public window) and the target is cross-sectional and very short-horizon, so regime drift hurts it less than it would a multi-week return. It is also cheap, which matters when you have to build three model families and an online pipeline alone.

### The features

Most of the 300 were familiar: raw prices, mid price, imbalance ratios, rolling statistics and features built from past targets. hyd singles out two groups that other teams had not shared.

The first cuts the auction into three phases, `seconds_in_bucket` below 300, 300 to 480, and 480 onward. Within each (day, stock, phase) group, every base feature is compared with its own past: the ratio of its first value in the phase to its current value, and the ratio of a 100-step rolling mean to the current value. Since a phase is at most 30 steps long, that "rolling" window is in effect an expanding mean since the phase began.

The second group compares each stock with all the others at the same instant: the ratio of the cross-sectional mean to the stock's value, and the stock's rank among all stocks divided by their count.

```python
# adapted from hyd's writeup (Polars)
phase = (pl.when(pl.col("seconds_in_bucket") < 300).then(0)
           .when(pl.col("seconds_in_bucket") < 480).then(1)
           .otherwise(2))
within_stock = (pl.col(c).first() / pl.col(c)).over(["date_id", phase, "stock_id"])
across_market = (pl.col(c).mean() / pl.col(c)).over(["date_id", "seconds_in_bucket"])
```

**Why it helped.** The auction has mechanical phases: the exchange publishes more information and the order flow changes character as the close approaches, so "relative to where this phase started" is a more meaningful baseline than "relative to 10 rows ago". The cross-sectional ratios and ranks matter because the target is itself cross-sectional. A large buy imbalance says little if every stock has one, and a lot if only this stock does.

**Assessment.** The cross-sectional idea transfers to any relative-return problem and recurs across this leaderboard. The phase boundaries are specific to the Nasdaq close. hyd reports no per-feature ablation, so how much the two groups carry is not known. Selection was blunt: keep the top 300 by CatBoost importance, a number chosen for memory, so that more retrains would fit.

### Three views of the same table

![The same 300 features seen three ways: CatBoost takes one row, the GRU takes one stock across 55 time steps, the Transformer takes 200 stocks at one instant](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-6.webp)

The reason to blend these three is visible in their input shapes. CatBoost sees one row at a time; whatever it knows about time or other stocks must already be in the columns. The GRU takes a tensor of shape (batch, 55 time steps, features), one stock's whole auction, with four layers and one output per step, so it learns temporal patterns itself. The Transformer takes (batch, 200 stocks, features), every stock at one instant, with four encoder layers and one output per stock, so attention runs across stocks. It also ends with `out = out - out.mean(1, keepdim=True)`, which forces its predictions to average zero across the market inside the network.

The validation numbers show what diversity bought. Alone, with post-processing, CatBoost scored 5.8240, the GRU 5.8481 and the Transformer 5.8619. The two networks together scored 5.8220, slightly better than CatBoost, and all three 5.8117.

**Assessment.** The networks are each worse than the trees and still add 0.012 on validation, because their errors come from a different view of the data. That is the strongest transferable modelling lesson here: choose ensemble members by what they can see, not by their solo score. The cost is three pipelines to retrain inside one 9-hour budget, which is exactly what went wrong at the end.

### The key trick: online learning

hyd retrained every model on data including the revealed targets, every 12 days, planned five times. (A mid-competition [comment](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579) from hyd said every 15 days; the writeup's final number is 12.) The writeup's ablation table is the single most useful artefact of the competition.

| Model (private data, with post-processing) | No retrain | Retrain once | Retrain five times |
| --- | --- | --- | --- |
| CatBoost | 5.4523 | 5.4291 | 5.4165 |
| GRU | 5.4690 | 5.4368 | 5.4259 |
| Transformer | 5.4678 | 5.4493 | 5.4296 |
| GRU + Transformer | 5.4550 | 5.4252 | 5.4109 |
| All three | 5.4438 | 5.4157 | 5.4030 |

![hyd's ablation as a chart: MAE falls for every model from no retraining to one retrain to five, by more than the spread of the top 20](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-5.webp)

Read across the last row. The first retrain is worth 5.4438 - 5.4157 = 0.0281 and the later ones another 0.0127, for 0.0408 in total. Against the actual final standings, the frozen ensemble at 5.4438 would have landed between 11th (5.4434) and 12th (5.4447). That comparison is arithmetic on public numbers and ignores that rivals would also move, but it shows the size of the effect: the same models and features are a winner or a mid-gold finisher depending on whether they keep learning.

The gain has a simple reading. The private period lies months after the training data ends. A model frozen at day 481 has never seen the current volatility level, the current mix of active stocks or the current auction behaviour. The first retrain closes most of that gap at once, which is why it is worth more than all later ones together.

### The overrun, and the memory trick

The winning submission ran over time at the last update. hyd had written the notebook to skip training once total inference time passed a threshold, so only four of the planned updates happened. They estimate the score would have been about 5.400 without that. The safety check is arguably the most valuable line in the whole pipeline: without it the submission would have failed outright.

Memory was the other limit. Retraining means concatenating history with new data, and a naive concatenation holds the old array, the new rows and the combined copy at once. hyd wrote training features to one HDF5 file per day, then preallocated a single float32 array and filled it day by day.

![Memory over time: naive concatenation peaks at about twice the data size, per-day loading into a preallocated array stays near one copy](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-14.webp)

For scale, 481 days times 200 stocks times 55 steps is about 5.3 million rows; with 300 float32 columns that is about 6.3 GB for one copy, and a concatenation that doubles it is a different machine. That is my arithmetic, not a figure from the writeup. hyd's claim is that this trick is why they could keep 300 features while, in their view, most teams doing online learning were limited to about 200.

**Assessment.** This is engineering, not modelling, and it decided the competition as much as any feature did. It transfers completely: stream partitions into a preallocated buffer whenever a retraining job is memory-bound.

### Post-processing: subtract the weighted mean

The index is a weighted basket, and the target subtracts its move. If every stock's relative return is measured against that basket, the basket-weighted sum of true targets should be close to zero. So hyd forces the predictions to obey the same constraint:

```python
w = test_df["stock_id"].map(stock_weights)
test_df["target"] -= (test_df["target"] * w).sum() / w.sum()
```

![Three stocks before and after subtracting the index-weighted mean: the shared bias disappears and the weighted sum becomes zero](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-7.webp)

**Why it helps.** A model trained row by row can carry a common bias: at some instant it thinks everything will rise. But "everything rises" is exactly what the target has removed, so that shared component is pure error. Subtracting it costs nothing.

On validation, post-processing moved CatBoost from 5.8287 to 5.8240, the GRU from 5.8519 to 5.8481, and the full ensemble from 5.8142 to 5.8117. The Transformer went from 5.8614 to 5.8619, no gain, which is what you expect from a network that already centres its output. hyd says the weighted mean beats the plain mean.

**Assessment.** A gain of a few thousandths is small next to online learning, but this leaderboard is decided in thousandths, and the cost is two lines. It transfers to any target defined as a residual against a basket. The fragile part is the weights: they were not part of the data files, and the writeup does not say how they were obtained.

### What hyd tried that did not work

Adding a 1D CNN or an MLP to the ensemble, feeding the GRU several days instead of one, larger Transformers such as DeBERTa, and predicting each time bucket's mean target with a tree model. No numbers are given. Compute and hardware are also not reported.

### A toy you can run

The two mechanisms, retraining under drift and removing a shared bias, fit in a few lines. The simulation below is synthetic: 50 stocks, one signal, a slope that drifts upward during the live period, a target defined against a weighted index, and predictions with a deliberate market-wide bias of 1.5.

```python
import random
random.seed(7)
STOCKS, TRAIN, LIVE = 50, 200, 60
W = [1 + 9 * (i < 5) for i in range(STOCKS)]          # five heavy index names

def day(d):
    """One snapshot per day. The signal-to-target slope drifts over time."""
    slope = 2.0 if d < TRAIN else 2.0 + 2.0 * (d - TRAIN) / LIVE
    x = [random.gauss(0, 1) for _ in range(STOCKS)]
    raw = [slope * xi + random.gauss(0, 4) for xi in x]
    idx = sum(w * r for w, r in zip(W, raw)) / sum(W)
    return x, [r - idx for r in raw]                  # target is index-relative

data = [day(d) for d in range(TRAIN + LIVE)]

def fit(end, window=60):                              # least squares, one slope
    num = den = 0.0
    for x, y in data[end - window:end]:
        num += sum(a * b for a, b in zip(x, y))
        den += sum(a * a for a in x)
    return num / den

def score(every, post):
    b, err, n = fit(TRAIN), 0.0, 0
    for d in range(TRAIN, TRAIN + LIVE):
        if every and d > TRAIN and (d - TRAIN) % every == 0:
            b = fit(d)                                # only days before d
        x, y = data[d]
        p = [b * xi + 1.5 for xi in x]                # 1.5 = a market-wide bias
        if post == "mean":
            m = sum(p) / len(p); p = [v - m for v in p]
        if post == "weighted":
            m = sum(w * v for w, v in zip(W, p)) / sum(W); p = [v - m for v in p]
        err += sum(abs(a - t) for a, t in zip(p, y)); n += len(y)
    return err / n

print(f"{'retrain':>10} {'none':>8} {'mean':>8} {'weighted':>9}")
for name, every in (("never", 0), ("once", 30), ("every 12d", 12)):
    print(f"{name:>10}", *(f"{score(every, p):8.4f}" for p in ("none", "mean", "weighted")))
```

```console
   retrain     none     mean  weighted
     never   3.5388   3.3182   3.2967
      once   3.5166   3.2905   3.2692
 every 12d   3.5009   3.2745   3.2518
```

Errors fall down each column (more retraining) and across each row (removing the bias, then removing it with the right weights). The sizes are set by the toy's parameters and say nothing about Nasdaq; the point is the direction and that the two effects stack.

### Why rank 1 beat rank 2

This cannot be answered. Rank 2, yuanzhe zhou, finished at 5.4041 and published no writeup. A 0.0011 gap is smaller than hyd's own post-processing gain.

## The rest of the top ten

### 5th: Yusef, Ivan, Adam and Stefan, continuous LightGBM plus CatBoost

The source here is a [pre-final post](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462743) titled "[5th Public LB] LGB Continuous Learning + Catboost Ensemble". Its author names a teammate who is on the final 5th-place team, so attributing it to them is very likely but inferred, and it describes the state before the private period.

**What.** Five LightGBM models with continuous updates and five CatBoost models on 216 features, followed by subtracting the index-weighted sum so that predictions net to about zero. The features are organised along the dimensions of the problem: per-stock totals, intraday rolling movement, market-level state including a weighted index price, and imbalance features, where `market_urgency` (spread times liquidity imbalance) scored especially well.

The interesting part is that they compared two ways of updating a LightGBM model. `lgb.train(init_model=...)` keeps the old trees and adds new ones fitted on recent data, with its own parameter set. `booster.refit()` keeps every split and re-estimates only the leaf values, blending them as `new = k * old + (1 - k) * new`. With k = 0.9, a leaf that was 2.0 and would now be 1.0 becomes 1.9.

![Two ways to update a tree model: adding new trees on top, or keeping the splits and blending new leaf values into old ones](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-8.webp)

**Why it could work here.** The relationship between imbalance and the next minute's move changes in strength more than in shape, so keeping the structure and nudging values is a plausible low-variance update. Adding trees can capture new shapes but is easy to overdo on a few days of data.

They also report that many shallow models, with `extra_trees=True` for randomised split thresholds, were more robust than a few deep ones. An MLP with 200-dimensional stock and time embeddings reached about 5.391 on the public board when blended with LightGBM, and was dropped for instability; a temporal CNN was also unstable. They tracked experiments on an MLflow server. No ablation for the two update modes is given.

**Assessment.** A careful, conservative design that values stability over public score, and the final rank suggests that was right. `refit` is cheaper than retraining and worth knowing for production tree models, with the caveat that the decay k is one more parameter you can only tune by replaying history.

### 6th: Daniel FG, deep learning on 35 features

Daniel FG's [solo solution](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486040) is the outlier: no boosted trees and almost no feature engineering.

**What.** Inputs were the raw columns, flags for `seconds_in_bucket`, and a few public features (volume, mid price and imbalance ratios), 35 to 36 in all, with zero imputation and standard scaling. Three sequence-to-sequence Transformers of width 64 took two days of history in the encoder and decoded the current day through four layers, with attention across stocks in both halves. A fourth model was a GRU of width 128 with two layers and stock-wise attention. Every model output a (batch, stocks, 55) block, and the final answer was their plain average. All but one were trained with a constraint that outputs sum to zero.

![Daniel FG's sequence model: two days of history feed an encoder, the decoder predicts all stocks over 55 steps and is updated daily](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-9.webp)

Training used the first 359 days and validated on the last 121. Because the validation metric jumped from epoch to epoch, models were compared on an exponential moving average of it. Online learning was incremental and daily: each new day's revealed targets updated the decoder, using only the newly unseen data, and this was evaluated by simulating it over the last 20 days.

**Why it worked here.** Attention across stocks lets the network compute for itself the cross-sectional comparisons that tree users hand-build. Small daily gradient steps are a much cheaper update than retraining from scratch, so this design can learn every day where a tree ensemble affords a handful of retrains.

**Assessment.** 5.4285 from 36 features is strong evidence that architecture can replace feature engineering when the data has a regular (day, time, stock) grid. The trade-off is fragility: a daily update that goes wrong once carries into every later day. No ablation or code is published, so how much online learning added is not known. A commenter's suggestion that more features would have won the competition is speculation.

### 7th: Nima Shahbazi, deviation from the median

Nima Shahbazi's [prize-winner post](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486169) describes a blend of LightGBM, an LSTM and a ConvNet, with online learning for both the trees and the networks. Commenters note that Shahbazi stayed near the top of the board throughout.

**What.** The signature feature is each raw value minus the median of that value across all stocks at the same instant:

```python
grouped = df.groupby(["date_id", "seconds_in_bucket"])[feature].transform("median")
df[f"deviation_from_median_{feature}"] = df[feature] - grouped
```

![Deviation from the cross-sectional median: five stocks' sizes before and after subtracting the median at one instant](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-10.webp)

If five stocks show imbalance ratios of 0.1, 0.2, 0.3, 0.4 and 0.9, the median is 0.3 and the last stock's deviation is +0.6. The median is not dragged by that 0.9 the way a mean would be. Around this sit public imbalance features, differences over time, cumulative volumes and long-run per-stock statistics. The ConvNet runs residual 1D convolutions with kernels 2 and 3 over the recent window, over an embedding of the 55 time steps (width 10), and over difference layers at every lag, then a dense stack from 512 down to 32 units with swish, batch normalisation and dropout, trained directly on MAE.

**Why it worked here.** Shahbazi states that deviation features and online learning reduced the error "by a big margin", without giving the deltas. The median version of a cross-sectional comparison suits order-book sizes, which have heavy tails: one stock with an enormous imbalance should not redefine "normal" for the other 199.

Shahbazi published the [ConvNet](https://www.kaggle.com/code/nimashahbazi/optiver-conv-just-imb-inference-cleanup) and [LSTM](https://www.kaggle.com/code/nimashahbazi/optiver-no-fe-lstm-inference-cleanup) notebooks during the competition and keeps a [repository](https://github.com/nimashahbazi/optiver-trading-close).

**Assessment.** Cheap, robust and transferable to any panel of instruments observed at the same times. Publishing the network architectures mid-competition and still winning a prize also says that the architecture was not the scarce part; running it online without failure was.

### 9th: ADAM., XGBoost and two retrains

ADAM. [joined about 30 days before the end](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/adam-9th-place-solution), said they were not comfortable with neural networks, and used trees only.

**What.** Three XGBoost seeds on the same 157 features with an MAE objective; GPU XGBoost trained faster than GPU LightGBM for a similar leaderboard score. Features start with arithmetic combinations of the raw columns and sizes divided by each stock's median size, then add differences, lags, rolling means and deviations over several windows, MACD, weighted market-wide aggregates, and two target-derived groups: the past mean target of this stock at this second, and a **reconstructed target**. The 60-second target that ended just now is fully determined by WAP values already seen, so it can be rebuilt from history without waiting for tomorrow's reveal.

![Reconstructing a past target: the 60-second move that just finished is computed from WAP values the model has already seen](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-11.webp)

Features were added group by group (10 to 30 at a time), and within a helpful group only the 5 to 10 that improved cross-validation were kept. Training weighted the latest 45 days at 1.5. Post-processing subtracted the weighted mean. The model was retrained only twice, at the start of the private period and 30 days later.

**Why it worked here.** The reconstructed target gives the model the freshest possible label-like signal at every step, which partly substitutes for frequent retraining: the features adapt even when the weights do not. Recency weighting does the same in a mild way.

ADAM. reports a very stable relationship between local validation and the leaderboard, and remarked mid-competition that [those retraining more often would benefit more](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579). The [training code](https://github.com/ChunhanLi/9th-kaggle-optiver-trading-close) and [inference notebook](https://www.kaggle.com/code/hookman/9th-submission) are public.

**Assessment.** The best effort-to-result ratio with full code in the top ten: one model family, a month of work. If you read one solution to build a baseline, read this one. Its ceiling is visible too, at 0.032 behind the winner.

### 10th: HAO, retrain every ten days

HAO published no writeup. What exists is one [forum comment](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579), written after the first leaderboard update.

**What.** Before any scored data, CatBoost models from 5-fold cross-validation with a random split. After that, a single model retrained on all training data plus everything newly revealed, every 10 `date_id`s. The second selected submission was a static 10-fold CatBoost ensemble trained only on the original data.

![HAO's two submissions at the first update: the retrained single model against the static ten-fold ensemble](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-12.webp)

**Why it matters.** This is a natural experiment. At the first update the static ten-model ensemble scored 4.6267 and the single retrained model 4.6110, a difference of 0.0157 in favour of one model over ten. HAO predicted the gap would widen as data accumulated. It is a lower score than the final numbers because the first update covered a calmer, shorter window, so compare it only within that row.

**Assessment.** The comparison is clean on recency but not perfectly controlled, since the two submissions differ in ensemble size and split as well as in retraining. It points the same way as hyd's table: recent data is worth more than extra ensemble members. Features, hyperparameters and everything else about this solution are unknown.

### 2nd, 3rd, 4th and 8th: no writeup

yuanzhe zhou (2nd, 5.4041), the team "(⊙﹏⊙)Rib~" (3rd, 5.4172), Mathurin Ache (4th, 5.4261) and speedcuber (8th, 5.4301) published no solution. No method is attributed to them here.

## Online learning, compared

Teams that retrained chose very different schedules, limited by what their models cost to fit.

![Retraining schedules over the private period: daily increments, every 10, 12 and 22 days, staggered refits, and only twice](/imgs/blogs/kaggle-optiver-trading-at-the-close-solutions-13.webp)

The schedules span daily decoder updates (6th), every 10 days (10th), every 12 days (1st), every 22 days ([20th](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487276)) and twice in total (9th). Clash Royale (14th) staggered LightGBM and CatBoost so that one of the two was refreshed every 6 days at the cost of one fit each time. The ranks do not order by frequency, because model quality and features differ too. What the evidence supports is narrower: going from zero retrains to one is the large step (hyd's table, HAO's comparison), and further retrains give smaller, positive returns (hyd's table).

One team disagrees, and it is worth hearing. The 65th-place [silver team](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/481600) simulated online learning on the last three months of training data with both `refit` and added trees, found no improvement, saw `refit` move predictions too much and extra estimators too little, and left it out. An offline simulation inside a calm stretch can understate the value of updating, because there is little drift to correct.

## Every other published writeup

A search of the competition forum found **22 writeups and solution threads, all covered here**: 16 posts describing a final entry, five mid-competition public-leaderboard posts, and HAO's comment. Six are the top-ten sources above. The other sixteen follow, grouped by approach.

### Trees with refitting

**14th, Clash Royale** (five people) wrote the most detailed [ablation list](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/clash-royale-14th-place-solution-for-the-optiver-t) in the competition, reported as change in cross-validation MAE: revealed-target lags 1 to 3 grouped by stock and second, -0.005; signed imbalance size, -0.003; periodic refitting, -0.006; zero-sum post-processing, -0.005; global per-stock features, -0.004; rewritten RSI, MACD and Bollinger bands, -0.002. They also fixed a bug in a widely copied public notebook, where `mid_price.diff(5)` ran across stocks instead of within each stock, and built a streaming cross-validation that wrote every step to its own CSV and replayed them in order. It was slower and tracked the public board better. The final entry was LightGBM and CatBoost on 170 features with no post-processing (public 5.3384, private 5.4457); their zero-sum variant on 193 features scored 5.4458. Their [notebook](https://www.kaggle.com/code/cody11null/14th-place-gold-cat-lgb-refit) is linked from a [second thread](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485985). **Assessment:** refitting is their largest single item, and the streaming harness is the most reusable thing any team built.

**15th, O Yuksel**, used three offline LightGBM models, four XGBoost and one LightGBM retrained every 5 days on a 60-day window, with date folds separated by 5-day gaps ([writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/o-yuksel-15th-place-solution), [code](https://github.com/osyuksel/kaggle-optiver-2024)). The unusual features are an at-the-money call price estimate expiring at the auction end, a price inferred from the tick size, and sector and history embeddings from de-anonymised stocks that replaced `stock_id`, to survive delistings. Most rolling features hurt the leaderboard. **Assessment:** the largest public gains came from online learning, post-processing and tuning, by their own account, not the exotic features.

**20th, Andrea Pranzo**, ran a [single LightGBM](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487276) on 145 features, retrained from scratch every 22 days, and believes this beat ensembling many static models. To fit memory and time they dropped the first 100 days and capped features, and subtracted the plain mean. The [notebook](https://www.kaggle.com/code/andrealunch/20th-place-submission) is public. **Assessment:** one refreshed model reaching silver at 20th is the clearest argument for simplicity here.

**34th** went [from public rank 1,000+](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486228) with one LightGBM and one seed, retrained on the last 20 days whenever labels arrived, with separate hyperparameters for base and incremental models. The details are excellent hygiene: round API floats to 6 decimals to match the training file, write imbalances as `(a + b) / (a - b + eps)`, select by permutation importance, and avoid time-id aggregates that drift. **Assessment:** the float rounding line is the kind of train-serve mismatch that costs real money in production.

**68th on the public board** ([post](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462822)) planned one LightGBM with 145 features refitted every 22 days, using early-period dates for early stopping so the newest data could be trained on, and dropping the first 100 days. Final rank of this entry is not stated.

### Trees without refitting

**23rd** found CatBoost strongest, with LightGBM and XGBoost adding 0.0010 to 0.0012 and a neural net 0.005 to 0.006, on only 75 features ([post](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485993)). Trailing intraday features mattered most, and information ratio joined MAE for selection. They had no online learning, but a submission trained on the original plus unscored gap data beat the one without. **Assessment:** recency by another route.

**30th** had online learning that [crashed](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462650) on the interim update: stocks were missing, days did not always have 55 steps, and the revealed-target shape could not be assumed. They shipped a static LightGBM plus CatBoost trained on 480 training and 37 public days, ranked 18th public, 37th, 41st, 39th, 40th across updates and 30th at the end ([notebook](https://www.kaggle.com/code/wuhongrui/public-5-3227-lgbm-catboost-with-online-learning/notebook)). A commenter's fix for a similar failure was to coerce revealed columns with `pandas.to_numeric`.

**50th, SangSong**, [chose per second](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486666) between a model trained on all rows and one trained only on that `seconds_in_bucket`, across three feature sets and both LightGBM and CatBoost, with seven KMeans stock clusters and mean subtraction. Public 5.3315, private 5.4621. **Assessment:** 55 selections on a 45-day holdout invites selection noise.

**65th, the silver team** above, built 230 features including 10 and 30 day per-stock statistics and ratios to the cross-sectional mean (about +0.005 on the board), and blended a single LightGBM with a date-grouped five-fold.

**283rd** used a [five-fold LightGBM with purged splits](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485939), stock clusters and sector features ([notebook](https://www.kaggle.com/code/devanshu125/optiver-add-stock-cluster-sector-5fcv-v2)). Mean subtraction worked better for them than the zero-sum function.

### Neural networks and mixed blends

**25th** (Anıl Öztürk, Gunes Evitan, Ahmet Erdem and teammates) [blended](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485967) two XGBoost pipelines on a long public feature list, five seeds each with median blending, with LSTM, CNN, Transformer and MLP models on raw inputs that were log-scaled and normalised per timestamp inside the network ([code](https://github.com/nlztrk/Optiver-Trading-at-the-Close)).

**89th, tonic**, built LightGBM on about 400 features and fed its top 200 into a [stock-wise Transformer](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486038) with rank-gauss scaling inside each timestamp, mean-centred outputs and mixup masked by stock, blended 0.6 to 0.4. Centring plus scaling predictions by about 1.1 gave about 0.0006. There was no runtime left for retraining. Rank-gauss on the target, stacking, target encoding, a sign-magnitude split, per-stock models and a volatility rescaler all failed.

**275th** blended LightGBM, CatBoost and LSTM, with the stock's WAP relative to the mean WAP as the top feature, and [did not retrain](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/491047). They started the live period in the silver zone and finished with bronze.

### Public-leaderboard snapshots

A [team 23rd on the public board](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462664) published more than 300 formulaic features: statistics from the start of the auction, cross-day `ts_zscore`, `ts_rank` and `ts_corr` expressions found by genetic search, and cross-sectional statistics. They declined to retrain, worried about fitting a Nasdaq drawdown.

A [7th-public team](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462666) predicted the winner would be a simple network with little feature engineering and full online learning, and submitted a hedge between a large offline model and a full retrain on 150 features.

A [2,770th-public post](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/463227) recorded that `extra_trees=True` helped and rolling-mean features improved cross-validation but hurt the board.

Speed was its own topic: a widely read thread on [faster feature building](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/451735) reports moving from 23.5 seconds to 1.04 seconds per step with numba, multiprocessing and a streaming cache.

## What did not work

Collected across writeups, with the team that reported it.

| Idea | Who | What happened |
| --- | --- | --- |
| Long lags and long rolling windows | 14th, 15th, 2,770th | Better CV, worse leaderboard |
| Rolling cross-correlation and z-scores | 15th | Lower leaderboard score |
| Sector and cluster features | 14th, 15th, 65th | No gain or worse |
| Triplet imbalances | 14th | Unstable from floating-point precision |
| Temporal CNN, MLP additions | 1st, 5th | Unstable or no ensemble gain |
| Larger transformers, multi-day GRU input | 1st | No gain |
| Built-in incremental updates | 30th, 65th | Drift or no measurable gain |
| Plain zero-mean centring | 14th | Worse than weighted zero-sum |
| Per-stock models | 89th | Overfit quickly |

Sector features are the instructive case. The 14th and 65th saw nothing from them while the 15th used them as a replacement for `stock_id`. A feature family that fails as an addition can still be useful as a substitute for something brittle.

## Lessons

1. **Design for retraining from the first day.** Memory and runtime budgets should be set by the number of retrains you want, as hyd did by capping features at 300 and streaming the data.
2. **Replay the API offline.** 14th built a streaming harness; 23rd regretted not having one; 30th's online learning died on irregular days that a replay could have surfaced.
3. **Write the target's definition into the predictions.** Subtracting the weighted mean, or constraining a network's output, is a small free gain used in most strong solutions.
4. **Compare across stocks, not only across time.** Ranks, mean ratios, median deviations and stock-wise attention appear in 1st, 6th, 7th and 89th, while large time windows tended to overfit.
5. **Keep a time guard.** hyd's winning run hit the limit and survived because it was told to stop training and keep predicting.

## What does not transfer to a real desk

The metric is MAE on a basis-point return, and MAE is not profit. It charges nothing for the spread, fees, market impact or the latency between seeing a snapshot and getting an order accepted, and a one-minute relative forecast with about 5.4 basis points of average error may or may not survive those costs; the competition cannot tell you. Closing auctions also have their own order types and cut-off rules that restrict what you can do with a late signal. The index is synthetic, so the hedge implied by the target is not an instrument you can simply trade. Revealed targets arrive as a neat daily file, while live systems face late, corrected and missing data. And some of the gains, notably the weighted zero-sum step, come from knowing precisely how the label was built. In real trading you choose the label, and the market does not promise that it sums to zero.

What does carry over is the operational core: scheduled retraining with a fallback, tests that replay production input one step at a time, matching numeric precision between training and serving, and ensembles whose members see the data differently.

## References

Ranks and private scores come from the competition's final leaderboard; validation scores and ablations are as each team reported them.

**Competition**

- [Overview](https://www.kaggle.com/competitions/optiver-trading-at-the-close)
- [Interim data update](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/454103)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | hyd | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) |
| 2nd | yuanzhe zhou | no writeup |
| 3rd | (⊙﹏⊙)Rib~ | no writeup |
| 4th | Mathurin Ache | no writeup |
| 5th | Yusef, Ivan, Adam, Stefan | [pre-final post](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462743) |
| 6th | Daniel FG | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486040) |
| 7th | Nima Shahbazi | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486169) |
| 8th | speedcuber | no writeup |
| 9th | ADAM. | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/adam-9th-place-solution) |
| 10th | HAO | [comment](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579) |

**Other writeups and solution threads**

- [14th place writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/clash-royale-14th-place-solution-for-the-optiver-t)
- [14th place notebook thread](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485985)
- [15th place writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/o-yuksel-15th-place-solution)
- [20th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487276)
- [23rd place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485993)
- [25th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485967)
- [30th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462650)
- [34th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486228)
- [50th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486666)
- [Silver solution, 65th](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/481600)
- [89th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486038)
- [275th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/491047)
- [283rd place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/485939)
- [23rd public](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462664)
- [7th public](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462666)
- [68th public](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462822)
- [2,770th public](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/463227)
- [Faster feature building](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/451735)
- [Retraining poll](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/468579)

**Code and earlier work**

- [7th: ConvNet notebook](https://www.kaggle.com/code/nimashahbazi/optiver-conv-just-imb-inference-cleanup)
- [7th: LSTM notebook](https://www.kaggle.com/code/nimashahbazi/optiver-no-fe-lstm-inference-cleanup)
- [7th: repository](https://github.com/nimashahbazi/optiver-trading-close)
- [9th: training code](https://github.com/ChunhanLi/9th-kaggle-optiver-trading-close)
- [9th: inference notebook](https://www.kaggle.com/code/hookman/9th-submission)
- [14th: refit notebook](https://www.kaggle.com/code/cody11null/14th-place-gold-cat-lgb-refit)
- [15th: repository](https://github.com/osyuksel/kaggle-optiver-2024)
- [20th: notebook](https://www.kaggle.com/code/andrealunch/20th-place-submission)
- [25th: repository](https://github.com/nlztrk/Optiver-Trading-at-the-Close)
- [30th: notebook](https://www.kaggle.com/code/wuhongrui/public-5-3227-lgbm-catboost-with-online-learning/notebook)
- [283rd: notebook](https://www.kaggle.com/code/devanshu125/optiver-add-stock-cluster-sector-5fcv-v2)
- [Stock de-anonymisation notebook](https://www.kaggle.com/code/lognorm/de-anonymizing-stock-id)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
