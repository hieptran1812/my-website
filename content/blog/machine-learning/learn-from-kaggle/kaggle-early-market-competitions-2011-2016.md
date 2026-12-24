---
title: "Kaggle's first four market competitions, 2011 to 2016: seven flat lines, one multiplier and 74 edits"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Algorithmic Trading, Benchmark Bond Trade Price, BattleFin and Winton, read from the original papers, interviews and forum posts: what the documented winners did, why doing nothing was so hard to beat, and which habits still hold on a real desk."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "quantitative-finance", "random-forest", "market-microstructure", "corporate-bonds", "cross-validation", "mean-absolute-error"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 42
---

> **TL;DR.** Four early Kaggle contests asked for market forecasts at four horizons: the next 50 quotes after a large trade, the next trade in a corporate bond, the last two hours of the day, and the next two days. The documented winners were simple. Ildefons Magrans won the 2011 Algorithmic Trading Challenge with random forests that predict **seven flat lines** of growing length. BreakfastPirate won BattleFin in 2013 by **multiplying the last price by a number close to 1**, chosen by one input and one split. In Winton's 2015 contest, second place changed **74 values** and submitted zero for everything else. The winning methods for the bond contest and for Winton were never published. **The lesson:** the further ahead you forecast, the less there is to win, and the more the score depends on the loss function, the validation split and the courage to predict nothing.

![Bars comparing how much error each contest winner removed versus a do-nothing forecast: 11.1 percent, 0.84 percent and 0.06 percent](/imgs/blogs/kaggle-early-market-competitions-2011-2016-1.webp)

The picture above is the whole post in three bars. Each bar is the share of error the winner removed compared with a forecast that does nothing. Fifty quotes ahead, the winner removed about a ninth of the error. Two hours ahead, less than one percent. Two days ahead, six hundredths of one percent. I could not verify a do-nothing score for the bond contest, so it has no bar.

These contests are old, but they contain nearly every problem that later ones ran into. If you are new to the format, start with [how Kaggle market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work).

**What I could find.** I read the full topic lists of all four forums, the threads that discuss methods, the Kaggle blog archive and one journal paper. That gives **49 accounts by competitors, from full code down to partial notes, all covered below**: 7 for Algorithmic Trading, 10 for the bond contest, 16 for BattleFin and 16 for Winton. Public starter code is mentioned separately. Most were never tagged as solutions. They sit deep in "Congratulations" threads. Where a top team published nothing, I say so and do not guess.

## What the four contests asked

| Contest | Ran | Teams | You predict | Score |
| --- | --- | --- | --- | --- |
| [Algorithmic Trading Challenge](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge) | Nov 2011 to Jan 2012 | 111 | 50 bids and 50 asks after a large trade | RMSE |
| [Benchmark Bond Trade Price](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge) | Jan to Apr 2012 | 263 | the next trade price of a US corporate bond | weighted MAE |
| [BattleFin Big Data Combine](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge) | Aug to Oct 2013 | 424 | 198 securities two hours ahead | MAE |
| [Winton Stock Market Challenge](https://www.kaggle.com/competitions/the-winton-stock-market-challenge) | Oct 2015 to Jan 2016 | 829 | 60 one-minute returns and 2 daily returns | weighted MAE |

Two words need a definition. **RMSE** squares each error before averaging, so one huge miss can dominate the score. **MAE** averages the plain size of the errors. That single difference decides which models win, as we will see twice.

A **do-nothing forecast** says that the price will stay where it is. In these contests it means repeating the last quote, or predicting a return of zero. It is the real opponent.

All final ranks and scores below come from Kaggle's archived private leaderboards. Lower is better in all four contests.

## Algorithmic Trading Challenge: what happens after a big trade

### The game

A stock exchange keeps a list of waiting orders. The highest price someone will pay is the *bid*. The lowest price someone will accept is the *ask*. The gap between them is the *spread*. When a large order uses up everything available at the best price, the best price moves. The host, an Australian research centre called CMCRC, named this a *liquidity shock*.

![Bid and ask step lines in event time with a large trade at event 50 and the region from 52 to 100 marked as the target](/imgs/blogs/kaggle-early-market-competitions-2011-2016-2.webp)

You see 50 events of bids and asks from the London Stock Exchange, then the shock, and you must fill in the next 50 pairs. Time is counted in events, not seconds. The host wanted to measure *resiliency*, which is how a market heals after a shock.

The data had a flaw that competitors [noticed early](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1039): the quotes at events 50 and 51 were identical. The real target was events 52 to 100.

It also failed to show what the host expected. Christopher Hefele, of the 4th-place team, [averaged the data](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236) and found no bounce back. After a buy, the ask jumped at once, the bid jumped one event later, and then both crept up slowly. Sells did the mirror image. On average, the shock was permanent.

### The metric rewarded a handful of rows

The score used raw prices. Take a small example. A forecast that misses a 20-pence stock by 1% is off by 0.2 pence. The same 1% miss on a 2,000-pence stock is off by 20 pence. After squaring, the second error counts 10,000 times more.

Hefele measured the damage using a naive predictor on the last 50,000 training rows.

![Bars showing that the worst 10 of 50,000 rows carry 11 percent of squared price error, the worst 100 carry 30 percent and the worst 1,000 carry 60 percent, with log errors far less concentrated](/imgs/blogs/kaggle-early-market-competitions-2011-2016-4.webp)

Ten rows out of 50,000 carried 11% of all squared error. In one of his models, a single high-priced stock gave 36%. In another, the first *minute* after the 8 AM open held 12% of the whole day's error. Errors on log prices were about ten times less concentrated.

### Rank 1: Ildefons Magrans, seven flat lines

Magrans scored **0.76937**. He later described the solution in a [four-page paper with Masashi Sugiyama](https://www.jstage.jst.go.jp/article/transinf/E96.D/3/E96.D_742/_pdf) and a short [Kaggle interview](https://web.archive.org/web/2013/http://blog.kaggle.com/2012/01/26/meet-the-winner-of-the-algo-trading-challenge-an-interview-with-ildefons-magrans/). This is the best-documented win of the four, so it gets the most space.

**The hypothesis.** Predictability is highest right after the shock and fades with distance, because later prices depend on events that nobody has seen yet. Everything else in the design follows from that one sentence.

**The architecture.** There are separate models for the bid and the ask. Each is split into sub-models, and each sub-model predicts one *constant* price for a block of future events. The blocks are chosen greedily. Start at event 52, and let the block grow one event at a time while the validation error keeps improving. When it stops improving, close the block and start the next one. Blocks may never get shorter as you move away from the shock. For the bid, the algorithm returned:

$$\{52\},\ \{53\},\ \{54,55\},\ \{56..58\},\ \{59..64\},\ \{65..73\},\ \{74..100\}$$

![A noisy price path after event 52 with seven flat forecast segments whose lengths grow from one event to twenty-seven](/imgs/blogs/kaggle-early-market-competitions-2011-2016-3.webp)

Look at the widths: 1, 1, 2, 3, 6, 9 and 27 events. More than half of the horizon is covered by one flat line.

**Why growing blocks help.** There are two bad extremes. One flat line for everything mixes the readable first events with the unreadable last ones. Forty-nine separate models fit each event alone, so each one learns from a very noisy target. Averaging the target over a block cancels some of that noise. You want little averaging where the signal changes quickly, and a lot where only noise is left.

The toy below makes the trade-off concrete. It simulates price responses with a fast part, a slow drift, unseen events and quote noise. Then it compares one block, the paper's seven blocks and 49 separate steps.

```python
import numpy as np
rng = np.random.default_rng(0)
T, n_train, n_test, p = 49, 300, 5000, 30        # horizons t=52..100, 30 features
intervals = [(52,52),(53,53),(54,55),(56,58),(59,64),(65,73),(74,100)]   # from the paper

def shocks(n, drift):
    X = rng.normal(size=(n, p))
    h = np.arange(T) / T                               # 0 at t=52, near 1 at t=100
    signal = X[:, :3].sum(1)[:, None] + drift * X[:, 3:6].sum(1)[:, None] * h
    walk = rng.normal(0, 0.6, (n, T)).cumsum(1)       # events nobody has seen yet
    bounce = rng.normal(0, 3.0, (n, T))               # quote noise
    return X, signal + walk + bounce

def rmse(pieces, Xtr, Ytr, Xte, Yte):
    pred = np.empty_like(Yte)
    for a, b in pieces:
        cols = slice(a - 52, b - 51)
        target = Ytr[:, cols].mean(1)                  # one flat price per interval
        w, *_ = np.linalg.lstsq(Xtr, target, rcond=None)
        pred[:, cols] = (Xte @ w)[:, None]
    return np.sqrt(((pred - Yte) ** 2).mean())

cuts = {"1 flat piece": [(52, 100)], "7 growing pieces": intervals,
        "49 separate steps": [(t, t) for t in range(52, 101)]}
for drift in (0.0, 2.0):                               # does the shape change with t?
    data = *shocks(n_train, drift), *shocks(n_test, drift)
    print(f"slow drift = {drift}")
    for name, pieces in cuts.items():
        print(f"  {name:18s} {rmse(pieces, *data):.3f}")
```

```console
slow drift = 0.0
  1 flat piece       4.330
  7 growing pieces   4.374
  49 separate steps  4.485
slow drift = 2.0
  1 flat piece       4.411
  7 growing pieces   4.350
  49 separate steps  4.447
```

The result cuts both ways. If the response has the same shape at every horizon, one flat line is best and splitting only adds noise. If the response changes with time, seven growing pieces win. Forty-nine separate models lose in both worlds. The order held for the four random seeds I tried. So the partition is a bet that the shape changes, and the real data paid it: in the paper, a single-piece version was submitted as a control, and the many-piece model "clearly provided the final edge to win". The paper gives no score for the gap.

**The features.** Magrans built more than 150 predictors under a rule he set for himself: every feature had to mean something to a human. They fall into four families.

| Family | What it measures | Example from the paper |
| --- | --- | --- |
| Price | the recent path, divided by the post-shock price | moving average of the last n bids |
| Liquidity book | how often quotes improve | bid or ask increases between consecutive quotes |
| Spread | the gap, divided by the stock's minimum tick | moving average of the last n spreads |
| Rate | how busy the market is | number of quotes or trades in the last n events |

The two divisions matter most in my reading. A spread of three ticks means the same thing for a cheap stock and an expensive one. A spread of three pence does not. Dividing by the tick or by the price lets one model learn from every stock at once.

**The learner.** A dependence test found that more than 90% of the features had mutual information below 10% of the maximum. In plain words, no single feature said much, and what it said was not a neat curve. That argued for trees. On a 50,000-row sample with 4 validation rounds, boosted trees averaged an RMSE of 1.163 and random forest 1.156. That is a gap of about 0.6%, so the choice also rested on convenience: R's random forest ranks features for free.

**Feature selection.** First he ran standard backward elimination: drop the weakest feature, refit, repeat. Then came two passes that needed a person. In the first, take a group of features that mean nearly the same thing, such as 3-quote and 5-quote averages of the bid, and try removing the weakest. In the second, bring back dropped features that mean something *different* from what is kept. Only the bid side was optimised. The ask side reused the same list with ask prices swapped in, to save time.

**The final fit.** Three samples of 50,000 rows were drawn so that each stock appeared in the same proportion as in the test set. A full model was trained on each, and the three predictions were averaged. It all ran in R on a laptop with 16 GB of memory.

**The mistake he reported.** During feature selection, the public and private scores stopped moving together. The paper blames a "methodological bug": selection used one 50,000-row sample instead of three, so it probably favoured features that suited that sample.

**Assessment.** The partition is the most portable idea in this post, and it costs almost nothing. The features and the matched sampling are good practice that other top teams had in some form. I would not credit the random forest itself with the win, because 3rd place also used one, and a team with linear regression came close. The fragile part is the human-guided feature selection, which the author himself suspects of overfitting.

### Rank 2: alegro, watching three rows

alegro finished at 0.77226 and posted no model, only a warning in the [same thread](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236). The three biggest outliers in the entire dataset came from before the market opened, and all three were in the private test set. Handling them badly could cost 0.07 to 0.15, "depending on model". The suggested repair was to submit the last quote for those rows.

Compare that with the board: ranks 1 to 10 are 0.01716 apart. **Assessment:** three rows out of 50,000 could move a team further than the whole top ten. This is remarkable data work, and it is specific to raw-price RMSE.

### Rank 3: Vivek Sharma, one large random forest

Sharma (team vsh) trained a random forest on nearly all the data, holding out only the last 50,000 rows for validation. It worked on log returns instead of prices, "so that different securities could be compared". The settings were 200 trees, 100,000 rows sampled per tree and at least 100 rows in a leaf. Training one model per quote took under two hours on a 16-core cloud machine.

That one model scored 0.77400. Blending it with linear regression improved it "marginally". He tested several horizons, and the forest beat his linear model at each one. **Assessment:** the large leaves are the detail to copy. In noisy data, a leaf is an average, and an average of five rows is mostly noise. He suspected the log target hurt his linear models, because the metric punished raw-price errors.

### Rank 4: Thomas, Hefele and Cukierski, an ensemble led by linear regression

Two teams merged in the last days and finished at 0.77492. Their [interview](https://web.archive.org/web/2013/http://blog.kaggle.com/2012/01/26/mind-over-market-the-algo-trading-challenge-4th-place-finishers/) and forum posts are unusually open. Anil Thomas published the scores of his own models.

![Public and private RMSE for six models by Anil Thomas, with linear regression the best single model and the blend best overall](/imgs/blogs/kaggle-early-market-competitions-2011-2016-5.webp)

Linear regression (0.7781 private) beat nearest neighbours (0.7848), a support vector machine (0.7956), random forest (0.7974) and k-means (0.7982). The blend reached 0.7752. The weights came from a regression on held-out predictions, which is called stacking.

Three choices made the linear model work. He first set a base prediction that followed the usual price path, then modelled what was left. He fitted buyer-initiated and seller-initiated shocks separately, which brought a "dramatic improvement". And his best predictors were simple: the spread at events 49 and 50, and the average price of the shock trade.

He also found a horizon limit. Replacing every prediction after the 45th with the 45th gave the same score.

Hefele used LASSO, a regression that sets weak weights to zero. It kept 18 variables and dropped nearly all price history before the shock. He weighted each row by how often its stock appeared in the test set compared with training. A separate model for the market open gained up to 0.0050. Will Cukierski spent most of the contest on nearest neighbours and on learning a better distance measure, which never beat his hand-picked features.

**Assessment:** splitting by who started the trade is the big gain here, and it is free. Thomas's own verdict on the blend is worth keeping: the weak models "ended up contributing almost nothing", and more tuning of the good ones would have paid better.

### Rank 5: Vik Paruchuri, two problems in one

Paruchuri (0.77616) saw that the task contained two forecasts. One is how the *spread* recovers, which behaves similarly in training and test. The other is where the *price level* drifts, which was much harder and also hard to validate.

He found several dozen rows at the open with absurd spreads, up to 600 for one stock. Changing his predictions on those rows alone moved his score by up to 0.008. Models per stock, and models per time of day, did worse than one model on everything. **Assessment:** separating the predictable part from the unpredictable part is sound anywhere. He later said he had been "fixated on the idea of using a linear model", which is a fair warning about the method he did not try.

### Rank 6: Yurgenson and Cragin, 200 tiny regressions

Sergey Yurgenson posted his recipe as a joke about cooking, but it is complete. Take day 1 and the last 50,000 rows. Keep only **four columns** (5, 170, 206 and 207). Separate buyer shocks from seller shocks. Fit one linear regression for every future bid and ask.

![Four input columns feeding a grid of 200 small regressions: two trade sides, two quote sides and fifty future events](/imgs/blogs/kaggle-early-market-competitions-2011-2016-6.webp)

That is 2 sides × 2 quotes × 50 events = 200 regressions. It scored 0.77590 public and **0.77956** private, which is better than the team's final 0.78204. **Assessment:** this is the best value in the contest. Four numbers and least squares land within 1.4% of the winner. It is also proof of a poor final selection, since a stronger entry was already in hand.

### Rank 9: Cole Harris, picking the right days

Harris (team DejaVu, 0.78627) looked for training rows that resemble the test set. He counted price changes per row and concluded that something changed after the second day of data, and that the test rows looked like days 1 and 2. Training on matched samples brought his training scores in line with the leaderboard. He gave the first minute of trading its own model, and reported that this improved his total score by 1.4% compared with a naive constant forecast.

**Assessment:** matching the training sample to the test sample appears in four of the seven accounts (ranks 1, 4, 6 and 9). It is the shared habit of this leaderboard. It works on Kaggle because you hold the test inputs. A desk does not have tomorrow's inputs, though it can weight recent data more.

Ranks 7, 8 and 10 published no method that I could find.

### Was the ranking luck?

Only partly. Across all 111 teams, public and private ranks correlate at 0.96 (Spearman, my calculation from the archived boards). At the very top it was looser. Six of the public top ten stayed in the private top ten, and the public leader, Xiaoshi Lu, fell to 23rd.

He had called the final prize "just a lottery" during the contest. There was also a [long dispute](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1111) because the milestone prizes were judged on the private board, while he led the public one.

## Benchmark Bond Trade Price: the next print in a quiet market

### The game

Popular shares trade every second. Many corporate bonds do not trade for days. There is no public list of bids and asks, and buyers phone dealers for a quote. Benchmark Solutions, a company that sold bond prices, asked for the price of the *next trade*.

Each row describes one trade: the coupon, the time to maturity, whether the issuer may repay early (*callable*), the trade size and the trade type. Then come the previous 10 trades of the same bond. The type is the interesting field. It says whether a customer sold, a customer bought, or two dealers traded with each other.

The host also gave a `curve_based_price`, a fair-value estimate built from interest rates and from other bonds of the same issuer. So you start with a reasonable guess and predict how real trades deviate from it.

![A sparse bond trade tape where longer gaps before a trade give it a larger square-root weight](/imgs/blogs/kaggle-early-market-competitions-2011-2016-7.webp)

**The metric** is MAE where each row is weighted by the square root of the time since the last trade. Take three trades that come 1, 4 and 9 hours after the previous one. Their relative weights are 1, 2 and 3. If your errors are 0.2, 0.5 and 1.0, the score is (1×0.2 + 2×0.5 + 3×1.0) / 6 = 0.70. The plain average would be 0.57. A stale bond counts more, and it is also harder.

### The validation trap

Many competitors saw good local scores and poor leaderboard scores. Cole Harris reported about 0.68 locally against 0.78 on the board. The host's representative, Dan Glaser, [explained why](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1778).

Training rows overlap. Row 2 contains nine of the ten trades in row 1. Test rows never overlap, and they come from **different bonds**.

![Three neighbouring training rows sharing nine of ten trades, compared with test rows that share none](/imgs/blogs/kaggle-early-market-competitions-2011-2016-8.webp)

If you hold out random rows, near-copies of each held-out row stay in training. The competitor teaserebotier gave the [right fix](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833): hold out all trades of a set of bonds. This is the first of two times in this post that the split, not the model, was the real problem.

### Rank 1: upbeat, no published method

The team upbeat won with 0.68031, a clear 1.5% ahead of second. I found no writeup, interview or forum post about their method. They led the public board as well.

### Rank 2: Yurgenson and Cragin, forests, then boosting

The team S&B500 (0.69062) started with random forests on lightly processed data, which reached about 0.727. Ensembles of forests and post-processing gave small gains. The jump came when Bruce Cragin tried gradient boosting. The final entry blended forests and boosted trees.

**Assessment:** moving from 0.727 to 0.69062 is about a 5% improvement, large for one contest. They shared no features or settings, so the lesson is limited to this: on this table of overlapping, mixed-type inputs, boosting beat bagging for them. The post-processing is unexplained.

### Rank 3: Vik Paruchuri and Sergey, normalise and split

This team (0.69744) gave the only [interview](https://web.archive.org/web/2013/http://blog.kaggle.com/2012/07/03/bond-fire-of-the-data-scientists-interview-with-benchmark-challenge-3rd-place-finishers/) of the contest. Both members used random forests on features they built by hand.

- **Remove absolute prices.** Sergey called normalisation "the most important idea". A bond at 98 and one at 104 may behave the same way relative to their own reference. The interview does not say what they divided by or subtracted.
- **Split by trade type and callability.** This gave Sergey an "unexpectedly big gain". Vik found the trade type to be the most important variable in the forest. Dealers trade with each other at different prices than with customers.
- **Keep leaves large.** With overlapping rows, small leaves place near-identical trades in different leaves and accuracy falls. The overlap figure above shows why.
- **Fill missing trades with averages** over the last 10 and the last 5 trades.

Vik stacked two slightly different forests. Adding boosted trees and linear models did not help him, which he blamed on lack of tuning time. The 2nd-place result supports that explanation.

**Assessment:** the split by trade type carries real economics, so it should transfer. Sergey also reported a pure loss: he rewrote random forest in Java and gained nothing, while features written in minutes gave large improvements.

### Rank 7: Glen Koundry, three methods and a short memory

Koundry (0.71755) combined locally weighted regression, random forests and boosting. He used trade history only up to the fourth previous trade. His guess was that the winners used "an ensemble of different methods" and no trick. **Assessment:** cutting ten lags to four is a cheap defence against noise, and in this contest it still reached the top ten.

### Rank 9: Anil Thomas, predict the error of the fair price

Thomas (0.73493) did not predict the price. He predicted how wrong the host's fair price would be, then added that error back.

![A price axis where three past trades sit below the fair price and the predicted gap is subtracted from the next fair price](/imgs/blogs/kaggle-early-market-competitions-2011-2016-9.webp)

A bond that traded 0.4 below its fair value last time will probably do so again. The past errors of the fair price were "excellent predictors". A second model, which predicted the change from the previous trade, was weaker alone but different enough to help the blend, and it took him into the top ten.

He also noticed that the test set could be used for training. Shift each row by one trade, and the last known trade becomes a label. He could not make it pay. The suffocated (226th) tried it with an unweighted regression and scored 1.03. Wayne Zhang refused on principle, because you could not have that data in real life.

**Assessment:** residual modelling is the most useful pattern across these contests. You will see it again below in the top three of BattleFin. The shifted test set is legal on Kaggle and has no meaning on a desk.

### Rank 10: Toms' Friends, boosting on raw inputs

Three beginners (0.73901) used random forest for a rough selection of features, then tuned boosted trees and averaged their best ones, across 100 submissions. Their averages and differences of prices did worse than the untouched columns. **Assessment:** this contradicts 3rd place, where removing price levels was the key idea. Both reports are honest. The better score belongs to the team that normalised.

### Ranks 13, 14, 16 and 37

- **13th, Wayne Zhang:** linear regression with logs and second-order cross terms, chosen because his forest overfitted.
- **14th, ivo:** the median of 69 models, which beat their mean. Bonds that had traded within the last 300 seconds simply received the last price, a choice he later doubted. Callable bonds got their own models.
- **16th, Vivek Sharma:** volume-weighted average price, a time-weighted version and the standard deviation of prices were useful features. Working in yields led nowhere. His forests looked good locally and failed on the test set.
- **37th, teaserebotier:** [plotted the weights](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1837) and found clusters about 26 hours apart. Within each cluster, the gap between actual and fair price grew with time. It gave a "tiny" gain.

Ranks 4, 5, 6 and 8 published nothing that I could find. This was also the most stable board of the four. Public and private ranks correlate at 0.99, and nine of the public top ten stayed there. Bonds give you a real, repeatable signal: who is trading with whom.

## BattleFin: two hours ahead, and the last price is king

### The game

BattleFin ran talent contests for investors. Entrants worked alone, and the prizes required a trip to Miami for a three-minute pitch hosted by the presenter of *American Ninja Warrior*.

![A trading day as 55 rows from the previous close to 1:55 PM, followed by a two-hour gap to the 4 PM target](/imgs/blogs/kaggle-early-market-competitions-2011-2016-10.webp)

Each file is one trading day in 55 rows: the previous close, the 9:30 open, then a row every five minutes until 1:55 PM. There are 198 securities, shown as percentage change since the previous close, and 244 anonymous inputs connected to RavenPack news sentiment. You must predict all 198 values at 4 PM. Only 200 days have labels. The other 310 are the test set.

**The metric** is plain MAE in percentage points. If a stock is up 2.0% at 1:55 and closes up 2.3%, repeating the last price costs 0.3.

Repeating the last price for everything scored 0.42596 on the private board, and only 109 of 424 teams beat it. A competitor joked that the most improved user was "Last Observed Value Benchmark".

### Rank 1: BreakfastPirate, one number per group

BreakfastPirate won with **0.42239**. He had tried "a number of complicated approaches". Then, 30 minutes before the deadline, he used his last submission on what he called "a last-ditch simple idea". He [explained it](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) and later [posted the R code](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) in a forum thread, so we can read exactly what ran.

The prediction is a single multiplication:

$$\text{prediction} = m \times \text{last price}$$

![A gauge for input I146 cut at 0.185, leading to one of two multipliers on a ruler limited to the range 0.93 to 1.07](/imgs/blogs/kaggle-early-market-competitions-2011-2016-11.webp)

If $m = 1.03$ and the stock is up 2.00%, you predict 2.06%: the move continues a little. If $m = 0.95$, you predict 1.90%: the move fades. If $m = 1$, you have the do-nothing forecast.

**How $m$ is chosen.** There are three steps in the code.

1. **Group securities that move together.** Clusters are written into the script by hand. One has 17 securities, while many contain a single one.
2. **Split each group once**, on whether the anonymous input `I146` is below 0.185 at 1:55 PM. A tree with one split is called a *stump*. He had met `I146` earlier, as an important feature in random forests that otherwise performed badly.
3. **Try every $m$ from 0.900 to 1.100 in steps of 0.001**, and keep the one with the lowest absolute error in that leaf.

**The safety rules.** I think these matter as much as the model:

- The rows that improve most and the rows that suffer most are removed before the multipliers are compared: 1.5% from each end inside a leaf. One wild day cannot choose the multiplier.
- Training rows with a move above 50% in either direction are dropped. So is day 22, when every price is zero because the market was closed.
- For low `I146`, the multiplier may differ from the group's overall multiplier by at most 0.04.
- Every final multiplier is limited to the range 0.93 to 1.07.
- If a price has not changed for the last ten rows, the last price is submitted untouched.

Here is the same idea on simulated data where one input really does decide whether moves fade or continue.

```python
import numpy as np
rng = np.random.default_rng(0)

# 400 days x 6 correlated stocks: move by 1:55 PM -> move by 4 PM
days, k = 400, 6
mood = rng.uniform(0, 1, days)                 # the one useful input (an I146 stand-in)
last = rng.normal(0, 1, (days, 1)) + rng.normal(0, 0.6, (days, k))
drift = np.where(mood < 0.2, 0.90, 1.03)[:, None]   # fade on low-mood days, else continue
close = drift * last + rng.laplace(0, 0.25, (days, k))

mae = lambda m, x, y: np.abs(y - m * x).mean()
grid = np.arange(0.90, 1.1001, 0.001)

def fit(x, y, trim=0.015):
    """m minimising the trimmed change in absolute error versus m = 1."""
    best, best_m = np.inf, 1.0
    for m in grid:
        gain = np.sort((np.abs(y - m * x) - np.abs(y - x)).ravel())
        cut = max(1, round(trim * gain.size))
        score = gain[cut:-cut].mean()
        if score < best:
            best, best_m = score, m
    return best_m

tr, te = slice(0, 200), slice(200, 400)
one = fit(last[tr], close[tr])
lo, hi = mood[tr] < 0.185, mood[tr] >= 0.185
m_lo, m_hi = fit(last[tr][lo], close[tr][lo]), fit(last[tr][hi], close[tr][hi])
stump = np.where(mood[te] < 0.185, m_lo, m_hi)[:, None]
print(f"multipliers: pooled {one:.3f}, low {m_lo:.3f}, high {m_hi:.3f}")
print(f"last value  {mae(1.0, last[te], close[te]):.5f}")
print(f"one m       {mae(one, last[te], close[te]):.5f}")
print(f"stump       {mae(stump, last[te], close[te]):.5f}")
```

```console
multipliers: pooled 1.004, low 0.900, high 1.033
last value  0.25990
one m       0.25979
stump       0.25367
```

With one multiplier for all days, fading and continuing cancel out, and you gain almost nothing. One split separates them and removes about 2.4% of the error. I built the simulation so that this would happen. The real gain was 0.84%.

**Why it could win.** With 200 labelled days, a model has very little room. This one has a couple of parameters per group, each fitted with the exact loss that is scored, and each prevented from moving far from "do nothing". When it is wrong, it is wrong by a small amount.

**Assessment:** the form of the model (last price times a bounded number) is excellent and transfers directly to any short-horizon forecast. The specific split does not. Nobody outside the host knew what `I146` was, and he asked. He was 37th on the archived public board and wrote that he was "a bit shocked" to win. Take the design as a lesson, and the first place as partly luck. The size of that luck is measured below.

### Rank 2: Sergey Yurgenson, two borrowed prices

Yurgenson (team SY) scored 0.42331. He was also 3rd on the public board, so he held up on both halves. His stated principle was to be "as simple as possible and as stable as possible". One model of the final three is [posted in full](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) and scored 0.42378 alone.

![P-values of candidate stocks for one target, with the two smallest chosen only if the second one is under 0.04](/imgs/blogs/kaggle-early-market-competitions-2011-2016-12.webp)

For each target stock, he predicts the *change* from 1:55 PM to 4 PM:

1. Fit a robust regression of that change on the last price of each of the 198 stocks, one at a time. Points beyond six standard deviations are removed.
2. Keep the two stocks with the smallest p-values, but only if the second is below 0.04. Otherwise submit the last price.
3. Fit those two together without an intercept, and apply **half** of the predicted change. The 0.5 came from cross-validation.

If a price had not moved for the last 30 minutes, he left it alone. The news inputs did not improve his validation score, so he ignored them.

**Assessment:** the halving is the best detail. A regression on 200 noisy days exaggerates its effects, and shrinking it is honest accounting. The weak point is that testing 198 candidates per stock will produce small p-values by chance. With 198 useless candidates you would expect about 8 below 0.04. So the threshold is a loose filter, and the shrinkage does the real protecting.

### Rank 3: Ed Ramsden, a linear net stopped early

Ramsden (0.42363) also began from the last price and added a linear correction. The inputs were all 198 securities at the 54 earlier rows, which is 10,692 weights for each target. He trained it by gradient descent for only 20 passes, with a learning rate of 0.00000001. The single model scored 0.42389. The final entry averaged 20 such models, each using a random 30% of the weights, for a gain of about 0.0003. The news data was loaded and never used.

**Assessment:** ten thousand weights on 200 days sounds reckless. It is not, because the tiny learning rate and early stop keep every weight close to zero, so the forecast stays close to the last price. It is the same caution as rank 1 and rank 2, written as an optimiser setting. He reported that his more complex models validated better and then ranged "from poor to truly horrendous" on the public board.

### Rank 6: icetea, a half-strength trend

This author (0.42446) used no inputs except prices. Drop values beyond two sigma for each security, then fit the 4 PM value as a multiple of the 1:55 PM value, with no intercept. Then average that prediction with the last price, half and half. Full strength scored worse, and there was no time to try other mixes. **Assessment:** this is a simpler version of rank 1, without groups or `I146`, and fitted with squared error. The half-strength mix again does the protecting.

### Rank 9: Dmitry Efimov, fifty quantile fits

Efimov (0.42460) averaged 50 nonlinear quantile regressions per security, with the last price as the input. Quantile regression at the middle quantile targets the median, which is what MAE rewards. He removed days with last values above 50 and reported that `I1` to `I244` "did not work for me at all". His best entry was mixed with a public script by Gilberto Titericz. **Assessment:** three of his approaches worked, and all three optimise something close to absolute error. That is good evidence for matching the loss to the score.

### Ranks 13 to 41

- **13th, Brandon Kelly:** a hierarchical Bayesian model with Laplace noise, whose best estimate is the one that minimises MAE. Each security has its own coefficients, pulled towards a common average. He also trained on the test days at 2 PM, using their noon prices. The [code is public](https://github.com/bckelly80/BDC). His public rank was 358th, which shows how little the public board knew.
- **15th, Alexey Kaparis:** the last price minus five times the slope of the day's trend line, so it bets that the day's trend reverses.
- **16th, Bruce Cragin:** model A was 198 boosted models, one per security. It was his best on the public board and about 0.007 worse on private. Model B scaled all securities to be alike and pooled them. A second model estimated when the booster would beat the last price, and the last price was used otherwise. Pooling held up.
- **22nd, Gert:** never used the leaderboard to tune. He repeated a 180/20-day split 30 times, then checked each gain with a new seed. He rose from about 200th to 22nd.
- **23rd, Big Bear:** two models based on Miroslaw Horbal's [shared code](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5582). Boosted-tree feature selection plus L1 regression took about 24 hours and scored 0.42668 private. A decaying average of past prices took minutes and scored 0.42532.
- **26th, Steve Armstrong:** used one feature to choose 90 securities, changed those by a fixed percentage and left the rest at the last price.
- **35th, Amit Juneja:** many small support vector machines, each reading the history of one series, weighted by their validation error.
- **38th, Ajay Deonarine:** robust regression on the open and the last four prices.
- **41st, Anil Thomas:** his best model multiplied the last price by **1.014**, a constant also [published](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5775) by Alexander D'yakonov, who used the contest in his lectures and finished 18th.
- **233rd, n3n7i:** autoencoders and small neural nets over the 198 outputs, which predicted poorly.
- **Unknown rank:** one author, whose account no longer shows a name, used plain linear regression. His advice was to keep the 200 labelled days for validation only.

Ranks 4, 5, 7, 8 and 10 published nothing that I could find.

### How much of this ranking was luck?

![Slope chart of the public top ten at BattleFin: nine of ten teams fell to private ranks between 204 and 381, and only third place stayed near the top](/imgs/blogs/kaggle-early-market-competitions-2011-2016-13.webp)

A great deal. Of the public top ten, one survived in the private top ten. The other nine landed between 204th and 381st out of 424. Over all teams, public and private ranks correlate at only 0.17.

[Corey Chivers predicted this](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5603) in the middle of the contest. The public board used about 93 days. He drew 93 training days at random 1,000 times, and the MAE of the do-nothing forecast varied with a standard deviation of **0.0285**. The final gap between ranks 1 and 10 was 0.0024.

Be careful with that comparison. All teams are scored on the same days, so a bad day hurts everybody, and differences *between* teams vary less than the raw score. A competitor raised exactly this objection. The rank correlation of 0.17 settles the practical question anyway: the public score told you very little.

## Winton: 62 predictions, and most should be zero

### The game

Winton Capital, an investment manager, ran this contest to find employees. Each row is one unnamed stock in one unnamed five-day window.

![A five-day window with two past returns and 119 one-minute returns known, and 60 one-minute returns plus two daily returns to predict](/imgs/blogs/kaggle-early-market-competitions-2011-2016-14.webp)

You know two earlier returns, 119 one-minute returns and 25 masked features. You predict the next 60 one-minute returns and two daily returns, so 62 numbers per row. The score is MAE with hidden weights.

### The metric, with numbers

Suppose nine stocks return −4, −2, −1, −1, −0.5, 0, 1, 1 and 14 percent. You may only give one forecast for all of them.

![Nine returns on a line with zero, the median and the mean marked, and their mean absolute errors of 2.72, 2.67 and 3.00](/imgs/blogs/kaggle-early-market-competitions-2011-2016-17.webp)

The mean is +0.83 and costs 3.00 on average. Zero costs 2.72. The median, −0.5, costs 2.67 and wins. Under *squared* error the order reverses: the mean is best at 23.8, against 24.5 for zero and 25.6 for the median. So a model trained with the usual squared loss aims at the wrong number. In this contest, that was often worse than aiming at nothing.

The final board shows how powerful nothing was. All zeros scored 1728.62346 on private, a score shared by 227 teams. Of 829 teams, 370 did better. The winner beat zero by 1.088 points, or 0.063%.

### The data was replaced in the middle

In December 2015, Winton announced "holiday data". The private test set was replaced and all scores were reset. The host later [gave the reason](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18006): a few people had worked out how public and private rows were split, "submitted various targeted predictions to the public leaderboard", and used the scores to learn private results.

Glen Koundry (22nd) described how such probing could work. Rows with the same `Feature_7` move together. Direction is hard to predict, but *size* is not. So take a group that should move a lot, submit −0.01 and then +0.01, and see which one scores better.

The leading competitors objected to the reset. They argued that the rules had not forbidden their approach, and one wrote that calling the change a gift was an insult.

### Feature 7, and why cross-validation failed

During the contest, people argued about `Feature_7`. Was it a date, a date-and-sector code, or a stock ID? After it closed, the host [answered](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645): "Feature_7 is the key, as it is a date identifier."

Stocks move together on the same day. If you split rows at random, some stocks from a given day are in training and others in validation. The model learns what the market did that day, and it looks brilliant.

![Random folds place the same day on both sides of the split, while grouped folds keep each day on one side, with toy errors of 0.920 and 1.187 against 1.043 for predicting zero](/imgs/blogs/kaggle-early-market-competitions-2011-2016-16.webp)

You can reproduce the effect with features that contain no signal at all.

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold

rng = np.random.default_rng(1)
n_days, per_day = 100, 20
day = np.repeat(np.arange(n_days), per_day)
code = rng.permutation(n_days)[day] * 1000.0      # masked day id, like Feature_7
noise = rng.normal(size=(len(day), 4))            # features with no signal at all
market = rng.normal(0, 1, n_days)[day]            # shared by all stocks that day
y = market + rng.normal(0, 1, len(day))
X = np.column_stack([code, noise])

def cv(split):
    err = []
    for tr, te in split:
        rf = RandomForestRegressor(200, min_samples_leaf=5, random_state=0).fit(X[tr], y[tr])
        err.append(np.abs(y[te] - rf.predict(X[te])).mean())
    return np.mean(err)

print(f"predict zero       {np.abs(y).mean():.3f}")
print(f"random 5-fold      {cv(KFold(5, shuffle=True, random_state=0).split(X)):.3f}")
print(f"grouped by day id  {cv(GroupKFold(5).split(X, y, day)):.3f}")
```

```console
predict zero       1.043
random 5-fold      0.920
grouped by day id  1.187
```

Random folds report a 12% improvement over zero. Grouped folds report the truth: the model is worse than zero. The host listed the clues that were available. `Feature_7` was one of only two columns with no missing values, it topped every importance ranking, and its values never overlapped between training and test.

### Rank 1: Bill, no published method

Bill (team "Just Pay your Bill's") won with 1727.53575 and led the public board too. He never described the final model. About his approach to the *original* data, he wrote only that it was based "among other things" on active learning. That is a hint about an earlier dataset, not a description of the winning entry.

### Rank 2: Humberto Brandão, 74 edits

> "I only changed 74 points in the D+1... All the rest I sent as 0.0..."

![A field of zero cells with a few lit cells in the next-day column, representing 74 changed values out of 7,440,000](/imgs/blogs/kaggle-early-market-competitions-2011-2016-15.webp)

The new test file had 120,000 rows, [according to another competitor](http://intelligenttradingtech.blogspot.com/). That makes 7,440,000 predictions. Brandão moved 74 of them, all in the next-day column, and finished at 1727.73785, only 0.886 points better than zero.

His [explanation](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) has three parts:

- He worked out the role of `Feature_7` in Excel, by correlating the minute-by-minute series of different stocks. He believed that it combined day and sector. The host confirmed the day.
- He did not try to predict returns: "that is impossible, in my opinion". He aimed to "predict volatility, controlling risks".
- He thought the metric was flawed and says that he ran "thousands of tests" to exploit it.

The second point agrees with the host's own advice. Volatility is easier to predict than returns, and it tells you where the large returns are, which is where the score can improve. He has not published how he chose the 74 rows, or their direction.

**Assessment:** as a competition strategy, this is a clear reading of the rules. Small bets everywhere add noise, so make a few large ones. He called it a high-risk choice himself, and picked it over a safer entry a few hours before the end. With 74 bets, a different test set could easily have given a different result. The transferable part is to spend your effort where the size of the outcome is predictable, and to stay out elsewhere.

### Rank 3: Mendrika Ramarlina, simple models on drawdowns

Ramarlina (1727.81187) also won the student prize. In an [interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2016/02/12/winton-stock-market-challenge-winners-interview-3rd-place-mendrika-ramarlina/) he described an ensemble of two support vector machines and one regularised linear regression. The inputs were built by hand. Two examples are the size and length of the peak-to-valley fall during the day, and cumulative intraday returns.

He spent most of his time on features and kept the models plain. A single support vector machine that he did not select scored 1727.64, which would have been 2nd. It was only 98th on the public board. He concluded on the forum that local cross-validation "was useless in this competition".

**Assessment:** a drawdown squeezes 119 noisy numbers into one stable fact about the path, which is a sensible use of minute data. The host disagreed with his conclusion about validation: splitting by day would have worked. He did not report scores for individual features, so we cannot say how much the drawdowns added.

### Rank 5: anonemaus, one good day

anonemaus (1727.94920) rose from 678th on the public board to 5th. He joined after the reset, trusted his cross-validation, and first checked that his variables looked alike in training and test. He built features with "strong predictive power" that he declined to share, and submitted a forecast for only one of the two days. The other day was overridden by an older model that looked better on the leaderboard, which he regretted. **Assessment:** this is the best argument here for trusting a careful validation over a small public sample. It is also one case, and many teams made the opposite jump.

### Rank 7: rmldj, a stand-in target

rmldj (1727.98564) tried folds grouped by `Feature_7`. The results varied too much between folds, so he dropped them. He used a stand-in problem: predict the sum of the *known* returns from minutes 60 to 119. Because those exist in the test rows as well, he could check a model on test data without the leaderboard. **Assessment:** this is a clever idea that deserves reuse whenever training and test differ. Its weakness, which he admitted, is that a one-hour return is not a daily return. He did not describe the final model.

### Rank 9: vwood, trusting the public board

vwood (1728.03885) suspected that `Feature_7` was a time period. The proof was that grouping folds by it "killed most increases". After that he ignored most local results and trusted the public board. He did not share a model. He did point out that the famous median baseline is just a regression with no features and an L1 loss.

**Assessment:** the diagnosis was correct and nicely tested. The remedy is debatable. When honest validation says that your gains are not real, the useful reading is that they are not real.

### Ranks 15 to 339

- **15th, Kostas:** a Bayesian linear regression with heavy-tailed noise, two inputs (earlier daily return, and recent return including the first 120 minutes) and zeros for every minute. The [posted code](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) multiplies both inputs by the same weight, which looks like a typo.
- **18th, yilisg:** ignored all 25 features. He took a weighted average of known returns, sorted rows into 7, 8 and 9 bins, and submitted the average of the bin medians for the two days. Zeros elsewhere. "Maybe the trick to this competition is knowing what you cannot predict and stay simple."
- **22nd, Glen Koundry:** explained the sign-probing idea above. He did not say what he submitted.
- **25th, Mike Kim:** 10% bagged XGBoost and 90% column median for the two days and a few other columns. He kept only features whose distribution matched between training and test.
- **29th, cydonia:** predicted only the next day, using 30 averaged ExtraTrees models plus a constant times the day's total return. Recurrent networks were tried and discarded. The same handle finished 7th at BattleFin.
- **49th, KazAnova:** one linear regression on all features, trained for absolute error. The same regression trained for squared error scored worse than zero.
- **52nd, Willie Liao:** a large ensemble that "worked great in cv" and failed. His other entry, a weighted median for two columns and zeros elsewhere, took the place.
- **65th, Steve Armstrong:** posted guesses about seven masked features. Some looked like rankings of the average intraday move. Gains from tuning by group did not always reach the private set.
- **75th, SkyLibrary:** split rows into three clusters and used the median of each. Slightly better than one median.
- **207th, innovaitor:** boosted trees with absolute loss and [public code](http://intelligenttradingtech.blogspot.com/), validated on random folds. `Feature_7` was the top feature, and the gain disappeared on test data. An honest account of the trap above.
- **339th, Tamas:** daily returns were skewed, so a slightly negative median (−0.0005) was a safe bet.

The one-line median baseline has [its own thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/17370), which claimed 39th place in November 2015, before the reset. At the end, 124 teams beat what appears to be the median score. Ranks 4, 6, 8 and 10 published nothing that I could find.

**Stability.** Public and private ranks correlate at 0.80, but that is flattered by hundreds of tied zero and median entries. Of the public top ten, three stayed in the private top ten.

## The technique matrix

![Matrix of seven techniques against the four contests, each cell listing the final ranks that report using it](/imgs/blogs/kaggle-early-market-competitions-2011-2016-18.webp)

Read it by row. Starting from the last or fair price, and predicting only the change, is reported at the top of BattleFin and in the top ten of two others. Trees did well in the first two contests, where the horizon is short and the inputs describe market structure. In the last two, the best public solutions are nearly linear, trained for absolute error, or mostly zero. The matrix covers only what teams reported, so an empty cell means "not reported".

## What did not work

- **Squared loss under an absolute metric.** KazAnova's two identical regressions at Winton are the cleanest test. JacobJ gave the [same warning](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5582) at BattleFin: with squared loss, "you will get horrible results".
- **One model per security.** It lost in the Algorithmic Trading contest (ranks 4 and 5) and for Cragin at BattleFin. Separate models leave too little data for each. Yurgenson's per-stock regressions are the exception, and they used two inputs and heavy shrinkage.
- **Complex models on long horizons.** Autoencoders, recurrent networks and large ensembles were tried at BattleFin and Winton and set aside by the people who tried them.
- **Anonymous news inputs.** At BattleFin, ranks 2, 3 and 9 could not make them help. The winner used exactly one of 244.
- **Random validation splits.** They failed on overlapping bond rows and on Winton days, for the same reason.
- **Tuning on the public board.** Nine of BattleFin's public top ten fell below 200th.
- **Rebuilding tools.** The Java random forest gained nothing.

## Lessons that carry over

1. **Write the do-nothing forecast first, and model the difference.** Then a useless model costs you little.
2. **Limit how far you can move from it.** Clamp the multiplier, halve the correction or stop training early. The top three at BattleFin each did one of these.
3. **Use the loss that is scored.** For MAE, that means medians and L1 fits.
4. **Find what ties rows together** (a day, a bond, an overlapping window) and never let it cross the split. The [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) contest later raised the same question with time steps.
5. **Spend model capacity where the signal is.** Seven blocks of growing length are a good default picture for any multi-step forecast.
6. **Split by market structure before you add complexity.** Buyer or seller, dealer or customer, callable or not.
7. **Compare the gap between teams with the noise of the test set.** If the noise is larger, do not read much into ranks. [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) is the extreme later example.

## What does not transfer to a real trading desk

**A lower error is not a profit.** After the Algorithmic Trading contest, Cole Harris asked whether anyone had checked. Will Cukierski estimated that the best models improved the average error by about 10 pence, from 86. He added that everyone else sees the same shock and can run the same regression. Harris noted that his "buy" models never predicted a future bid above the price just paid, so a trader following them would never trade.

**The gains are smaller than costs.** Yurgenson put the bar at more than 0.1% per transaction. His own validation suggested about 0.05% before costs. His sensible use for such a forecast is timing: if you already plan to sell today, it can help you to choose between 2 PM and the close.

**Several winning moves need a test file.** Matching training rows to test rows, training on shifted test data, probing the board and changing 74 cells all depend on holding tomorrow's inputs today. A desk has none of that.

**Some things do transfer.** Residuals against a fair value, bounded corrections, splits by trade type, features scaled by tick size and validation grouped by day are all ordinary practice in good research teams. The later [Optiver volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions) and [Optiver closing auction](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) contests show how far those ideas go with richer order-book data, and [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) replaces error with a score closer to profit.

If you remember one habit from these four contests, take this one. Before you ask how good your model is, ask how good *nothing* is, and make the model earn every step away from it.

## References

Ranks and scores come from Kaggle's archived private leaderboards. Rank correlations and percentage gains are my own calculations from them. Method descriptions come from the authors' own words or code, and many are partial. The table has one row per competitor account, 49 in total.

**Competition pages and data discussions**

- [Algorithmic Trading Challenge](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge)
- [Benchmark Bond Trade Price Challenge](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge)
- [The Big Data Combine by BattleFin](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge)
- [The Winton Stock Market Challenge](https://www.kaggle.com/competitions/the-winton-stock-market-challenge)
- [Identical quotes at events 50 and 51](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1039)
- [Milestone prize dispute](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1111)
- [Bond held-out scores versus leaderboard](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1778)
- [Variability of MAE at BattleFin](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5603)
- [The hint thread at BattleFin](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5582)
- [Winton host on the data change](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18006)
- [Winton host on Feature_7](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645)
- [One-line median baseline](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/17370)

**Writeups**

| Contest | Rank | Team or author | Writeup |
| --- | --- | --- | --- |
| Algo Trading | 1st | Ildefons Magrans | [paper](https://www.jstage.jst.go.jp/article/transinf/E96.D/3/E96.D_742/_pdf) · [interview](https://web.archive.org/web/2013/http://blog.kaggle.com/2012/01/26/meet-the-winner-of-the-algo-trading-challenge-an-interview-with-ildefons-magrans/) |
| Algo Trading | 2nd | alegro | [thread](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236) |
| Algo Trading | 3rd | vsh | [thread](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236) |
| Algo Trading | 4th | Thomas, Hefele, Cukierski | [interview](https://web.archive.org/web/2013/http://blog.kaggle.com/2012/01/26/mind-over-market-the-algo-trading-challenge-4th-place-finishers/) · [thread](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236) |
| Algo Trading | 5th | VikP | [thread](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236) |
| Algo Trading | 6th | S&B 500 | [thread](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236) |
| Algo Trading | 9th | DejaVu | [thread](https://www.kaggle.com/competitions/AlgorithmicTradingChallenge/discussion/1236) |
| Bond | 2nd | S&B500 | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| Bond | 3rd | VikP & Sergey | [interview](https://web.archive.org/web/2013/http://blog.kaggle.com/2012/07/03/bond-fire-of-the-data-scientists-interview-with-benchmark-challenge-3rd-place-finishers/) |
| Bond | 7th | GlenK | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| Bond | 9th | Neil Thomas (Anil Thomas) | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| Bond | 10th | Toms' Friends | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| Bond | 13th | Wayne Zhang | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| Bond | 14th | ivo | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| Bond | 16th | Vivek Sharma | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| Bond | 37th | teaserebotier | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) · [weights](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1837) |
| Bond | 226th | The suffocated | [thread](https://www.kaggle.com/competitions/benchmark-bond-trade-price-challenge/discussion/1833) |
| BattleFin | 1st | BreakfastPirate | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) · [code](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 2nd | SY | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) · [code](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 3rd | Ed Ramsden | [code](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 6th | icetea | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) |
| BattleFin | 9th | Dmitry Efimov | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) |
| BattleFin | 13th | Brandon Kelly | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) · [code](https://github.com/bckelly80/BDC) |
| BattleFin | 15th | pcaveman (Alexey Kaparis) | [code](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 16th | Algoasaurus (Bruce Cragin) | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) |
| BattleFin | 22nd | Gert | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) |
| BattleFin | 23rd | Big Bear | [writeup](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 26th | Steve Armstrong | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 35th | Amit Juneja | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 38th | Ajay Deonarine | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach) |
| BattleFin | 41st | Anil Thomas | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) |
| BattleFin | 233rd | n3n7i | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5449) |
| BattleFin | unknown | unnamed account | [thread](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5941) |
| Winton | 2nd | Humberto Brandão | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 3rd | Mendrika Ramarlina | [interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2016/02/12/winton-stock-market-challenge-winners-interview-3rd-place-mendrika-ramarlina/) · [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18583) |
| Winton | 5th | anonemaus | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18606) |
| Winton | 7th | rmldj | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645) |
| Winton | 9th | vwood | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 15th | Kostas | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 18th | yilisg | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 22nd | Glen Koundry | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18006) |
| Winton | 25th | Mike Kim | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 29th | cydonia | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 49th | KazAnova | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 52nd | Willie Liao | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 65th | Steve Armstrong | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18601) |
| Winton | 75th | SkyLibrary | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18583) |
| Winton | 207th | innovaitor | [blog and code](http://intelligenttradingtech.blogspot.com/) |
| Winton | 339th | Tamas | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |

**Code and earlier work**

- [Lecture code by Alexander D'yakonov](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5775)

**Papers**

- [Winning the Kaggle Algorithmic Trading Challenge (Magrans de Abril and Sugiyama, 2013)](https://www.jstage.jst.go.jp/article/transinf/E96.D/3/E96.D_742/_pdf)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
