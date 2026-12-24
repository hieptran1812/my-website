---
title: "How Kagglers reverse-engineer anonymised market data: ticks, shuffles and hidden columns"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Eight Kaggle market contests hid their prices, dates, stock names or column meanings, and competitors got much of it back. This post explains each recovery technique in plain language, with runnable toys, the score it bought, when it breaks, and which habits are worth keeping on a real desk."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "data-leakage", "reverse-engineering", "feature-engineering", "order-book", "time-series", "cross-validation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 32
---

> **TL;DR.** When a trading firm runs a Kaggle contest, it hides things: real prices, dates, stock names, what the columns mean. Competitors keep getting them back, because each way of hiding leaves its own trace. A price divided by a constant still moves in steps of one cent. A shuffled table still has neighbours that look alike. An average still contains the numbers that went into it. In the best-documented case, Optiver's 2021 volatility contest, features built on similar moments took one model from 0.22492 (1,358th place) to 0.19699 (1st), by the winner's own later tests. But **most of that gain survives without any code-breaking**: skip the price trick and the same model still scores 0.20367, good for 9th. **The lesson:** treat the data as evidence. Ask how each column was made, test your theory with a number, and check whether you would have the same information in real life before you build on it.

![Five panels showing what each mask leaves behind: equal steps, similar neighbours, telling gaps, a sum you can subtract, and rows that move together](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-1.webp)

The picture above is the whole post. Each panel shows one way to hide market data and the trace it leaves. The rest of the article takes the traces one at a time: what it is, why it works, which teams used it, what it bought, and when it fails.

You need no finance background. If you want the general rules of these contests first, start with [how market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work).

## Why hosts hide the data

A trading firm that publishes market data has three worries.

1. **Cheating.** If you know that a row is Amazon on March 12, 2020, you can look up what happened next.
2. **Secrets.** The columns may come from the firm's own trading systems. Their names would tell competitors what the firm measures.
3. **Fairness.** Winton's host [said](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645) they hid column meanings so that nobody with a financial background would "know" what to do with them.

So they transform the data. Five transformations cover nearly every case:

| Mask | What the host does | What it leaves behind |
| --- | --- | --- |
| Rescale | Divide each price by a starting price | Steps of equal size |
| Shuffle | Put the rows in random order | Similar rows were once neighbours |
| Rename | `volume` becomes `feature_101` | Gaps and shapes that hint at the meaning |
| Smooth | Publish a running average, not the raw value | Two averages in a row differ by one new value |
| Encode | Replace the date by a code | Rows with the same code move together |

A mask has to destroy what the host wants hidden and keep what the model needs. That is the weakness. Volatility models need the *shape* of the price path, so the shape stays, and the shape carries the tick. No host can remove every trace without also removing the signal.

### Who found what

![Matrix of six kinds of clue against eight contests, with filled cells where a participant published the finding](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-2.webp)

The matrix covers eight contests where a participant published a finding of this kind. An empty cell means I found no published example, not that nobody did it. All of these are explained below.

### Three questions, not one

People use the word "leak" for all of this, and it blurs the discussion. nyanp, who won the Optiver volatility contest, [split it into three](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/276804): recovering the real price, recovering the order of time, and using information from the future. They are separate. You can use the future without knowing the order, and you can know the price without using the future.

I will ask three things about every technique:

- **Is it true?** Can you check the recovery against something independent?
- **Is it useful?** Did it improve a score, and by how much?
- **Is it allowed, and would it exist in real life?** These are different. nyanp called their own method legal under the rules, and "probably not what the host wanted".

## Clue 1: the smallest step gives back the price

**What it is.** US stocks are quoted in steps of one cent. That step is called the **tick**. In [Optiver's 2021 volatility contest](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions), every price in a ten-minute window was divided by the price at the start of that window. A 62.50-dollar stock starts at 1.00000. When it moves up one cent, the published number becomes 62.51 / 62.50 = 1.00016.

Division scales everything, including the tick. So look for the smallest step between two published prices, and assume it is one cent:

$$\text{price} = \frac{0.01}{\text{smallest step}} = \frac{0.01}{0.00016} = 62.50$$

![A normalised price path climbing a grid of equal steps, where one step of 0.00016 equals one cent and gives back a price of 62.50 dollars](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-3.webp)

**Why it works.** Real prices are not smooth numbers. They live on a grid. Dividing the grid by a constant gives a finer grid, but it is still a grid, and its spacing is exactly the piece of information the host removed.

**Who used it.** The idea came from a [forum post](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/256725) that its author later deleted. Stas Sl's [notebook](https://www.kaggle.com/stassl/recovering-time-id-order?scriptVersionId=71499310) credits it to a user called nquay3 and explains it with charts. From there it reached [first place](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors), [seventh place](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/michael-poluektov-7th-place-main-ideas) and others. Michael Poluektov, who finished seventh, wrote that his public position "can be mostly attributed to 'The Leak'".

Two years later Optiver ran [Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) with prices rescaled in a similar way, and the same trick worked again.

### Which formula should you use?

There are two published versions. nyanp sorts all distinct prices in the window and takes the smallest gap. Stas Sl looks at the moves from one moment to the next, takes the smallest as one tick, works out how many ticks every other move is worth, and averages. The second should be more precise, since it uses all the moves and not one. I tested both, plus a combination, on made-up prices stored in single precision:

```python
import numpy as np
rng = np.random.default_rng(3)

def window(price, sigma, n=600, quote_prob=0.25):
    """One 10-minute window: a cent-quoted price, divided by its first value."""
    r = sigma / np.sqrt(n) * rng.standard_normal(n)
    path = np.round(price * np.exp(np.cumsum(r)), 2)
    keep = rng.random(n) < quote_prob             # the book does not update every second
    keep[0] = True
    seen = path[keep]
    return (seen / seen[0]).astype(np.float32), seen[0]

def smallest_gap(p):                              # nyanp's version
    return 0.01 / np.diff(np.unique(p)).min()

def average_gap(p):                               # Stas Sl's version
    d = np.abs(np.diff(p.astype(float)))
    d = d[d > 0]
    ticks = np.round(d / d.min())                 # every move is a whole number of ticks
    return 0.01 / np.mean(d / ticks)

def both(p):                                      # sorted gaps, then average over tick counts
    d = np.diff(np.unique(p.astype(float)))
    return 0.01 / (d.sum() / np.round(d / d.min()).sum())

for price in (8, 60, 200, 900, 3000):
    out = []
    for _ in range(400):
        p, true = window(price, 0.003)
        if len(np.unique(p)) < 3: continue
        out.append([smallest_gap(p) / true - 1, average_gap(p) / true - 1,
                    both(p) / true - 1])
    e = np.abs(out)
    med, bad = 100 * np.median(e, axis=0), 100 * np.mean(e > 0.05, axis=0)
    print(f"${price:>5}  median error %  " + "  ".join(f"{x:6.3f}" for x in med)
          + "   | off by >5%:  " + "  ".join(f"{x:4.1f}%" for x in bad))
```

```console
$    8  median error %   0.002   0.001   0.001   | off by >5%:   0.0%   0.0%   0.0%
$   60  median error %   0.024   0.002   0.001   | off by >5%:   0.0%   0.0%   0.0%
$  200  median error %   0.103   0.003   0.001   | off by >5%:   0.0%   0.0%   0.0%
$  900  median error %   0.221   0.005   0.001   | off by >5%:   0.0%   0.8%   0.0%
$ 3000  median error %   1.677   0.008   0.566   | off by >5%:   0.0%  14.5%   0.0%
```

The columns are nyanp's version, Stas Sl's version, and the combination.

![Median error of three tick estimators at 60, 900 and 3,000 dollars, beside the share of windows that are wrong by more than five percent](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-4.webp)

For ordinary prices, all three are close enough. The 3,000-dollar row is the interesting one. There one cent is 0.0000033 of the price, which is near the rounding limit of the stored number.

- The **smallest gap** is off by 1.7%, because it picks the one gap that rounding shrank the most. It is never badly wrong.
- The **average of moves** has a tiny typical error, but in 14.5% of windows it is badly wrong. An expensive stock often jumps several cents at a time. If no single move was exactly one cent, the method takes a bigger jump for the tick and returns a price that is far too low.
- The **combination** takes gaps between sorted prices, which are more likely to contain a one-cent pair, and then averages. It avoids both problems here.

This is a toy, not a rerun of the contest. The point is general: a small median error can hide a method that fails one time in seven. Look at the worst cases before you feed a recovered number to a model.

**When it fails.**

- **The tick is not one cent.** Stas Sl's notebook warns that the method assumes a constant tick. Optiver's own data scientist [pointed out](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/256725) that European exchanges change the tick with the price of the share.
- **The price never moves by one tick** during the window, as above.
- **A split changes the price** but not the company. General Electric combined eight shares into one in July 2021, so its price jumped and its share counts shrank. [Stas Sl suspected](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/279170) that the changed trade sizes were why his entry fell from 1st on the public board to 154th.

**Assessment.** This is the cheapest and most reliable clue in the post. It costs three lines and you can verify it, since stock prices are public. By itself it is nearly worthless: knowing that a stock costs 62.50 dollars says little about its next ten minutes. Its value is that it unlocks the next two clues. On a real desk it is worth nothing at all, because you already know the price.

## Clue 2: a price history gives back the name

**What it is.** Recover the price for one masked stock on every day, and you have a price chart without a name. Price charts are close to unique. Compare yours with public ones and see which fits.

![A masked price line slid along a known public price line: two positions fit badly and one fits almost perfectly](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-5.webp)

**How it was done.** In Trading at the Close, lognorm published [a notebook](https://www.kaggle.com/code/lognorm/de-anonymizing-stock-id) that does this in a clever order:

1. Estimate a price for each stock and day from the smallest step.
2. Pick **one easy stock**. They chose Microsoft, because it is a big part of the Nasdaq and had not split since 2003.
3. Slide the masked 481-day history along Microsoft's real history, and find the stock number and starting date with the smallest distance.
4. That fixes the calendar for *everybody*. Now match the other stocks, using only the last month or so, so that older splits do no harm.

Step 2 is the smart part. Matching 200 unknown stocks at unknown dates is a large search. Matching one well-behaved stock first turns it into 200 small ones.

The author was open about the limits. Some stocks do not match well, the dates may be "off by a day or two", and the published list assigns GOOGL to two different numbers, because their price source had only one of Google's two share classes.

In the volatility contest the same idea needed only a glance. The most expensive stock, number 61, moved between about 1,800 and 3,500 dollars, which fits only Amazon. Stock 31, at 6 to 14 dollars, looked like General Electric.

**What it bought.** A name lets you attach outside facts. O Yuksel, 15th in Trading at the Close, [used the list](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/o-yuksel-15th-place-solution) to add each stock's industry and a numerical summary of its past price behaviour. He then dropped the raw stock number, so that the model would not break when a company left the exchange. He reports no separate gain for this. The larger improvements in that contest came from [retraining during the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase).

**Assessment.** Impressive, and mostly a curiosity. The scored months came after the deadline, so knowing the names could not reveal the answers. The part I would copy is what Yuksel did next: describe a stock by its properties instead of its number. That works on stocks the model has never seen.

## Clue 3: similar rows were once neighbours

**What it is.** Optiver shuffled its ten-minute windows, so window 5 and window 6 were unrelated in time. But stock prices change slowly over weeks. If you line up the recovered prices of all 112 stocks at two moments, similar price lists mean nearby dates. Sorting the windows so that neighbours look alike rebuilds the calendar.

Think of a box of holiday photos without dates. One photo of a child tells you little. Photos of a whole class of growing children are easy to put in order.

**How.** Build a table with one row per window and one column per stock, filled with recovered prices. Then ask an algorithm to place all rows along a single line, similar rows close together. Stas Sl used **spectral embedding**, which links each row to its nearest neighbours and then stretches that chain out. nyanp used **t-SNE**, which tries to keep close points close, with a single output dimension. A follower of nyanp's noted that it is also a [travelling salesman problem](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/274970): find the shortest route that visits every row once.

This toy shows why you need many stocks, and why the choice of algorithm matters:

```python
import numpy as np
from sklearn.manifold import SpectralEmbedding, TSNE
from sklearn.decomposition import PCA
from scipy.stats import spearmanr

def recover(S, T=600, seed=0, factor=0.012, idio=0.012):
    rng = np.random.default_rng(seed)
    mkt = factor * rng.standard_normal((T, 1)) * rng.uniform(0.5, 1.5, S)
    logp = np.cumsum(mkt + idio * rng.standard_normal((T, S)), axis=0)
    P = np.exp(logp)
    Z = (P - P.min(0)) / (P.max(0) - P.min(0))
    shuffle = rng.permutation(T)
    Z = Z[shuffle]
    rows = {}
    rows["PCA, first axis"] = PCA(1).fit_transform(Z)[:, 0]
    rows["spectral embedding"] = SpectralEmbedding(1, n_neighbors=15, random_state=0).fit_transform(Z)[:, 0]
    rows["1-D t-SNE"] = TSNE(1, perplexity=60, random_state=0, init="pca").fit_transform(Z)[:, 0]
    out = {}
    for k, e in rows.items():
        seq = shuffle[np.argsort(e)]               # true times, in recovered order
        out[k] = (abs(spearmanr(e, shuffle)[0]), np.median(np.abs(np.diff(seq))))
    return out

for S in (1, 5, 112):
    runs = [recover(S, seed=s) for s in range(5)]
    for k in runs[0]:
        rho, gap = np.mean([r[k] for r in runs], axis=0)
        print(f"{S:4d} stocks  {k:20s} rank corr {rho:.3f}   median jump {gap:5.1f} windows")
```

```console
   1 stocks  PCA, first axis      rank corr 0.675   median jump  40.6 windows
   1 stocks  spectral embedding   rank corr 0.675   median jump  41.0 windows
   1 stocks  1-D t-SNE            rank corr 0.675   median jump  40.6 windows
   5 stocks  PCA, first axis      rank corr 0.674   median jump  33.0 windows
   5 stocks  spectral embedding   rank corr 0.865   median jump   5.2 windows
   5 stocks  1-D t-SNE            rank corr 0.772   median jump   4.4 windows
 112 stocks  PCA, first axis      rank corr 0.718   median jump  35.8 windows
 112 stocks  spectral embedding   rank corr 1.000   median jump   1.0 windows
 112 stocks  1-D t-SNE            rank corr 0.833   median jump   1.0 windows
```

"Median jump" is the time distance between two rows that end up next to each other. The ideal is 1.

![Three scatter plots of recovered position against true time: a cloud for one stock, three broken pieces for an unlucky t-SNE run, and a straight line for spectral embedding](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-6.webp)

- **One stock is hopeless.** It passes through the same price many times, so May and November look identical.
- **Five stocks** already put most neighbours close together.
- **With 112 stocks**, spectral embedding rebuilds the line in every run. t-SNE does so in four runs out of five. In the fifth it returned three perfect pieces, glued together wrongly, one of them backwards.

That failure is the important part. The median jump is still 1.0, so a local check passes. Only a comparison with real prices reveals that the overall order is broken.

**How the winner checked it.** nyanp compared the result with public price data and found that training covered January 2020 to March 2021. The direction was still unknown, since a line can be read from either end. They fixed it with Amazon, which rose over the period.

### Check the detective, too

nyanp went one step further and guessed how the host had cut the day. Their writeup says the market was open for 443 days in that period, which gives 3,833 / 443, or about 8.65 windows a day. That suggested half-hour slots from 10:30 to 15:00, at most nine a day. They labelled it a guess.

The day count looks wrong to me. January 1, 2020 to March 31, 2021 is only 456 calendar days. Remove weekends and exchange holidays, and I count **314** trading days. That gives 3,833 / 314, or about 12.2 windows a day.

![A trading day from 9:30 to 16:00 cut into thirteen half-hour slots, with an average of 12.2 windows a day against nine in the shorter schedule](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-7.webp)

A US session runs from 9:30 to 16:00 and holds 13 half-hour slots. An average of 12.2 fits a schedule covering nearly the whole day, and it cannot fit one with nine slots. My version is also an inference, and the host never confirmed any schedule. The recovery of the order does not depend on it. Still, it is a good example: a theory about hidden data should survive simple division.

**What it bought.** Less than you would expect. nyanp used the order to validate on later data and to spot columns that drift. They did **not** feed it to the model, because nothing guaranteed that hidden test rows would be sorted correctly. In their [later tests](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/302626), time-ordered validation improved the final score from 0.19734 to 0.19699. That is only 0.00035, though it cannot measure what a trustworthy yardstick is worth over months of decisions.

**Assessment.** The best use of a recovered order is as a measuring tool. If the order is slightly wrong, a validation split hardly suffers. A feature like "volatility in the next window" would break without warning. nyanp drew that line in the right place.

## Clue 4: a shuffle made by a computer can be replayed

**What it is.** Clue 3 rebuilds an order from evidence. Sometimes you can simply undo the shuffle. Computers do not shuffle randomly: they follow a recipe that starts from a number called the **seed**. The same seed always gives the same shuffle. If the seed is a small number, you can try them all.

**Where it happened.** In [DRW's 2025 crypto contest](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions), the test rows were one-minute snapshots in random order. A participant called gromml [reported](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588610) that the host had shuffled them with `random_state=700`. In the replies, Ern711 described how to find such a number: undo the shuffle for each candidate, and measure whether neighbouring rows look alike.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
n = 20_000
x = np.zeros(n)                                   # a slow feature, like resting order size
for t in range(1, n):
    x[t] = 0.95 * x[t - 1] + rng.standard_normal()
true = pd.DataFrame({"t": np.arange(n), "x": x})
test = true.sample(frac=1, random_state=700).reset_index(drop=True)   # what the host ships

def undo(col, seed):
    order = np.random.RandomState(seed).permutation(len(col))   # what .sample() draws
    out = np.empty_like(col)
    out[order] = col
    return out

def lag1(v):
    return np.corrcoef(v[:-1], v[1:])[0, 1]

x_test = test["x"].to_numpy()
print(f"as shipped: lag-1 correlation {lag1(x_test):+.3f}")
scores = np.array([lag1(undo(x_test, s)) for s in range(1000)])
top = np.argsort(-scores)[:3]
for s in top:
    print(f"seed {s:4d}: {scores[s]:+.3f}")
print("rows back in place:", (undo(test["t"].to_numpy(), top[0]) == np.arange(n)).mean())
```

```console
as shipped: lag-1 correlation -0.003
seed  700: +0.948
seed  437: +0.027
seed  955: +0.021
rows back in place: 1.0
```

![Correlation between neighbouring rows for seeds 0 to 999, every tenth one plotted: noise near zero everywhere and a single spike at seed 700](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-8.webp)

There is no partial success here. The 999 wrong seeds give noise around zero, and the right one gives 0.948. (The chart plots every tenth seed.) You need no knowledge of markets, only one column that changes slowly.

**Why it was so damaging.** The label described the price move just *after* each minute. With the rows in order, later rows show what happened next. [Public scores reached 0.8](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/584032) and above, where honest models had about 0.1. A first clue had come earlier: Tomas Uždavinys [added up the training labels](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/580239) and got a curve that looked like the price of Bitcoin.

**What the host did.** DRW [banned](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588839) the use of any test row to predict another, then [replaced the data](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/589052) 16 days before the deadline. Participants soon reported that the new order had been worked out as well. In the end, review of the winning code had to do the job. One participant raised a gap that no code review can close: someone could use the ordered test set at home to choose settings, then submit a clean notebook with those settings typed in.

**Assessment.** Of everything in this post, this is the only technique with no legitimate use in its contest. It was banned, and it says nothing about markets. It matters because of what it teaches anyone who publishes data: a fixed seed is not a secret. Draw the order from a secure random source, or do not hand out the full test file at all.

## Clue 5: you may not need the order

**What it is.** Here is the most useful finding of the volatility contest. You do not have to know *when* a window happened. It is enough to find windows that *resemble* it, and average what happened in them. This is called **nearest neighbours**.

Volatility comes in spells. If the market was nervous at 11:00, it was probably nervous at 10:30 and at 11:30. Windows with similar prices, similar volatility or similar trade sizes tend to be from the same spell. Averaging them gives a steadier picture of the mood than ten noisy minutes can.

nyanp's version searched along two directions, similar windows and similar stocks, with [seven definitions of "similar"](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/302626) and groups of 2 to 40 neighbours. That gave 360 of their 600 or so features.

**What it bought.** This is the best measurement we have of what code-breaking is worth. After the contest, nyanp re-ran one LightGBM model (a common method built from many small decision trees) with pieces removed. Lower is better:

| Neighbours found by | Private error | Rank it would get |
| --- | --- | --- |
| nothing | 0.22492 | 1,358 |
| volatility | 0.21135 | 12 |
| trade size | 0.20798 | 10 |
| volatility and trade size | 0.20367 | 9 |
| recovered price only | 0.19999 | 7 |
| all three | 0.19734 | 2 |
| all three, with time-ordered validation | 0.19699 | 1 |

![Error falling in steps from 0.22492 without neighbours to 0.20367 without the price trick, 0.19734 with it and 0.19699 with time-ordered validation](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-9.webp)

The whole distance is 0.22492 − 0.19699 = 0.02793. Neighbours that use *no* recovered price cover 0.02125 of it, or 76%. The price trick adds 0.00633, or 23%. Time-ordered validation adds the last 0.00035, about 1%.

Read the ranks with care too. Without the price trick, nyanp would have finished ninth, still a superb result, but not first. The trick decided who won. It did not decide who was good.

**Others who got there without the code-breaking.**

- The [4th-place team](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio) looked for windows with "similar market conditions" and did not realise that the order could be recovered at all. They added a feature that says how close the nearest window is compared with the k-th nearest, so the model knows how far to trust the average.
- [H2O Trader](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/h2o-trader-public-12-place-short-solution), 18th, added averages over the closest windows and saw its validation error fall from 0.211 to about 0.198.
- Stas Sl's notebook ran the simplest version. One input, current volatility, gave an error near 0.27. Adding the volatility of similar windows brought it to 0.23, and more than about six neighbours added nothing.

**The catch: the neighbour may be from the future.** A similar window is just as likely to come *after* yours. If the market was calm half an hour later, that is part of your answer. No rule of the contest forbade it, and nyanp noted that popular public notebooks did the same thing without saying so. Ironically, they added, you would need the exact order of time in order to avoid it.

nyanp believed neighbours taken only from the past would still help a real model. That is plausible, since volatility spells are real. But nobody published a test of it, so the share of the gain that would survive is unknown.

**Where it did not transfer.** In [Ubiquant's contest](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) a few months later, one team [reused the neighbour features](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320725) and scored 0.1580 on the public board. Others in the thread warned that it would overfit, and pointed out that Ubiquant's time steps were already in order. That score does not appear in the final top 20.

**Assessment.** The most valuable idea here, and the only one I would try first on a new problem. It needs a slow-moving state that many rows share. Volatility has one. Next-day returns mostly do not. Before using it, restrict neighbours to the past and measure again. If the gain disappears, you were reading the answer.

## Clue 6: an average can be taken apart

**What it is.** Hosts like to publish smoothed columns. But if you have the average today and the average yesterday, the difference tells you what was added. A bathroom scale that only shows your monthly average still gives away this morning's weight, if you write down two readings in a row.

Two common averages leave two different traces:

![Left, the fading average gives past values weights that shrink by eight percent a step. Right, the plain average resembles its own past along a straight line that reaches zero at the window length](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-10.webp)

### The fading average: Two Sigma, 2016

In [Two Sigma's first contest](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions), the host withheld yesterday's target. A competitor called cc05 wondered why two columns, `technical_20` and `technical_30`, were so useful. In [a public notebook](https://www.kaggle.com/code/chenjx1005/physical-meanings-of-technical-20-30) they tried predicting *yesterday's* target from *today's* column. The score jumped to 0.26, in a contest where good scores were around 0.02.

They then measured how much weight each past day had in the difference of the two columns. The weights shrank by a constant 0.92 per step, the signature of a fading average:

$$F_t = 0.92\,F_{t-1} + 0.07\,y_{t-1} \quad\Rightarrow\quad y_{t-1} = \frac{F_t - 0.92\,F_{t-1}}{0.07}$$

A worked example. If the column was 0.0100 yesterday and is 0.0106 today, then the hidden value was (0.0106 − 0.0092) / 0.07 = 0.020, a gain of 2%.

**The price of undoing an average.** Look at the division by 0.07. Any small error in $F$ is multiplied. If each published value carries an independent error of size $e$, the recovered value has an error of $\sqrt{1 + 0.92^2}/0.07 \approx 19.4$ times $e$. Rounding that you would never notice in the average becomes noise you cannot ignore. The slower the average, the worse it gets. The two columns were also cut off at zero, which loses information for good. That is why teams reported a match of [about 0.82](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29464) on the contest's scale, not 1.

**What it bought.** Several published solutions are built on the recovered value, including those that finished 12th and 18th. It gave them three things: the latest move, a live reading of how stormy the market was, and a stand-in for the hidden target when updating a model. It did not decide the contest. Second place used simple differences of the same columns, and a linear model can learn the subtraction by itself.

### The plain average: Jane Street, 2024

[Jane Street's second contest](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) asked for a forecast of `responder_6` and never said what it was. John Payne [compared the series with delayed copies of itself](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555562). The similarity fell in a straight line and reached zero at a delay of exactly 20 steps.

That straight line has a simple cause. Two 20-step averages that start 5 steps apart share 15 of their 20 ingredients, so their correlation is 15/20 = 0.75. At a delay of 20 they share none. Payne found the same shape reaching zero at 4 steps for `responder_8` and 120 steps for `responder_7`.

He then checked the theory against something he had not used: the anonymous tags in the host's own metadata file. The tags grouped the nine responders exactly by those three window lengths. An independent match like that is worth more than another plot of the same data.

**What it bought.** Evgeniia Grigoreva, 8th, [built new practice targets](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) from it. Three 20-step averages placed end to end make a 60-step average, and two 4-step averages make an 8-step one. Training on these as well as the real target was worth about +0.001 on scores near 0.02. It also told everyone what to expect: Payne's reading is that the target is an average of *future* returns, which explains why scores were so low. The host has not confirmed it.

**Assessment.** This is reverse engineering at its best. It breaks no rule, uses no future data, and produces understanding as well as features. It is also the most common situation outside Kaggle, since vendors sell smoothed, resampled columns with thin documentation every day. Plot the similarity of each column with its own past before you do anything else with it.

## Clue 7: gaps and constants explain the columns

**What it is.** Renaming a column hides its name, not its behaviour. In [Jane Street's first contest](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions), 130 columns had no names. Gregory Calvez worked out what groups of them meant in two notebooks, mostly by looking at where data was *missing*.

**The gaps.** Blank cells appeared [twice a day](https://www.kaggle.com/gregorycalvez/de-anonymization-time-aggregation-tags), at the open and around midday. Some columns stayed blank for longer than others. His explanation: the underlying quantity stops briefly, perhaps for an auction or lunch break. Any average that looks back over that moment is blank too, and it stays blank until the gap has left its window. So the length of the blank stretch tells you how far the column looks back.

![A three-minute halt in a hidden series produces blank stretches of 5, 12 and 32 minutes in three columns, which reveals windows of 3, 10 and 30 minutes](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-11.webp)

```python
import numpy as np
rng = np.random.default_rng(0)
minutes = 390
hidden = rng.normal(size=minutes)                 # e.g. trade count per minute, never published
hidden[200:203] = np.nan                          # a scheduled 3-minute halt

def rolling_mean(u, w):
    out = np.full(len(u), np.nan)
    for t in range(w - 1, len(u)):
        out[t] = u[t - w + 1 : t + 1].mean()      # any NaN inside the window poisons it
    return out

for name, w in {"feature_A": 3, "feature_B": 10, "feature_C": 30}.items():
    gone = np.isnan(rolling_mean(hidden, w))
    opening = np.argmin(gone)                     # NaNs before the first value
    midday = gone[100:].sum()
    print(f"{name}: {opening:2d} blank at the open, {midday:2d} at midday"
          f"  -> window {opening + 1} or {midday - 3 + 1}")
```

```console
feature_A:  2 blank at the open,  5 at midday  -> window 3 or 3
feature_B:  9 blank at the open, 12 at midday  -> window 10 or 10
feature_C: 29 blank at the open, 32 at midday  -> window 30 or 30
```

Both routes agree without looking at a single value. A column with a window of *w* minutes is blank for the first *w* − 1 minutes of the day, and for *w* − 1 extra minutes after a halt.

With this he decoded five of the anonymous tags as look-back lengths of about 0.03%, 0.27%, 0.59%, 1.33% and 4.55% of a trading day. A sixth marked totals that grow all day. He also converts them to minutes, from about 20 seconds to 30 minutes. Trust the percentages more: his conversions imply trading days of quite different lengths.

**The constants.** In [the second notebook](https://www.kaggle.com/gregorycalvez/de-anonymization-price-quantity-stocks) he plotted two running totals against time and saw that the points fell on separate smooth curves, one for each stock. He wrote a clustering routine to pull them apart. Then he noticed that features 41, 42 and 43 never changed within a cluster. They identified the stock for that day, and the clustering had been unnecessary. He says so plainly in the notebook, which I admire.

He marked the rest as guesses: one tag for prices, one for volume, one that sits on a grid like a bid-ask spread, and `feature_0` as buy or sell.

**What it bought.** Some, and unevenly:

- Dmitry Yudin, 39th, [used the look-back lengths](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) to justify his validation. If columns only look back within the day, then days are nearly independent, and splitting by day is safe. He also treated `feature_64` as a clock and built a before-or-after-lunch flag from it. He reports better validation scores but gives no figure.
- Erik, on the other hand, [rebuilt a separate history for each stock](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/the-moomins-my-perhaps-over-complicated-lstm-solut) from features 41 to 43 and trained a sequence model. He finished 2,267th. His own title calls it "perhaps over complicated".
- The winning writeup mentions none of this.

**Assessment.** Knowing what a column means does not make it predictive. Yudin's use is the one to copy: he turned a fact about how the data was made into a decision about how to test. The missing-data trick is also a practical tool. If a vendor says a field is a 5-minute average and it stays blank for 30 minutes after a halt, the documentation is wrong.

## Clue 8: a hidden day decides how you test

**What it is.** Rows from the same day share the same news. If one column secretly encodes the day and you split your data at random, the model can memorise what each day did. Your test score looks brilliant and means nothing.

**Where it happened.** In [Winton's 2015 contest](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016), `Feature_7` topped every ranking of useful columns. Participants argued over whether it was a date, a stock number or a mix of day and industry. Afterwards the host [settled it](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645): "Feature_7 is the key, as it is a date identifier." They then listed the clues that had been there all along:

1. It was one of only two columns with no missing values.
2. Any standard model ranked it as the most important column by far.
3. Its values in the training set never appeared in the test set.

![A column whose training codes never appear in the test set, and whose rows with the same code move in the same direction, beside an ordinary column with gaps and shared values](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-12.webp)

Those clues are easy to turn into an automatic check. The test table below has three columns: ordinary numbers with gaps, a real category, and a disguised day.

```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(4)

def make(days, rows=25):
    day = np.repeat(days, rows)
    n = len(day)
    market = dict(zip(days, rng.normal(0, 1, len(days))))
    return pd.DataFrame({
        "f1": np.where(rng.random(n) < 0.2, np.nan, rng.normal(size=n)),  # ordinary, with gaps
        "f2": rng.integers(0, 12, n).astype(float),                       # a real category
        "f3": (day * 7919) % 100_003.0,                                   # masked day
        "y": [market[d] for d in day] + rng.normal(0, 1, n),
    })

days = rng.permutation(400)
train, test = make(days[:160]), make(days[160:])

def together(df, col):
    """Share of the variance of y explained by sharing a code, corrected for chance."""
    g = df.dropna(subset=[col]).groupby(col)["y"]
    size, k, n = g.size(), g.ngroups, g.size().sum()
    between = (size * (g.mean() - df["y"].mean()) ** 2).sum() / (k - 1)
    within = ((size - 1) * g.var()).sum() / max(n - k, 1)
    return (between - within) / (between + (n / k - 1) * within)

print("column  missing  distinct  test rows seen in train  y moves together")
for c in ("f1", "f2", "f3"):
    share = test[c].dropna().isin(train[c].dropna()).mean()
    tie = together(train, c) if train[c].nunique() < len(train) / 5 else float("nan")
    print(f"{c:6s} {train[c].isna().mean():8.0%} {train[c].nunique():9d} {share:16.0%} {tie:22.2f}")
```

```console
column  missing  distinct  test rows seen in train  y moves together
f1          21%      3152               0%                    nan
f2           0%        12             100%                   0.00
f3           0%       160               0%                   0.52
```

Only `f3` has every sign: no gaps, repeated values, no overlap with the test set, and rows with the same code that move together. Half of the target's variation in this toy is shared by the day, and the last column recovers that, at 0.52. The ordinary column `f1` also has no overlap, but its values almost never repeat, so it cannot be a group.

**What it bought.** Humberto Brandão, 2nd, worked out in Excel that rows with the same code moved together. He used it to split his data correctly and to find the few days worth a guess. His [final entry](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) changed 74 predictions and left the rest at zero. Meanwhile innovaitor, 207th, [published a model](http://intelligenttradingtech.blogspot.com/) in which `Feature_7` was the top column on random splits, and whose advantage vanished on the test data.

The host also described a third reaction. Someone noticed clue 3, posted it, and concluded that the column should be thrown away. The clue was right and the conclusion was wrong. A column that is useless as an input can be essential as a way to split.

**Assessment.** If you keep one check from this post, keep this one. It is legal, it takes ten lines, and it prevents the most expensive mistake in the field. The [post on validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up) covers what to do once you have found the group.

## Clue 9: rebuild the label

**What it is.** The most neglected column is the one you are asked to predict. Try to recompute it yourself. If you can, you learn exactly what you are being scored on. If you *almost* can, the rows where you fail are the interesting ones.

![A label that looks like noise minute by minute, and the running total of the same numbers tracing a known price path](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-13.webp)

The simplest test is a running total. If the label is a price change, adding it up draws a price chart. That is how DRW's label was linked to Bitcoin.

**The best example: G-Research, 2021.** [This crypto contest](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions) published its formula: the coin's return over 15 minutes, minus the part explained by the whole market. Alex Fir's [reconstruction](https://www.kaggle.com/code/alexfir/recreating-target) and Gengdai Wang's [notebook](https://www.kaggle.com/code/gengdaiziwang/are-we-training-models-on-an-inaccurate-target) found rows where the published label did not follow that description.

The cause was one line of code. The market adjustment uses an average over 3,750 minutes. If a single minute is missing, the calculation fails and the code sets the adjustment to zero. So one lost minute turned the label into a different quantity, the plain return, for the next two and a half days.

Tom Forbes, 13th, [trained one model for each version](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f) of the label and switched between them when a coin's data went missing. He reported a gain of about 0.01 in his original test period, though it varied a lot elsewhere. His final score was 0.0187, so the effect was large. The team in 23rd [did the same](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/liyang-chen-calm-down-even-if-you-got-negative-sco). None of the top three writeups mentions it.

**The definition alone can be enough.** In Trading at the Close, the target was a stock's move minus the move of an index. So the weighted average of all targets must be close to zero, and any shared drift in your predictions is an error you can subtract. The winner, hyd, [did this](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) with index weights that were not in the data files, and does not say where they came from. The full ensemble improved from 5.8142 to 5.8117 in validation. That is small, but it takes two lines, and the top 20 teams were separated by only 0.046.

**When to give up.** The team in 7th place in Two Sigma's contest [tried to work out](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/e2-e2-public-lb-15-private-lb-8) how its target had been normalised. They decided it was a mixture of methods, too tangled to undo, and went back to modelling. They still finished seventh. Set a time limit on detective work. A few days is reasonable, a month is not.

**Assessment.** This is where I would spend the first day of any project, contest or not. Labels are built by code, and code has special cases for missing data, holidays and errors. Those special cases are learned by your model as if they were the market.

## What each clue bought

| Clue | Contest | Reported effect | Would you have it in real life? |
| --- | --- | --- | --- |
| Price from the tick | Optiver volatility | 0.20367 to 0.19734 (1st, ablation) | Yes, trivially, so no advantage |
| Stock names | Optiver close | No separate figure (15th) | Yes |
| Row order, for validation | Optiver volatility | 0.19734 to 0.19699 (1st, ablation) | Yes |
| Shuffle seed | DRW crypto | Public scores above 0.8 against about 0.1, banned | No |
| Similar windows, no price trick | Optiver volatility | 0.22492 to 0.20367 (1st, ablation) | Only neighbours from the past |
| Undoing a fading average | Two Sigma 2016 | Score of 0.26 for yesterday's target; no ablation for ranks | Yes, usually given |
| Window lengths as extra targets | Jane Street 2024 | About +0.001 (8th) | Yes |
| Column meanings | Jane Street 2020 | Better validation, no figure (39th) | Yes, you built the columns |
| Hidden day | Winton | Decides whether validation works at all | Yes |
| Two-version label | G-Research | About +0.01 in one test period (13th) | Yes, and you should fix it |

The effects come from the teams' own reports and use different metrics, so do not compare them down the column. What you can compare is the last column. Several clues only return what a professional would have from the start. The ones that remain valuable are about how the data was *made*.

## What did not work

- **Naming stocks to rebuild their histories.** Erik's per-stock sequences finished 2,267th in Jane Street 2020.
- **Using neighbours where time was already in order.** Ubiquant's borrowed features gave a good public score and no visible final result.
- **Throwing out the strange column.** In Winton, dropping `Feature_7` meant losing the only reliable way to split the data.
- **Cutting out unusual periods.** Once nyanp knew the calendar, they tried removing events such as the early 2020 crash from training. It did not help.
- **Reducing the price table to a few summary numbers.** nyanp lists dimensionality-reduction features among the things that failed. The compressed line was good for sorting and bad as an input.
- **Guarding against drift that neighbours already handle.** nyanp converted drifting columns to ranks. The later test showed 0.19699 with and 0.19708 without, almost no difference.
- **Racing to decode a leak the host will close.** DRW replaced its data and deleted earlier submissions. Whatever had been built on the old order was worthless.

## How to hide data properly

If you ever publish a dataset, this post reads as a list of mistakes to avoid.

1. **Round after rescaling, to a grid of your own.** Dividing prices keeps the tick. Snapping the result to a fixed grid coarser than the tick, or adding noise of about one tick, hides it. The cost is real: very short-term volatility depends on those small moves.
2. **Never use a fixed seed as a lock.** Any seed that a person would type can be found in minutes.
3. **Do not hand out the test set.** Serve it one moment at a time. Kaggle's time-series interface does this, and it prevents clues 3, 4 and 5 from reaching the future.
4. **Score on data that does not exist yet.** This is the strongest defence. No detective can recover next month.
5. **If a column defines groups, say so.** In Winton, many teams tuned on leaking splits because the key column had no label.

Optiver knew all this. When the tick trick came out, their data scientist [answered](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/256725) that they had discussed tick size with Kaggle before launch and had decided against building a time-series interface. They preferred to spend the effort on teaching material. It was a fair choice, and it decided what kind of solution would win. Two years later, Trading at the Close was scored on future data through such an interface.

## What transfers to a real desk

![A scale from contest artefact to real-world habit, with the shuffle seed at one end and auditing the label at the other](/imgs/blogs/kaggle-market-reverse-engineering-anonymised-data-14.webp)

The tricks at the left end stay on Kaggle. A desk knows its prices, dates and names. And a neighbour from the future is not a feature. It is a bug.

The habits at the right end are ordinary good practice, and they are rarer than they should be:

- **Rebuild the label from raw data**, and study every row where you cannot.
- **Plot each column against its own past.** The shape shows the kind of average and its length.
- **Look at the gaps before the values.** They reveal look-back windows, halts and broken feeds.
- **Search for hidden groups** before you choose a validation split.
- **Test a theory on evidence you did not use to form it.** Payne had the tags, nyanp had public prices, and simple division would have caught the 443 days.

### Where to start with a new masked dataset

I would take the steps in this order. It runs from cheap to expensive, and from useful in any project to useful only in a contest.

1. Read the rules on outside data and on using test rows. That decides what you may do with whatever you find.
2. Run the group check from clue 8 on every column, and fix your validation.
3. Recompute the label. Add it up and look at the curve.
4. Plot missing values by time of day, and each column's similarity to its own past.
5. Look for grids: sort the distinct values of a column and check whether the gaps are multiples of one number.
6. Try neighbour features, restricted to the past if you have an order.
7. Only then consider names, dates and shuffles. Stop when the time limit you set has passed.

Most of the lasting value is in the first four steps. The famous part, the tick and the t-SNE, is step seven.

## References

Ranks are final private ranks. Scores and gains are the teams' own reports, and the toy results are from the code in this post.

**Forum threads and host statements**

- [Winton host on Feature_7](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18645)
- [Optiver volatility: the deleted tick-size thread](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/256725)
- [Optiver volatility: solutions without leak](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/276804)
- [Optiver volatility: ablation of the winning solution](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/302626)
- [Optiver volatility: comments on the winning solution](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/274970)
- [Optiver volatility: from 1st public to 154th private](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/279170)
- [Two Sigma: quality of the recovered target](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29464)
- [Ubiquant: neighbour features](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320725)
- [Jane Street 2024: reverse engineering the responders](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555562)
- [DRW: is the label Bitcoin?](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/580239)
- [DRW: breakaway scores](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/584032)
- [DRW: the order of the test rows](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588610)
- [DRW: rules on future peeking](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588839)
- [DRW: the data replacement](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/589052)

**Team writeups**

| Contest | Rank | Team | Writeup |
| --- | --- | --- | --- |
| Winton | 2nd | Humberto Brandão | [thread](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Winton | 207th | innovaitor | [blog](http://intelligenttradingtech.blogspot.com/) |
| Two Sigma 2016 | 7th | E2 | [writeup](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/e2-e2-public-lb-15-private-lb-8) |
| Jane Street 2020 | 39th | Dmitry Yudin | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) |
| Jane Street 2020 | 2,267th | Erik | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/the-moomins-my-perhaps-over-complicated-lstm-solut) |
| Optiver volatility | 1st | nyanp | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors) |
| Optiver volatility | 4th | PKSHA | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/pksha-life-is-volatile-tentative-3rd-place-solutio) |
| Optiver volatility | 7th | Michael Poluektov | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/michael-poluektov-7th-place-main-ideas) |
| Optiver volatility | 18th | H2O Trader | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/h2o-trader-public-12-place-short-solution) |
| G-Research | 13th | Tom Forbes | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f) |
| G-Research | 23rd | liyang.chen | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/liyang-chen-calm-down-even-if-you-got-negative-sco) |
| Optiver close | 1st | hyd | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) |
| Optiver close | 15th | O Yuksel | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/o-yuksel-15th-place-solution) |
| Jane Street 2024 | 8th | Evgeniia Grigoreva | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) |

**Notebooks**

- [Stas Sl: recovering time_id order](https://www.kaggle.com/stassl/recovering-time-id-order?scriptVersionId=71499310)
- [lognorm: de-anonymizing stock_id](https://www.kaggle.com/code/lognorm/de-anonymizing-stock-id)
- [cc05: physical meanings of technical_20 and 30](https://www.kaggle.com/code/chenjx1005/physical-meanings-of-technical-20-30)
- [Gregory Calvez: time aggregation tags](https://www.kaggle.com/gregorycalvez/de-anonymization-time-aggregation-tags)
- [Gregory Calvez: price, quantity and stocks](https://www.kaggle.com/gregorycalvez/de-anonymization-price-quantity-stocks)
- [Alex Fir: recreating the G-Research target](https://www.kaggle.com/code/alexfir/recreating-target)
- [Gengdai Wang: an inaccurate target](https://www.kaggle.com/code/gengdaiziwang/are-we-training-models-on-an-inaccurate-target)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up)
- [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase)
- [Early market competitions, 2011 to 2016](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016)
- [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions)
- [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Jane Street Real-Time Forecasting](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [DRW Crypto Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions)
