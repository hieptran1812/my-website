---
title: "From forecast to position: the decision layer in Kaggle's market competitions"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A forecast says what you expect. A position says how much you hold. This post works through the step between them, as Kaggle teams built it: when to refuse a trade, how to size a bet, how volatility changes the answer, how to build a balanced book, when to trade less, and why a tuned rule rarely survives. With worked numbers and runnable toys."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "position-sizing", "volatility-targeting", "portfolio-construction", "decision-making", "sharpe-ratio", "quantitative-finance"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 31
---

> **TL;DR.** A model gives you a forecast. A market pays you for a position. The rule in between is the decision layer, and in several Kaggle contests it moved the score as much as the model did. Teams built it from six parts: refuse weak trades, choose the shape that turns a forecast into a size, adjust for risk, balance the whole book, slow down trading, or let the network output the position itself. **The most useful parts were short and had a reason behind them**: Hull's 4th place put volatility targeting above almost any change to his signal, and Optiver's closing-auction winner gained from a two-line subtraction. **The most dangerous part is tuning.** One Hull entrant measured a tuned rule at +0.53 over the index on the data used for tuning and −0.05 on the next block. In my toy, the best of 95 rules went from +0.94 to −0.10.

Your model says the S&P 500 will rise 0.3% tomorrow. You may hold anything from 0 (all cash) to 2 (twice your money in the index). How much do you hold?

Five entrants in [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions) published rules that answer this question.

![Five published rules turn the same three forecasts into very different positions, from 0.49 to 2.0 on a forecast of plus 0.3 percent](/imgs/blogs/kaggle-market-from-forecast-to-position-1.webp)

The answers are 2.00, 1.91, 1.50, 1.45 and 0.49. Now look at the middle bars, where the model has no opinion at all. One rule still holds 1.11 and another holds nothing. These people could have had the *same model* and still finished hundreds of places apart.

That gap is the subject of this post. We will call it the **decision layer**: everything that happens after the forecast and before the order. It is usually ten lines of code. It gets far less attention than the model, and it decides whether a good forecast becomes a good result.

If the contests are new to you, start with [how the market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work). Team scores below are as reported in each writeup or on the final board. Simulations are mine and say so.

## What each contest lets you decide

Before designing a rule, find out what kind of answer the contest takes and what its score ignores.

| Contest | Your answer | What the score is | What it ignores |
| --- | --- | --- | --- |
| [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) | Trade or pass, per row | Capped yearly Sharpe times total profit | Nothing: both count and size of wins matter |
| [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions) | A bet from −1 to +1, per stock | Mean over deviation of daily profit | The overall size of your bets |
| [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) | A full ranking of about 2,000 stocks | Mean over deviation of a long-short spread | Everything outside the top and bottom 200 |
| [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions) | One position from 0 to 2, per day | Sharpe with two penalties | Constant scaling, until a penalty starts |
| [Mitsui](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions) | A ranking of 424 targets | Mean over deviation of daily rank correlation | The size of every forecast |
| [Two Sigma 2016](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions) | A return forecast | A signed root of R² | Nothing: size matters |
| [Optiver Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) | A return forecast | Mean absolute error | Nothing: size matters |

A **Sharpe ratio** is average profit divided by how much profit wobbles. It appears in five of these seven rows in some form. That has one big consequence: *a decision that lowers profit can still raise the score*, if it lowers the wobble by more.

The last two rows score a forecast, not a bet. They still belong here, because teams won points there with a step *after* the model. As we will see, that step sometimes has to point in the opposite direction.

### The layer in one worked example

Here is the whole idea on five stocks.

![Five stocks pass through five steps: forecast, divide by volatility, refuse weak ones, centre, scale. Only two end up with a position](/imgs/blogs/kaggle-market-from-forecast-to-position-2.webp)

Follow stock A. Its forecast of +0.40% is the largest of the five. But A swings by 4% on a normal day, so per unit of risk it scores only 0.10, the same as calm little C. Then we subtract the average of the names we kept, which is also 0.10, and A ends at zero.

B has a smaller forecast (+0.30%) and swings by 1%. It scores 0.30 and becomes the only purchase. E becomes the only short sale, meaning a bet that it falls. D was too weak to bother with.

**The stock you were most excited about got no money.** Each step had a reason. The rest of the post takes the steps one at a time.

## Technique 1: refuse the trade

**What.** Set a bar. If the forecast does not clear it, do nothing. This is the entire decision in Jane Street 2020, where a model outputs the probability that a trade makes money and you answer 1 or 0.

**Why passing has value.** A trade you barely believe in adds a little expected profit and a full helping of noise. Jane Street's score is

$$
t = \frac{\sum p_i}{\sqrt{\sum p_i^2}}\sqrt{\frac{250}{n}}, \qquad u = \min(\max(t,0),6)\cdot \sum p_i
$$

where $p_i$ is the profit of day $i$ over $n$ days. Noise sits in the denominator, so it costs you.

### How much edge does a trade need?

We can answer this exactly. Suppose your days earn $\bar p$ on average and swing by $\sigma$. A new trade has weight $w$. Per unit of weight it has expected return $\mu$ and its own independent noise $s$. Adding it raises $u$ only if

$$
\mu > \frac{w s^2 \bar p}{2\bar p^2 + 4\sigma^2}
$$

This follows from asking when $P^2/\sqrt{Q}$ goes up, where $P$ is total profit and $Q$ is the sum of squared daily profits. I checked it numerically: at the bar the score does not move, just above it rises, just below it falls.

Take the numbers from the [Jane Street post](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions): $\bar p = 1$, $\sigma = 5$. The bottom of the fraction is ${2 + 100 = 102}$. A trade of weight 1 with noise 1 needs an edge of about 0.0098. A trade of weight 10 needs 0.098, ten times as much *per unit of weight*.

![The edge a trade needs rises in a straight line with its weight; two trades with the same edge get opposite answers](/imgs/blogs/kaggle-market-from-forecast-to-position-3.webp)

Three lessons are packed in that line.

1. **The bar is above zero.** Taking every trade with a positive forecast is slightly too eager.
2. **The bar rises with size.** A big trade must be better, not just as good.
3. **The bar vanishes at the cap.** Once $t$ passes 6, the score is six times profit. Then every trade with a positive expectation is worth taking.

### What teams did

**A slightly higher bar.** The [winning team](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/229623) found offline that a threshold between 0.51 and 0.52 gave more utility than 0.5, and used 0.51 in one of its two final entries.

**A plain 0.5, after heavy averaging.** Third place, [Martin BB](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-), averaged 75 outputs from 15 networks and traded above 0.5. Tenth place, [float](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/float-10th-place-solution-geometric-brownian-motio), predicted returns and traded when the mean forecast was positive. They also simulated price paths from their fitted distribution, and nothing beat that simple rule.

**A bar that rises with weight.** [Dmitry Yudin](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code), 39th, had 50 models casting 250 votes. He first asked for a 66% majority, which is 165 votes. Then he raised the required share for heavier rows, because the score punishes variance. He does not publish the curve.

### A toy to compare them

This market has 200 offers a day for 120 days. The top 3% of rows hold about a third of the total weight, which matches what [Paul Fornia](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/paul-fornia-24th-place-solution-couple-more-tricks) (23rd) reported for the real data. The probabilities are honest: a 52% trade wins 52% of the time.

```python
import numpy as np
from math import erf
rng = np.random.default_rng(0)
WINDOWS, DAYS, N = 400, 120, 200           # live windows, days, offers per day
Phi = np.vectorize(lambda x: 0.5 * (1 + erf(x / 2**0.5)))

def utility(p):                            # Jane Street 2020 metric, p = daily profit
    t = p.sum(-1) / np.sqrt((p**2).sum(-1)) * np.sqrt(250 / p.shape[-1])
    return t, np.clip(t, 0, 6) * p.sum(-1)

z = rng.standard_normal((WINDOWS, DAYS, N))             # the model's signal
w = rng.lognormal(0, 1.5, z.shape)                      # top 3% of rows hold a third of the weight
shock = 0.10 * rng.standard_normal((WINDOWS, DAYS, 1))  # all offers share a daily shock
noise = shock + rng.standard_normal(z.shape)
for skill in (0.04, 0.08):
    resp, prob = skill * z + noise, Phi(skill * z)      # prob is a calibrated chance of profit
    rules = {f"prob > {c:.2f}": prob > c for c in (0.49, 0.50, 0.51, 0.52)}
    rules["bar rises with weight"] = prob > 0.50 + 0.0005 * w
    print(f"skill {skill}")
    for name, take in rules.items():
        p = (w * resp * take).sum(-1)
        t, u = utility(p)
        print(f"  {name:22s} trades {take.mean():4.0%}  profit {p.sum(-1).mean():5.0f}  t {t.mean():4.2f}  median utility {np.median(u):6.0f}")
```

```console
skill 0.04
  prob > 0.49            trades  73%  profit  1040  t 1.15  median utility   1171
  prob > 0.50            trades  50%  profit  1268  t 1.75  median utility   2236
  prob > 0.51            trades  27%  profit  1015  t 2.00  median utility   2131
  prob > 0.52            trades  10%  profit   575  t 1.90  median utility   1177
  bar rises with weight  trades  47%  profit   979  t 2.80  median utility   2760
skill 0.08
  prob > 0.49            trades  62%  profit  2349  t 2.79  median utility   7101
  prob > 0.50            trades  50%  profit  2448  t 3.30  median utility   8315
  prob > 0.51            trades  38%  profit  2324  t 3.63  median utility   8845
  prob > 0.52            trades  27%  profit  1985  t 3.78  median utility   7802
  bar rises with weight  trades  48%  profit  2132  t 4.62  median utility  10230
```

![Median utility for five acceptance rules at two skill levels: the bar that rises with weight is highest in both](/imgs/blogs/kaggle-market-from-forecast-to-position-4.webp)

**Read the profit column first.** The bar at 0.50 always earns the most money. No other rule beats it. Now read $t$: every stricter bar shown improves it.

**The best flat bar depends on skill.** The weak model does best at 0.50 and the stronger one at 0.51. A bar of 0.52 is too strict for both. The curve is flat near the top, which is why a gain found offline between 0.50 and 0.51 deserves little trust.

**The weight-aware bar wins both times,** by 23% and 16% over the best flat bar. It gives up 13% to 23% of the profit relative to 0.50 and removes far more of the noise. It asks for almost nothing extra on small rows. At weight 20 it asks for 51%.

One warning about the measurement. I report the *median* window. With the weaker model, the *average* utility favours the plain 0.50 bar (3,748 against 3,366). The score grows roughly with profit squared, so a few lucky windows pull the average up, and a noisier rule has more of them. If you want the most likely result, reduce noise. If you want the best shot at a prize, noise helps you. Those are different goals, and a contest rewards the second.

**Assessment.** Refusing is cheap, and the direction is right. A flat 0.51 is a fragile constant tuned on one period. The rising bar is the better idea, because it comes from the formula and not from a search. Nobody published an ablation, so we do not know what any of these bought on the real board.

**When it fails.** A probability bar needs *calibrated* probabilities, where 52% means 52%. Boosted trees and networks with label smoothing often are not calibrated. If yours huddle between 0.49 and 0.51, a bar at 0.52 refuses everything. Check the share of trades taken before you check the score.

## Technique 2: choose the shape of the map

When the answer is a size and not a yes or no, you need a curve from forecast to position. Every such curve makes three choices:

- **Where does a forecast of zero land?** In cash, or in the market?
- **How steep is it?** How fast does conviction become size?
- **Where does it stop?** What is the largest bet you will ever make?

### Where zero lands

This is the choice people forget. In Hull, the score divides by a penalty when you earn less than the index. A rule that starts at 0 sits in cash whenever the model shrugs, and falls behind in every rally.

[Rank 27](https://github.com/surrround/Kaggle-Hull-Tactical-Market-Prediction) (score 2.891) started at 1.11, slightly more than the index. [Rank 163](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/163th-place-solution-sharpe-ratio-2-16) (2.156) and [rank 364](https://github.com/Qamar-usman-ai/hull-tactical-asset-allocation-lgbm) (1.704) started at 1. At the other end, [rank 2,379](https://github.com/DenisSerbin/Hull-Tactical-Market-Prediction) (0.483) started at 0.25 with a gentle slope, so that even a confident forecast of +0.3% held only 0.49. It owned about a quarter of a rising market.

It is not a law, though. Ranks 4, 7 and [39](https://github.com/Eabo-X/Hull-Tactical-Market-Prediction-Silver-Medal) (2.798) started from zero and did very well.

### How steep, and how rounded

**Coarse is safe.** [Rank 61](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/single-model-simple-decision-61st-place-silver) (2.565) held 0 or 1, never anything else. He tried the full 0 to 2 range and it scored lower. His forecast may know the direction and know nothing about the size. Rounding throws away the part that is probably noise. [Rank 366](https://github.com/datahubber/hull-tactical-market-timing) (1.699) held 1.2 unless the chance of a rise fell below 0.49, then 0.

**Curved is a compromise.** Rank 163 used $\tanh(3x/0.006) + 1$, an S-shape. Small forecasts move the position almost in proportion. Extreme ones flatten out, so one wild forecast cannot dominate.

**Changing the shape can help even when scale cannot.** In Two Sigma News, doubling every bet changes nothing. Yet [Trainer Brock](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77167), 235th, gained about 0.05 by stretching his probabilities with $\tanh(7(p-\bar p)) + \bar p$, where $\bar p$ is the average that day. Plain ranks gave him the same gain. What both do is flatten the hump: the few most extreme forecasts stop owning the book. In the same thread, [24th place](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77167) went the other way, adjusting probabilities by a momentum score with a power of 3. [markmipt](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77167), 545th, said ranking "helped a lot".

### Seven rules on the same market

I simulated 20,000 half-years with the real Hull formula. The forecasts always *look* the same, with a typical size of 0.1%. Only their quality changes. A skill of 0.05 means a correlation of 0.05 with the next day's return, which is already good for a daily index forecast.

```python
import numpy as np
rng = np.random.default_rng(1)
Y, DAYS, WORLDS = 252, 126, 20000
def score(pos, r):                        # Hull metric, r = market return above cash
    s = pos * r
    sm, mm = np.expm1(np.log1p(s).mean(1)), np.expm1(np.log1p(r).mean(1))
    sd = s.std(1, ddof=1) + 1e-12
    vol = 1 + np.maximum(0, sd / r.std(1, ddof=1) - 1.2)
    lag = 1 + np.maximum(0, (mm - sm) * 100 * Y) ** 2 / 100
    return sm / sd * Y**0.5 / (vol * lag)

maps = {
    "hold 1":                 lambda f: np.ones_like(f),
    "0 or 1":                 lambda f: (f > 0) * 1.0,
    "0 or 2":                 lambda f: (f > 0) * 2.0,
    "clip(500 f)":            lambda f: np.clip(500 * f, 0, 2),
    "clip(1 + 150 f)":        lambda f: np.clip(1 + 150 * f, 0, 2),
    "clip(1.11 + 400 f)":     lambda f: np.clip(1.11 + 400 * f, 0, 2),
    "tanh(3 f / 0.006) + 1":  lambda f: np.tanh(3 * np.clip(f, -.006, .006) / .006) + 1,
}
noise = rng.standard_normal((WORLDS, DAYS))
z = rng.standard_normal((WORLDS, DAYS))
f = 0.001 * z                             # forecasts have a typical size of 0.1%
print(f"{'position rule':24s}" + "".join(f"  IC={ic:4.2f}" for ic in (0, .05, .10)) + "   IC=.05: up   down markets")
for name, m in maps.items():
    row = []
    for ic in (0, .05, .10):
        r = 0.08 / Y + 0.01 * (ic * z + np.sqrt(1 - ic**2) * noise)
        sc = score(m(f), r); row.append(sc.mean())
        if ic == .05: up = r.sum(1) > 0; u, d = sc[up].mean(), sc[~up].mean()
    print(f"{name:24s}" + "".join(f"  {x:7.2f}" for x in row) + f"   {u:10.2f} {d:9.2f}")
```

```console
position rule             IC=0.00  IC=0.05  IC=0.10   IC=.05: up   down markets
hold 1                       0.44     0.44     0.44         1.26     -1.04
0 or 1                       0.21     0.59     1.03         1.04     -0.22
0 or 2                       0.42     0.68     1.00         1.07     -0.02
clip(500 f)                  0.04     0.44     0.90         0.70     -0.02
clip(1 + 150 f)              0.43     0.55     0.66         1.35     -0.89
clip(1.11 + 400 f)           0.48     0.69     0.92         1.40     -0.58
tanh(3 f / 0.006) + 1        0.44     0.70     0.99         1.40     -0.56
```

![Heatmap of seven position rules by skill and by market direction: tilts around the index win in rising markets, cash-based rules in falling ones](/imgs/blogs/kaggle-market-from-forecast-to-position-5.webp)

**With no skill, steepness from zero is a disaster.** `clip(500 f)` scores 0.04 against 0.44 for simply holding the index. It is in cash about half the time and lags. Tilting around 1 costs almost nothing when the model is useless.

**With modest skill, three very different rules tie.** The steep tilt around 1.11, the S-curve and the 0-or-2 rule all land between 0.68 and 0.70.

**The market's direction matters more than the rule.** In rising half-years, the tilts score about 1.4 and the cash-based rules 0.7 to 1.07. In falling ones, the order flips. The live Hull window ended up. A different spring would have reordered the table, whatever the quality of the models.

The two-state 0-or-1 rule deserves a comment. It is worse than the index with no skill, and best of all at skill 0.10. With real skill, stepping out of the market removes risk without removing much return. The entrant's reasoning holds, but only if the model works.

**Assessment.** For a weak model, start at the do-nothing position and tilt. That puts a floor under the result. Then cap the size. Everything else is taste, and the data will not settle it: in rank 7's [own audit](https://github.com/QuasarHeart/Hull_Tactical_solution), any multiplier from 100 to 800 scored between 2.16 and 2.50, while flipping the forecast's sign sent the score from 2.192 to 0.055. **The sign carried the information. The slope did not.**

**When it fails.** "Start at the market" is right when you are judged against the market. In a long-short book, where you hold both winners and losers, the neutral point is zero.

## Technique 3: adjust for risk

**What.** Make the size depend on how wild things are. A 1% position in a stock that moves 5% a day is a bigger bet than a 1% position in one that moves 1%.

### Forecasts and positions scale in opposite directions

This is the most confusing point in the whole layer, so let us take it slowly.

Say your signal has strength $z$ and your skill is $IC$ (the correlation with outcomes). With volatility $\sigma$, the best forecast of the return is

$$
f = IC \cdot z \cdot \sigma
$$

It **grows** with volatility. If everything moves twice as much, the move you expect is twice as large too. The classic best position, though, is forecast divided by variance:

$$
\text{position} \propto \frac{f}{\sigma^2} = \frac{IC \cdot z}{\sigma}
$$

It **shrinks** with volatility. Put numbers in, with $IC = 0.05$ and $z = 1$. At a volatility of 1% the forecast is 0.05% and the raw position is 5. At 2% the forecast doubles to 0.10% and the position halves to 2.5.

![Three boats in calm, normal and stormy seas: the forecast flag grows from 0.33 to 3.03 while the crates on deck drop from 2 to 0.5](/imgs/blogs/kaggle-market-from-forecast-to-position-13.webp)

Both rules come from real solutions, and both are right. It depends on what is being scored.

**When the score wants a forecast, turn up with volatility.** Two Sigma's 2016 contest scored something like R², which punishes predictions of the wrong size. [Team Rocket](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/the-team-rocket-4-public-13-private-solution), 12th, multiplied every forecast by $(v_t/\bar v)^{1.6}$, where $v_t$ is today's volatility and $\bar v$ its usual level. At half the usual volatility, forecasts shrink to 33%. At double, they grow to 303%. An exponent of 1 would simply keep pace. Choosing 1.6 is an extra bet that wild days are also easier to predict.

[Willie Liao](https://www.kaggle.com/code/willieliao/et1-ridge3-med-adj), 18th, did it with one readable constant. At each step he rescaled the forecasts so that the typical one equals 2.2% of the last typical move. The model picks direction and relative strength. The market picks the volume.

**When the score wants a position, turn down with volatility.** [YannFb](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te), 4th in Hull, computed

$$
\text{position}_t = \text{clip}\left(\frac{\sigma_{\text{target}}}{\hat\sigma_t} w_t, 0, 2\right)
$$

where $w_t$ is the raw position and $\hat\sigma_t$ the estimated volatility of his strategy. He used no machine learning at all, only a rule that buys after sharp falls. He says this overlay did more for his final score than almost any change to the signal.

Look closely at *why* it worked, because the usual explanation is wrong here. In his backtest the overlay did not improve the Sharpe ratio. It went from 0.68 to 0.66. What it did was raise a timid strategy's return from 5.2% to 9.4% a year, past the index at 6.3%, and so remove the penalty for lagging. His strategy was in cash on most days. The overlay was a *leverage dial*, not a shock absorber.

### Across many stocks

With hundreds of names, dividing by volatility has a cleaner job: stop the wild ones from owning the book.

- **Set the wildest to zero.** [Stephen Smith](https://smist08.wordpress.com/2019/08/16/playing-the-kaggle-two-sigma-challenge-2018-2019/), 143rd in Two Sigma News, simply dropped the most volatile stocks. [ReLU Systems](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77019), first on the practice board and 379th live, zeroed bets on stocks too volatile for their trend.
- **Divide.** JonnydosSantos (24th in News) adjusted each bet for the stock's past volatility and reported a better score. [Ivan Klenovskiy](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77093) tried five versions of the same idea.
- **Let the loss learn it.** Second place trained on a Sharpe-shaped loss, which teaches a network to bet less where outcomes are wild.

Would this have helped in JPX? There you submit a ranking, and the score is the average daily spread over its deviation. The usual approach is to rank by expected return, which sounds obviously right. The toy gives each stock its own volatility and uses the *true* expected return, so there is no modelling error to blame.

```python
import numpy as np
rng = np.random.default_rng(2)
N, DAYS, WORLDS, IC = 2000, 250, 20, 0.03
W = np.linspace(2, 1, 200)
def spread(rank_value, ret):              # JPX metric: buy the top 200, short the bottom 200
    o = np.argsort(-rank_value)
    return ((ret[o[:200]] - ret[o[::-1][:200]]) * W).sum() / W.mean()
out = {}
for _ in range(WORLDS):
    vol = rng.lognormal(np.log(0.02), 0.5, N)          # each stock has its own volatility
    beta = vol / vol.mean()                            # wild stocks also move more with the market
    days = {k: [] for k in ("forecast", "forecast / vol", "forecast / vol^2")}
    for _ in range(DAYS):
        z = rng.standard_normal(N)
        ret = vol * (IC * z + rng.standard_normal(N)) + beta * 0.01 * rng.standard_normal()
        f = IC * z * vol                               # the correct expected return
        for k, v in zip(days, (f, f / vol, f / vol**2)): days[k].append(spread(v, ret))
    for k, d in days.items(): out.setdefault(k, []).append((np.mean(d), np.std(d), np.mean(d) / np.std(d)))
for k, v in out.items():
    m, s, sh = np.mean(v, 0); print(f"rank by {k:16s}  mean spread {m:.3f}   sd {s:.3f}   score {sh:.3f}")
```

```console
rank by forecast          mean spread 0.575   sd 0.796   score 0.724
rank by forecast / vol    mean spread 0.494   sd 0.530   score 0.934
rank by forecast / vol^2  mean spread 0.282   sd 0.292   score 0.971
```

![Three pendulums: ranking by forecast has the biggest ball and widest swing but scores 0.724, while dividing by volatility scores 0.934 and by volatility squared 0.971](/imgs/blogs/kaggle-market-from-forecast-to-position-14.webp)

Ranking by the perfect forecast makes the most money and gets the worst score. Dividing by volatility gives up 14% of the profit and a third of the swing, and the score rises from 0.724 to 0.934. The reason is simple. The largest forecasts belong to the wildest stocks, so a ranking by forecast fills both ends of the list with them. Dividing once more adds only a little, and gives up another 43% of the profit.

The scores are far above real ones, because the toy's signal is steady and the daily costs are zero. Only the order of the rows is meaningful.

**Assessment.** This is the closest thing to a consensus in all the contests that score a bet, and the one I would build first. It is one division, it has a clear reason, and it does not depend on tuning. Use a long, slow volatility estimate. YannFb updated his only now and then, so one wild week could not swing the leverage. Always cap the result: his raw scale factor spiked to about 17 when the signal had been quiet for months.

**When it fails.** If all your assets have similar volatility, there is nothing to correct. If the score is R² or absolute error, dividing by volatility is *backwards*. And with one asset, it is a bet that calm periods pay better per unit of risk, which is an opinion about markets and not arithmetic.

## Technique 4: balance the book

So far each bet stood alone. A book has properties that no single bet has.

### Take out the shared bias

**What.** Subtract a common value from every forecast at each moment.

**Why.** Many targets are *relative*. In Optiver's closing auction, each stock's move was measured against an index. If the model says "everything rises", that part cannot be right, because the target has already removed it.

[hyd](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution), the winner, subtracted the mean weighted by each stock's share of the index:

```python
w = test_df["stock_id"].map(stock_weights)
test_df["target"] -= (test_df["target"] * w).sum() / w.sum()
```

![Four forecasts slide left by the same three basis points until their weighted sum is zero; their order and gaps stay the same](/imgs/blogs/kaggle-market-from-forecast-to-position-8.webp)

In the drawing, forecasts of +5, +3, +1 and −1 have weights 40%, 30%, 20% and 10%. The weighted mean is ${2.0 + 0.9 + 0.2 - 0.1 = 3.0}$. After the subtraction they are +2, 0, −2 and −4, and the weighted sum is zero. Two of the four forecasts changed sign or vanished.

On validation the full blend improved from 5.8142 to 5.8117 in absolute error, and CatBoost from 5.8287 to 5.8240. [14th place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/clash-royale-14th-place-solution-for-the-optiver-t) measured −0.005 for the same idea and found plain centring worse than the weighted version. A transformer that saw all stocks at once gained nothing, because it had already learned this.

In JPX, fifth place did the same thing one step earlier: he [predicted returns minus the day's market average](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/5th). A long-short book earns nothing from a move that lifts everyone, so there is no reason to forecast it. In News, markmipt subtracted sector averages, which helped "a little". JonnydosSantos tested ranking within sectors in News and found it worse than his momentum adjustment. So balance against what the target removes, and be sceptical about going further.

**Assessment.** Free, tiny and reliable, provided the target really is relative. It is useless if the score is a rank or a daily spread, since subtracting one number from everyone changes no order.

### Similar bets are one bet

Mitsui asked for a daily ranking of 424 targets, many of them price spreads that share a metal. [miguel perez](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668589), 10th, concluded that daily prediction was close to hopeless and asked for the best *single* ranking to submit every day. He treated each target as an asset and used the textbook answer:

$$
w = \Sigma^{-1}\mu
$$

Here $\mu$ is each target's average past rank and $\Sigma$ records how targets move together. In words: like what has done well, but do not count 70 copper spreads as 70 ideas. It scored 0.480. [89th place](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution) submitted the plain average rank and scored 0.388.

The catch is $\Sigma^{-1}$. A table of 424 by 424 numbers, estimated from under 2,000 days, is full of errors, and inverting it magnifies them. In the [Mitsui post's toy](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions) the raw version scored 0.173, *below* the simple average at 0.223. Pulling $\Sigma$ toward a plain diagonal, called shrinkage, lifted it to about 0.345.

YannFb looked at the same tool for Hull and declined it, because he had few signals and the estimation error would swamp the gain. He weighted each signal by one over its volatility. With volatilities of 5%, 10% and 15%, that gives 54.5%, 27.3% and 18.2%. In News, Klenovskiy got a decent local boost from a covariance method that could not finish within the time limit.

**Assessment.** Use it with many overlapping bets, and only with shrinkage. With a handful of signals, inverse volatility is nearly as good and cannot blow up.

### Override the model where you know better

[ddm](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/ddm-4th-place-solution), 4th in JPX, forced every stock with an expected dividend to the bottom of the ranking. The data dictionary says the field appears two business days before the ex-dividend date. That is the day a new buyer stops receiving the payment, so the price normally drops by about the dividend. The target covers exactly that day. Another participant had [reported](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/320836) a backtest going from a yearly Sharpe of 1.44 to 1.80 with this rule.

**Assessment.** The best kind of rule: no training, and a mechanism that anyone can check. It is also a trap for real money, since a short seller has to pay the dividend. The habit transfers. The profit does not.

## Technique 5: move slowly

**What.** Mix today's target position with yesterday's. Ranks 7, 39 and [100](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/100th-place-ensemble-prediction-naive-allocation) in Hull all used

$$
\text{position}_t = 0.75 \cdot \text{target}_t + 0.25 \cdot \text{position}_{t-1}
$$

![Step chart of three daily targets, 1, 2 and 0, and the smoothed positions 0.75, 1.69 and 0.42](/imgs/blogs/kaggle-market-from-forecast-to-position-9.webp)

Targets of 1, 2 and 0 become 0.75, 1.69 and 0.42. The raw version trades ${1 + 1 + 2 = 4}$ units. The smoothed one trades ${0.75 + 0.94 + 1.27}$, about 2.95. One bad forecast can no longer throw you fully out of the market.

**Why.** There are two separate reasons. Averaging over days cancels some of the *noise* in the forecast. That helps even when trading is free. And it cuts *turnover*, which matters only when trading costs money. None of the scores in this post charges for it.

Rank 7's audit put the first effect at 2.192 with smoothing against 2.014 without. This is one window, so treat it as a hint. To see both effects, I simulated a signal that fades slowly (95% survives each day) and is seen through daily noise.

```python
import numpy as np
rng = np.random.default_rng(3)
Y, DAYS, WORLDS = 252, 1260, 400          # 400 five-year runs
KEEP, IC = 0.95, 0.06                      # the true signal fades slowly
s = np.zeros((WORLDS, DAYS)); s[:, 0] = rng.standard_normal(WORLDS)
for t in range(1, DAYS):
    s[:, t] = KEEP * s[:, t - 1] + np.sqrt(1 - KEEP**2) * rng.standard_normal(WORLDS)
r = 0.08 / Y + 0.01 * (IC * s + np.sqrt(1 - IC**2) * rng.standard_normal(s.shape))
seen = (s + rng.standard_normal(s.shape)) / 2**0.5       # the model sees it through daily noise
target = np.clip(1 + seen, 0, 2)

def smooth(x, new):                        # new = weight on today's target
    p = np.empty_like(x); p[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]): p[:, t] = new * x[:, t] + (1 - new) * p[:, t - 1]
    return p
def band(x, width):                        # trade only when the gap is large
    p = np.empty_like(x); p[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]): p[:, t] = np.where(abs(x[:, t] - p[:, t - 1]) > width, x[:, t], p[:, t - 1])
    return p
def sharpe(p, bp):
    traded = np.abs(np.diff(p, axis=1, prepend=p[:, :1]))
    pnl = p * r - traded * bp / 1e4
    return (pnl.mean(1) / pnl.std(1)).mean() * Y**0.5, traded.mean()
print(f"{'rule':22s} traded/day   Sharpe at 0, 2, 5, 10 bp")
for name, p in {"hold 1": np.ones_like(target), "no smoothing": target, "75% new, 25% old": smooth(target, .75),
                "25% new, 75% old": smooth(target, .25), "10% new, 90% old": smooth(target, .10),
                "trade if gap > 0.75": band(target, .75)}.items():
    x = [sharpe(p, b) for b in (0, 2, 5, 10)]
    print(f"{name:22s} {x[0][1]:9.2f}   " + "  ".join(f"{a[0]:5.2f}" for a in x))
```

```console
rule                   traded/day   Sharpe at 0, 2, 5, 10 bp
hold 1                      0.00    0.51   0.51   0.51   0.51
no smoothing                0.58    0.79   0.64   0.41   0.04
75% new, 25% old            0.40    0.81   0.70   0.54   0.27
25% new, 75% old            0.12    0.81   0.77   0.72   0.63
10% new, 90% old            0.05    0.75   0.74   0.71   0.68
trade if gap > 0.75         0.38    0.76   0.66   0.51   0.26
```

![Yearly Sharpe against trading cost for five rules: the unsmoothed rule falls from 0.79 to 0.04 while slow rules barely move](/imgs/blogs/kaggle-market-from-forecast-to-position-10.webp)

A basis point (bp) is one hundredth of a percent.

**At zero cost, smoothing barely matters:** 0.79 against 0.81. A contest cannot teach you to care about it.

**At 5 bp, it is everything.** The raw rule falls to 0.41, below the 0.51 of holding the index. The slow rule keeps 0.72. The *signal is identical*. Notice too that the popular 75/25 mix is a timid choice. At 10 bp it falls well below holding the index. Moving only a quarter of the way each day trades less than a third as much and loses nothing at zero cost.

**A no-trade band is the common alternative.** It leaves the position alone until the gap is large. In this toy it was no better than light smoothing, because it still jumps the whole way when it moves.

**Assessment.** Copy the idea, not the constant. The right speed depends on how fast your signal fades and what a trade costs. A signal that dies overnight cannot be slowed down: you would be trading yesterday's news. The [playbook post](/blog/machine-learning/learn-from-kaggle/kaggle-market-prediction-playbook) turns that into a break-even cost.

## Technique 6: learn the position directly

If the forecast is only a step on the way, why not train on the position?

**A Sharpe loss.** [U Technology](https://github.com/wonabru/kaggle-two-sigma-winner), 2nd in News, trained a small network whose output *is* the bet, on a loss that rewards total profit over its spread. Their network learned the sizing of Technique 3 by itself. The [metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses) post covers it in detail, including why each batch should hold whole days.

**The position as the target.** [Andrey Chankin](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043) labelled each past Hull day with its *ideal position*, 0 for bad days and 2 for good ones, and trained CatBoost on that. His best 10% and worst 10% of days became 4 and −2, to spread the predictions out. He finished 2,071st.

**A position head.** [Dan Harris](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/690084), 47th with 2.724, trained a network with a forecast, a confidence interval and an allocation. The last used a Sharpe loss. He reported about 8 on held-out data. Live, it was 2.7, which was still the best described neural entry.

**An optimiser on top.** [GEB](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/664108), 435th with 1.620, forecast a whole distribution: mean, variance and several bad-case quantiles. A small optimiser then chose the position, with charges for risk, for the worst days and for turnover. It is the most complete decision layer in the set. With one asset and almost no signal it had little to work with, and finished mid-table.

**Assessment.** It comes down to sample size. In News, each day gives a Sharpe loss over a thousand bets to learn from. In Hull a day is one bet, and all of history is a few thousand examples. With hundreds of assets, learning the position is worth a try. With one, forecast first and choose the position with a rule of two or three parameters. There is a second cost: when a network outputs positions, you can no longer ask *why* it holds something.

## Two entries: a decision layer for the contest itself

Kaggle usually counts the better of two final entries. That makes the pair a decision too.

- **The mirror.** ddm submitted a ranking and its reverse. They scored +0.347 and −0.196. Only the first counted, and they said openly that the result was mostly luck.
- **The two moods.** Paul Fornia used thresholds of 0.49 and 0.51 depending on a feature that may mark long and short trades, and swapped them in his second entry. He called it "not deployable".
- **Bull and bear.** [Eighth place](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution) in [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) bent one entry towards falling markets and one towards rising ones.
- **Mirrored noise.** [James Day](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663022) submitted two random Hull strategies that mirror each other. In his backtest the chance of scoring above 2 rose from 4.9% to about 14%, with no forecast at all. He finished 1,808th.

**Assessment.** The arithmetic is sound and the [shake-up post](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up) works through it. None of it is skill, and none of it exists outside a contest. A fund that owns a strategy and its mirror owns nothing, minus fees. Its real lesson is about reading leaderboards: some of those scores were bought with a second ticket.

## The trap: tuning the layer

A decision layer has few parameters, so it feels safe to tune. It is not. The model learns from thousands of rows. The layer is judged on one number per period, and there are very few periods.

[Albert Wang](https://github.com/datahubber/hull-tactical-market-timing), 366th in Hull, measured it on real data. He tuned a position rule on one block of days and tested it on the next. On the tuning block it beat holding the index by 0.53. On the next, it lost by 0.05.

I repeated the experiment with a simulated model that has a little real skill (0.03). For each half-year, try many rules, keep the best, and use it for the next half-year. The code continues from the Hull toy above and reuses its `score` function.

```python
import numpy as np
from itertools import product
rng = np.random.default_rng(1)
WORLDS, IC = 3000, 0.03
def world():
    z = rng.standard_normal((WORLDS, DAYS))
    return 0.001 * z, 0.08 / Y + 0.01 * (IC * z + np.sqrt(1 - IC**2) * rng.standard_normal(z.shape))
grid = list(product((0, .25, .5, .75, 1, 1.2), (0, 50, 150, 300, 500, 800), (0, .0005, .001)))
def pos(f, base, slope, dead): return np.clip(base + slope * np.where(np.abs(f) > dead, f, 0), 0, 2)
(f1, r1), (f2, r2) = world(), world()
A = np.array([score(pos(f1, *g), r1) for g in grid]); B = np.array([score(pos(f2, *g), r2) for g in grid])
A[[i for i,g in enumerate(grid) if g[0]==0 and g[1]==0]] = -9   # all cash is not a strategy
best = A.argmax(0); k = np.arange(WORLDS); plain = grid.index((1, 150, 0))
h1, h2 = score(np.ones_like(f1), r1), score(np.ones_like(f2), r2)
print(len({(b, s, d if s else 0) for b, s, d in grid}) - 1, "different rules tried")
print(f"edge over holding 1, tuned rule:  same half-year {np.mean(A[best, k] - h1):+.2f}   next half-year {np.mean(B[best, k] - h2):+.2f}")
print(f"edge over holding 1, plain tilt:  same half-year {np.mean(A[plain] - h1):+.2f}   next half-year {np.mean(B[plain] - h2):+.2f}")
```

```console
95 different rules tried
edge over holding 1, tuned rule:  same half-year +0.94   next half-year -0.10
edge over holding 1, plain tilt:  same half-year +0.05   next half-year +0.05
```

![Edge over the index on the tuning period and the next one: plus 0.53 to minus 0.05 in the real audit, plus 0.94 to minus 0.10 in the simulation, and an untuned tilt that stays at plus 0.05](/imgs/blogs/kaggle-market-from-forecast-to-position-11.webp)

The best of 95 rules looks brilliant at +0.94 and then *loses* to doing nothing. The untuned tilt gains +0.05 both times. It is a small edge, but it is real, and you could have written the rule down before seeing any data.

Notice that the tuned rule did not just fall to zero. It fell below. The search does not pick a random rule. It picks the one most specialised to the last half-year: mostly cash if the market fell, close to twice the index if it rose.

This gives a way to sort everything in this post:

| Safe to include | Because | Needs strong evidence | Because |
| --- | --- | --- | --- |
| Start at the do-nothing position | Follows from the score | A threshold of 0.51 over 0.50 | Tuned on one period |
| Divide by volatility | Arithmetic of risk | An exponent of 1.6 over 1 | Tuned constant |
| Subtract the weighted mean | Follows from the target | Different slopes for calm and wild days | Rank 7 found no gain |
| Cap the size | Limits the damage | A dead zone for weak forecasts | Chankin's 1.07 to 1.67 came from the same folds |

If you must tune, tune something with a wide flat top, and pick the middle of it. If the best value is a sharp peak, you have found noise.

## Who used what

![Matrix of eight decision-layer techniques against fourteen teams from seven competitions](/imgs/blogs/kaggle-market-from-forecast-to-position-12.webp)

**Adjusting for risk is the widest row,** with seven of the fourteen teams across five contests. That is the strongest cross-contest agreement we have, though it is a sample of people who *wrote about* their decision layer.

**Only one team learned its positions** and placed high. Everyone else wrote a rule by hand.

**The row for smoothing is almost empty,** because nobody was charged for trading. On a real desk it would be the first row filled in.

Many strong solutions do not appear at all, because their contest scored a forecast and there was little to decide. [G-Research](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions), [DRW](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions) and Ubiquant scored a correlation, which ignores overall size. The same is mostly true of [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) and [Optiver's volatility contest](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions), where the forecast itself was the product. In the [Winton challenge](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016), the decision layer was nearly everything: [second place](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) sent zeros for all but 74 of 7.44 million predictions. It is Technique 1 in its purest form.

## What did not work

| What | Who | What happened |
| --- | --- | --- |
| Full 0 to 2 sizing | Hull, 61st | Scored below a plain 0 or 1 |
| A base position of 0.25 | Hull, 2,379th | Lagged the market, scored 0.483 |
| Setting weak forecasts to zero | Hull, 2,071st | 1.07 to 1.67 in one backtest, 0.925 live |
| 0 or 2 from the single most similar past week | [Hull, 2,318th](https://github.com/blair-cheng/hull-tactical-market-prediction) | Scored 0.588 |
| Quantile rules in a live loop | Hull, 163rd | Meaningless when the batch is one row |
| Sampling price paths before deciding | Jane Street, 10th | No better than the sign of the mean |
| Raising bets to the 7th power | News, 235th | Better validation, worse board |
| Long only, top fifth | [News, 132nd](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/102914#593843) | 3rd or 4th for much of the spring, then the May sell-off |
| Steering the *predicted* daily spread to 0.4 | [JPX, 10th](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/10th) | Placed well, but does not control the *actual* spread |
| Plain centring instead of weighted | Optiver Close, 14th | Worse than the weighted version |

The last-but-one row is a good exam question. Giulio Ravasio noticed that a steady daily spread earns a high Sharpe. True. So he drew 10,000 random rankings a day and chose one whose *predicted* spread was near 0.4. But holding your prediction constant does nothing to reality unless the prediction is accurate. Steadiness has to come from spreading risk, not from choosing what to forecast.

The quantile row is a bug worth remembering. "Buy when today's forecast is in the top 20%" is easy in a notebook, where all days sit in one table. The live API sends one day at a time, and one number is always its own top 20%. Keep a history of past forecasts, or use fixed cut-offs.

## A procedure you can copy

1. **Write down the do-nothing answer and its score.** All zeros, hold the index, or a random ranking. Everything is judged against it.
2. **Ask what the score ignores.** Overall size? A shared shift? The middle of the ranking? Do not spend time there.
3. **Is it scoring a forecast or a bet?** For a forecast, scale *with* volatility. For a bet, scale *against* it.
4. **Build the plainest layer:** do-nothing position plus a tilt, divided by slow volatility, with a cap.
5. **Add only rules you can explain without the data.** A target definition, a cost, a limit.
6. **Fix the constants before you look.** If you tune, tune on one period and report the next one.
7. **Attack it.** Flip the sign of the forecast. The score should collapse. Then change each constant by half. It should barely move. If the constants matter more than the sign, you built a layer that fits noise.
8. **Run it one row at a time,** exactly as the live loop will.

## What carries over to a real desk

**Transfers: the separation.** Desks keep the forecast and the position apart for good reasons. A forecast can be checked, reused and combined. Limits can change without retraining anything.

**Transfers: risk sizing, caps and neutral books.** They are standard practice, and the contests rediscovered them under pressure.

**Transfers, but more so: moving slowly.** With real costs, turnover stops being a detail. Rank 7's Hull position changed by about half the portfolio per day. YannFb told a commenter that his rule makes about 16 trades a year. The contest saw those as equals. A broker would not.

**Does not transfer: the exact penalties.** Hull's charge for lagging the index made holding cash dangerous. For someone who dislikes losses, cash may be the right place to be. Jane Street's cap at 6 made extra steadiness worthless. No investor thinks that.

**Does not transfer: positions without consequences.** These scores have no price impact, no borrowing limits, no margin calls and no lender who wants the stock back. A position of 2 in Hull borrows at the cash rate and can never be liquidated at the bottom.

**Missing entirely: the size of the whole portfolio.** Most of these scores ignore it. In real life, "how much in total" is the first question, and getting it wrong is how good forecasters go broke.

## When to spend time on this layer, and when not to

**Spend time here** when the answer is a position or a yes/no, when a Sharpe ratio or a cost is involved, and when your forecast is weak. A weak forecast is exactly when sizing and refusal matter most.

**Do not** when the score is a plain correlation over many rows, where size and shift are ignored. Put the hours into [validation](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up), [the data's structure](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data), [the choice of model](/blog/machine-learning/learn-from-kaggle/kaggle-market-gbdt-vs-neural-nets) or [updating it live](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase).

And do not use this layer to rescue a model with no signal. In the Hull toy, no rule turned zero skill into more than 0.48, and simply holding the index scored 0.44. A decision layer can protect an edge. It cannot create one.

## References

Final ranks and scores are from the Kaggle leaderboards; method details, backtests and ablations are as each author reported them. Simulations are the author's.

**Writeups and code**

| Contest, rank | Team | Source |
| --- | --- | --- |
| Jane Street 2020, 3rd | Martin BB | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) |
| Jane Street 2020, 10th | float | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/float-10th-place-solution-geometric-brownian-motio) |
| Jane Street 2020, 23rd | Paul Fornia | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/paul-fornia-24th-place-solution-couple-more-tricks) |
| Jane Street 2020, 39th | Dmitry Yudin | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) |
| Two Sigma 2016, 12th | Team Rocket | [writeup](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/the-team-rocket-4-public-13-private-solution) |
| Two Sigma 2016, 18th | Willie Liao | [code](https://www.kaggle.com/code/willieliao/et1-ridge3-med-adj) |
| Two Sigma News, 2nd | U Technology | [code and documents](https://github.com/wonabru/kaggle-two-sigma-winner) |
| Two Sigma News, 132nd | Davut Polat | [comment](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/102914#593843) |
| Two Sigma News, 143rd | Stephen Smith | [blog post](https://smist08.wordpress.com/2019/08/16/playing-the-kaggle-two-sigma-challenge-2018-2019/) |
| Two Sigma News, 379th | ReLU Systems | [thread](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77019) |
| Two Sigma News, unranked | Ivan Klenovskiy | [recap](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77093) |
| JPX, 4th | ddm | [writeup](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/writeups/ddm-4th-place-solution) |
| JPX, 5th | JonnydosSantos | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/5th) |
| JPX, 10th | Giulio Ravasio | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/10th) |
| Ubiquant, 8th | kaggle doer | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution) |
| Optiver Close, 1st | hyd | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) |
| Optiver Close, 14th | Clash Royale | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/clash-royale-14th-place-solution-for-the-optiver-t) |
| Mitsui, 10th | miguel perez | [discussion](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668589) |
| Mitsui, 89th | SangSong | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution) |
| Winton, 2nd | Humberto Brandão | [discussion](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584) |
| Hull, 4th | YannFb | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te) |
| Hull, 7th | QuasarHeart | [repository](https://github.com/QuasarHeart/Hull_Tactical_solution) |
| Hull, 27th | Schoolarr | [repository](https://github.com/surrround/Kaggle-Hull-Tactical-Market-Prediction) |
| Hull, 39th | Eabo Xu and team | [repository](https://github.com/Eabo-X/Hull-Tactical-Market-Prediction-Silver-Medal) |
| Hull, 47th | Dan Harris | [discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/690084) |
| Hull, 61st | Nikitas Rafael Nikitas | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/single-model-simple-decision-61st-place-silver) |
| Hull, 100th | Tingkai Kung | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/100th-place-ensemble-prediction-naive-allocation) |
| Hull, 163rd | less and team | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/163th-place-solution-sharpe-ratio-2-16) |
| Hull, 364th | Qamar Usman | [repository](https://github.com/Qamar-usman-ai/hull-tactical-asset-allocation-lgbm) |
| Hull, 366th | Albert Wang | [repository](https://github.com/datahubber/hull-tactical-market-timing) |
| Hull, 435th | GEB | [discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/664108) |
| Hull, 1,808th | James Day | [discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663022) |
| Hull, 2,071st | Andrey Chankin | [discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043) |
| Hull, 2,318th | Blair Cheng and team | [repository](https://github.com/blair-cheng/hull-tactical-market-prediction) |
| Hull, 2,379th | Denis Serbin | [repository](https://github.com/DenisSerbin/Hull-Tactical-Market-Prediction) |

**Threads**

- [Cats Trading on thresholds, Jane Street](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/229623)
- [Post-processing thread, Two Sigma News](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77167)
- [Shorting dividend days, JPX](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/320836)

**Related posts on this blog**

- [How the market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [The market prediction playbook](/blog/machine-learning/learn-from-kaggle/kaggle-market-prediction-playbook)
- [Metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses)
- [Validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up)
- [Reverse engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data)
- [Trees against neural nets](/blog/machine-learning/learn-from-kaggle/kaggle-market-gbdt-vs-neural-nets)
- [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase)
- [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions)
- [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions)
- [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions)
- [Mitsui Commodity](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions)
- [DRW Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions)
- [Early contests, 2011 to 2016](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016)
