---
title: "The Kaggle market-prediction playbook: what sixteen contests teach, and what a trading desk should ignore"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "The capstone of the series: ten rules drawn from sixteen Kaggle market contests, a four-week plan for the next one, a runnable test that turns a correlation into a break-even trading cost, and an honest list of what does not carry over to a real desk."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "playbook", "time-series", "cross-validation", "online-learning", "transaction-costs", "quantitative-finance"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 18
---

> **TL;DR.** Between 2011 and 2026, sixteen Kaggle contests asked people to predict markets. This post condenses the other twenty in the series into ten rules. **The short version:** find out how much luck the score contains, copy the timing of the real exam in your validation, study how the label was made, start with a dull model, and keep it learning if the rules allow. Very little of the published record is about clever architectures. The second half asks what survives outside Kaggle. The habits do. The scores do not, because almost none of these contests charged for trading. In the toy below, two signals with the same correlation of 0.0326 can afford trading costs of **0.56** and **5.67** basis points. The only difference is how fast they change.

![Sixteen contests on a timeline from 2011 to 2026, sorted by whether the winner published a method](/imgs/blogs/kaggle-market-prediction-playbook-1.webp)

Look at the bottom row of the timeline first. Seven of the sixteen winners published nothing about how they won. An eighth case, G-Research, is known only from a short article by the host. That leaves eight winners whose method or code we can read.

So this playbook is not "what winners do". It is what the documented entries did, checked against the cases where somebody measured the effect. Each rule says how strong its evidence is.

If you are new to these contests, read [how market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) first. It explains the time-series API, the live phase and the metrics.

## The ten rules on one page

| # | Rule | Strength of evidence |
| --- | --- | --- |
| 1 | Measure luck before you model | Strong: simulations, constant entries that won medals |
| 2 | Copy the exam in your validation | Strong: leaks reproduced on pure noise |
| 3 | Study how the label and columns were made | Strong: one winner's ablation |
| 4 | Show the model the whole market at each moment | Good: reported gains in two contests |
| 5 | Keep learning, if answers are revealed | Strong: three with-and-without tests |
| 6 | Design the bet separately from the forecast | Good, but from few contests |
| 7 | Start simple, and make additions earn a place | Good: many examples, no controlled test |
| 8 | Fit the loss to the metric | Weak: popular, almost never measured |
| 9 | Average away the noise | Good: common, small gains |
| 10 | Rehearse failure | Strong: documented crashes |

## Rule 1: measure luck before you model

Before you train anything, ask what a useless entry would score. There are two versions of the question.

**What does random guessing score?** A strategy with no skill, scored by a daily Sharpe ratio (average daily result divided by its spread), still lands away from zero. Over 60 days the typical miss is ${1/\sqrt{60} \approx 0.13}$. With thousands of entrants, somebody gets very lucky.

![Bars: the best score among 2,000 unskilled teams falls from 0.444 over 60 days to 0.109 over 1,000 days](/imgs/blogs/kaggle-market-prediction-playbook-2.webp)

The first bar is the uncomfortable one. In our simulation, the best of 2,000 teams with no skill averages 0.444 over 60 days. The real winner of [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions), scored on about 60 days, had 0.381. That does not prove the winner was lucky. It says the score alone cannot settle it.

**What does a constant answer score?** In [Mitsui](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions), three entries submitted the same ranking of 424 targets every single day, and all three won medals. One of them, a plain historical average, scored 0.387 against the winner's 0.638. Compute this number on day one. It is the bar your model has to clear.

The type of metric tells you how much to worry. A score that adds up errors over millions of rows is steady: in [Jane Street's 2024 contest](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) the top three kept their places through all six live updates. A Sharpe score squeezes a whole day into one number, so 60 to 130 days is very little evidence. [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions) is the extreme case. Its ten-day returns overlap, so six months holds only about thirteen separate bets.

**When this rule misleads.** Do not use it as an excuse. Luck explains why a rank is uncertain. It does not explain a crash or a leak.

## Rule 2: copy the exam in your validation

Your validation split should have the same gaps as the contest. If the live phase begins months after your data ends, a test on the very next day is the wrong rehearsal.

![Three time lanes: a random split, a walk-forward split with a gap, and a split with a 200-day gap](/imgs/blogs/kaggle-market-prediction-playbook-3.webp)

The three lanes answer three different questions:

- **A random split** mixes past and future. In the toy from our [validation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up), features containing no information reach a correlation of 0.72 this way.
- **A walk-forward split with a gap** trains on the past, skips at least the length of the label, then tests. The same worthless features drop to about zero.
- **A long gap** measures ageing. Evgeniia Grigoreva, 8th in Jane Street 2024, [tested 200 days after training](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution). Her frozen model scored 0.0011. The same model with daily updates scored 0.0136.

One leak deserves its own warning. **Anything that learns from the answers belongs inside the fold.** In [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions), a popular public notebook trained its feature-compressing network before splitting the data. We rebuilt that mistake on pure noise and got a validation AUC of 0.823, where 0.5 is a coin flip. Moving the network inside the fold gave 0.496. The winning team made exactly this fix.

Treat the public leaderboard as one more fold, or as less. In [G-Research](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions) the public answers were inside the training file, and one LightGBM fell from 0.0417 to [0.018](https://www.kaggle.com/code/julian3833/proposal-for-a-meaningful-lb-strict-lgbm) once the overlap was removed. In [Two Sigma's 2016 contest](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions) the public top three finished 925th, 948th and 912th.

## Rule 3: study how the data was made

Hosts hide prices, dates and names. Each way of hiding leaves a trace, and the trace can be worth more than any model.

The best-documented case is [Optiver's volatility contest](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions). The winner, nyanp, [published an ablation](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors), which means removing one piece at a time and scoring the rest. RMSPE is a percentage error, so lower is better:

| Version of the same LightGBM | RMSPE | Would have placed |
| --- | --- | --- |
| No neighbour features | 0.22492 | 1,358th |
| Neighbours, without the recovered price | 0.20367 | 9th |
| Everything | 0.19699 | 1st |

Finding similar market moments did most of the work. The famous price trick decided 9th or 1st.

Three checks are worth doing in any project:

1. **Rebuild the label.** In G-Research the target formula contained a hidden switch, so the label was really two labels. Two teams noticed and trained a model for each.
2. **Try to predict past answers from present features.** In Two Sigma 2016, `technical_20` minus `technical_30` turned out to be a moving average of past targets. That revealed yesterday's hidden answer.
3. **Look for a hidden day.** In Winton, one column identified the date. Splits that ignored it could not be trusted. The [early contests post](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016) has the story.

Set yourself a time limit. The [reverse-engineering post](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data) orders the clues from cheap to expensive, and most of the lasting value is in the cheap ones. Know the line too. In [DRW Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions), someone recovered the seed used to shuffle the test set. The host replaced the data 16 days before the deadline.

## Rule 4: show the model the whole market

A row usually describes one stock at one moment. The target often depends on what every other stock was doing then. Give the model that view.

The cheapest method is an average. In [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions), the winners added 100 columns, each holding the mean of one feature over all investments at that time step. [They report](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy) that a single LightGBM went from 0.141 to 0.149 on the public board. Third place got the same view by letting a transformer compare all investments directly.

Jane Street 2024 agrees. HAO, in 9th, measured a public score of 0.0090 without a market view and 0.0106 with one.

**A free relative of this idea:** if the label is defined against an index, force your predictions to respect that. The winner of [Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) subtracted the index-weighted mean from every batch of predictions. It takes two lines. The gain was a few thousandths, and that board was decided in thousandths.

## Rule 5: keep learning after the deadline

In some contests the live API reveals yesterday's true answers. Your code is locked, but it may retrain itself. Where this was tested, it mattered as much as the model.

![Paired bars: frozen and updated scores drift apart over three stretches after training ends](/imgs/blogs/kaggle-market-prediction-playbook-4.webp)

These are [HAO's measurements](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554730) from Jane Street 2024. Right after training, updating adds 0.0009. In the third stretch it adds 0.0088, more than twice what the frozen model has left. This is why the long gap in Rule 2 matters. A short test would tell you not to bother.

The strongest ablation comes from hyd, who won Trading at the Close with a blend of CatBoost, a GRU and a Transformer. [Retraining](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) moved the average error from 5.4438 to 5.4030. The first retrain earned 0.0281 of that and the later ones 0.0127. By our arithmetic, the frozen version would have landed between 11th and 12th.

Trees usually got a full retrain every 10 to 20 days. Networks usually took one to three gentle steps each day. Few rows and a long label argue for neither: feed recent answers in as features instead. The [online learning post](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase) has the full decision guide.

**When it fails.** Mostly through crashes, timeouts and answers joined to the wrong day. A rising live score is also not proof that updating works. In Mitsui, the constant entry that could learn nothing climbed from -0.273 to 0.387.

## Rule 6: design the bet, not only the forecast

Some contests score a forecast. Others score a position. In the second group, the step from "I expect +0.1%" to "I hold this much" deserves as much care as the model.

![Illustration of sizing by risk: as volatility rises from 10% to 30%, the position falls from 1.5 to 0.5](/imgs/blogs/kaggle-market-prediction-playbook-5.webp)

A common tool is volatility targeting: divide a chosen risk level by the market's current volatility. With a target of 15%, a calm market at 10% gives a position of 1.5. A wild one at 30% gives 0.5. The risk you carry stays the same.

The best example is [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions). YannFb finished 4th with [no machine learning at all](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te): a buy-after-a-dip signal and this overlay. Read his backtest honestly, though. Targeting left the Sharpe ratio almost unchanged, at 0.66 against 0.68. It raised the return from 5.2% to 9.4%, and this contest's metric punished falling behind the market.

Two more habits recur:

- **Passing is a decision.** In Jane Street 2020 you could decline a trade. Dmitry Yudin, 39th, let 250 votes decide and asked for a 66% majority, then more for heavier trades.
- **Find out where a forecast of zero lands.** In Hull, sitting in cash meant lagging the market, and the metric charged for that.

The companion post [from forecast to position](/blog/machine-learning/learn-from-kaggle/kaggle-market-from-forecast-to-position) covers this layer on its own.

## Rule 7: start simple and make additions earn a place

The list of simple entries that did well is long:

- **JPX, 1st:** a plain linear regression. It carries a warning, because a [community audit](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/363838) found that its features depended on row order. The corrected code scores -0.085.
- **BattleFin, 1st:** the last price multiplied by a number close to 1. It was submitted 30 minutes before the deadline, after more complicated attempts.
- **Winton, 2nd:** 74 values changed, and zero everywhere else.
- **DRW, 11th:** linear regression on 29 columns, among 1,091 teams.

This is not proof that simple wins. Many simple entries finished nowhere, and nobody wrote about them. The mechanism is still sound. When 98% or more of the variance is noise, a flexible model has much more noise than signal to memorise.

What should you add next? Second place in Two Sigma 2016 had the strictest rule we found. A new model joined [only if](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/25/two-sigma-financial-modeling-challenge-winners-interview-2nd-place-nima-shahbazi-chahhou-mohamed/) its cumulative score stayed above the old one at every point in time, on four time-ordered splits. One lucky week cannot pass that test.

**Trees or networks?** Nine winners have at least a one-line description. Tree models appear in seven of those entries and neural networks in five. The two without either are JPX and BattleFin. In [DRW](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st) the network was the core and XGBoost a minor part. Start with LightGBM, because the experiments are fast. Add a network when the rows form sequences, when stocks need comparing, or when you want daily updates. The full comparison is in [gradient boosting vs neural nets](/blog/machine-learning/learn-from-kaggle/kaggle-market-gbdt-vs-neural-nets).

## Rules 8 to 10: loss, averaging, rehearsal

**Rule 8: fit the loss to the metric, cheaply.** First look for a disguise. RMSPE, for instance, is ordinary squared error with a weight of one over the target squared. For a correlation metric, blend: DRW's winner used 0.6 squared error plus 0.4 Pearson. Build each batch from whole days, because the metric does. This rule is popular and barely tested. In our [review of metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses), eleven entries used one and none published a comparison with plain squared error.

**Rule 9: average away the noise.** Run each idea with several seeds before you believe it. Martin BB, 3rd in Jane Street 2020, reran experiments up to 8 times and [submitted 15 networks](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-). Averaging removes variance. It cannot add signal, so do it last.

**Rule 10: rehearse failure.** Fritz Cremer fell from 37th to 2,786th in Optiver's volatility contest because one line broke whenever a stock was missing. His [post-mortem](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/300746) puts the fixed version around 76th. Roughly 15% of Ubiquant submissions [failed at the first live update](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/324898). Replay your last fold through the real API with one stock missing, one stock rescaled, an empty day, and a slow day. No modelling idea in this series offers as many places for so little work.

## A four-week plan

This schedule is my suggestion, not something a winner published. It puts the rules in order of cost.

| Week | Do | Stop when |
| --- | --- | --- |
| 1 | Score zero, a constant and random guesses. Rebuild the label. Build the split. | You can state the noise floor as a number |
| 2 | One LightGBM or linear model, plus market averages. Submit through the real API. | An entry scores without errors |
| 3 | Test decay with a long gap. Add updates if answers are revealed. Design the position if the metric needs one. | You have a with-and-without comparison |
| 4 | Add a second model family, average seeds, rehearse failures. Freeze. | Two finals are chosen and written down |

For the final two, pick entries that disagree. Two equally good, unrelated models that each have a 15.9% chance of clearing the medal bar give you a 29.2% chance that at least one does. Make one of them simple, or frozen, so that a bug in your live updates cannot sink both.

## What the score leaves out

Now the harder half. Suppose the playbook works and you finish high. Could you trade it?

Almost none of these metrics charge for trading. Hull did not, even though it scored positions. Fees, the gap between buying and selling prices, and the effect of your own orders are all missing. So convert your correlation into money and see what is left.

A correlation has a natural translation. Take many stocks, hold positions in proportion to the signal, and let each stock typically move $\sigma$ per period. The average profit per dollar held is about

$$
\text{gross} \approx \text{IC} \cdot \sigma \cdot \sqrt{\pi/2}
$$

where IC is the correlation between forecast and outcome. What matters next is how much you trade to stay in position. That depends on how much of the signal survives to the next period.

```python
import numpy as np
rng = np.random.default_rng(0)
N, T = 500, 4000          # stocks, periods
SIGMA = 20.0              # typical move per period, in basis points

def backtest(ic, keep):
    """Signal with correlation `ic` to the next move. `keep` is how much
    of the signal survives from one period to the next."""
    s = rng.standard_normal(N)
    w_old, gross, traded = np.zeros(N), 0.0, 0.0
    for _ in range(T):
        move = SIGMA * (ic * s + np.sqrt(1 - ic**2) * rng.standard_normal(N))
        w = s / np.abs(s).sum()             # one dollar of positions in total
        gross += w @ move
        traded += np.abs(w - w_old).sum()   # dollars bought plus dollars sold
        w_old = w
        s = keep * s + np.sqrt(1 - keep**2) * rng.standard_normal(N)
    return gross / T, traded / T

print("  ic   keep  gross bp  dollars traded  break-even bp")
for ic in (0.0326, 0.10):
    for keep in (0.0, 0.9, 0.99):
        g, t = backtest(ic, keep)
        print(f"{ic:.4f}  {keep:.2f}  {g:8.2f}  {t:14.2f}  {g / t:13.2f}")
```

```console
  ic   keep  gross bp  dollars traded  break-even bp
0.0326  0.00      0.79            1.41           0.56
0.0326  0.90      0.81            0.45           1.81
0.0326  0.99      0.81            0.14           5.67
0.1000  0.00      2.49            1.41           1.76
0.1000  0.90      2.48            0.45           5.54
0.1000  0.99      2.51            0.14          17.77
```

A basis point (bp) is one hundredth of a percent. The last column is the cost per dollar traded at which profit reaches zero.

![Two signals with equal gross profit; after a 1 bp cost the fast one loses 0.59 bp and the slow one keeps 0.68 bp](/imgs/blogs/kaggle-market-prediction-playbook-8.webp)

The top and third rows of the output are the same forecast quality, and Kaggle would give them the same score. Charge 1 bp per dollar traded. The fast signal loses about 0.6 bp per period and the slow one keeps about 0.7.

![Heatmap of break-even cost by correlation and by how slowly the signal changes](/imgs/blogs/kaggle-market-prediction-playbook-6.webp)

The heatmap extends the toy using the formula. Reading along a row matters as much as reading down a column. A signal that keeps 99% of itself can afford ten times the cost of one that is new every period.

**Use this with care.** The 20 bp move is my assumption, not a property of any contest. Real markets add costs that grow with size, stocks you cannot short, and signals whose correlation shrinks as they slow down. The toy is a first filter. If a signal fails here, nothing later will rescue it.

Competitors raised this from the very first contest. After the 2011 Algorithmic Trading Challenge, Cole Harris noted that his models never predicted a future buying price above the price just paid. Someone following them would never have traded. The [early contests post](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016) has that thread.

## What does not transfer to a real trading desk

![A scale from tricks that work only on Kaggle to habits that work on a desk unchanged](/imgs/blogs/kaggle-market-prediction-playbook-7.webp)

The scale runs from tricks to habits. Look at what sits on the right: none of it is a model.

**Leave behind:**

- **Neighbours from the future.** Optiver's winning features averaged windows that could come from later dates. On a desk, that is a bug.
- **Two opposite tickets.** In Ubiquant, 8th place entered one model leaning towards falling markets and one towards rising ones. Capital cannot be on both sides and keep only the winner.
- **Betting on extremes.** A contest pays for being first and charges nothing for being last, so high variance is rational. A fund pays for both.
- **Free leverage.** Hull let you hold twice your money at the central bank rate with no margin calls. Nobody offers that.
- **The rank itself.** One stretch of a few months is one sample. A desk would ask for years.

**Take along, with changes:**

- **Metric-shaped losses.** Add a cost for each change in position. Without it, a Sharpe loss will happily trade the whole book every day.
- **Daily updates.** Nobody can step in on a Kaggle notebook. A desk should compare each new model with the old one, limit how far it can move, and be able to roll back. Real answers also arrive late and get corrected.
- **The long frozen test.** This is the best feature of these contests, and real research rarely has it so clean. But a desk does not have to wait for the end. It can start small, watch, and stop.

**Take along as they are:**

- a gap between training and testing at least as long as the label
- everything that learns, inside the fold
- a do-nothing baseline, written down first
- history replayed through the exact code that will run live
- size set by risk

The professional version of the second half of Rule 2 is a formal correction for how many things you tried. We cover it in [purged CV and the deflated Sharpe ratio](/blog/trading/quantitative-finance/overfitting-purged-cv-deflated-sharpe-quant-research).

**The gap Kaggle hides best is the work before the contest.** Jane Street and DRW supplied columns from their own production systems. Somebody chose the instruments, cleaned the feed, defined the label and decided the question was worth asking. A contest begins where much of that work ends.

One consolation. QuasarHeart, 7th in Hull, [published a study](https://github.com/QuasarHeart/Hull_Tactical_solution) after the contest showing that the submitted model did not beat buy-and-hold over six historical years. It carries no prize. It is also the most desk-like piece of work in that contest: someone with a strong score, trying to break it.

## When to use this playbook, and when not to

**Use it** when the data is ordered in time, the signal is faint and the final exam comes later: demand, energy load, prices, ad clicks. Rules 1, 2, 5 and 10 apply far beyond finance.

**Skip most of it** when public and private rows come from the same shuffled pool and the signal is strong. Then the leaderboard is informative and better models do win.

**Do not use it as a trading plan.** It teaches you how not to fool yourself about a forecast. Whether that forecast is worth money is a separate question, and no contest here answered it.

## Where to go next

All twenty companion posts, by what you need:

| If you want | Read |
| --- | --- |
| The rules of the game | [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) |
| Honest validation | [CV and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up) |
| Reading masked data | [Reverse engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data) |
| Better objectives | [Metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses) |
| Models that keep learning | [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase) |
| Choosing a model family | [GBDT vs neural nets](/blog/machine-learning/learn-from-kaggle/kaggle-market-gbdt-vs-neural-nets) |
| Turning forecasts into bets | [From forecast to position](/blog/machine-learning/learn-from-kaggle/kaggle-market-from-forecast-to-position) |
| Order books and auctions | [Optiver volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions), [Optiver close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) |
| Stocks, daily and beyond | [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions), [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions), [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions) |
| Anonymous data from trading firms | [Two Sigma 2016](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions), [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions), [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions), [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) |
| Crypto | [G-Research](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions), [DRW](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions) |
| Commodities | [Mitsui](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions) |
| Where it started | [Early contests, 2011 to 2016](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016) |

## References

Each companion post lists every writeup for its contest. These are the sources used directly here.

**Winners who published**

- [Algorithmic Trading, 1st: Magrans de Abril and Sugiyama, 2013](https://www.jstage.jst.go.jp/article/transinf/E96.D/3/E96.D_742/_pdf)
- [BattleFin, 1st: BreakfastPirate's code](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/writeups/big-bear-share-your-approach)
- [Jane Street 2020, 1st: Cats Trading](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s)
- [Optiver Realized Volatility, 1st: nyanp](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors)
- [Ubiquant, 1st: K I Y](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy)
- [Optiver Trading at the Close, 1st: hyd](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution)
- [DRW Crypto, 1st: Tony271YnoT](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st)
- [JPX Tokyo, 1st: community audit of the published code](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction/discussion/363838)

**Host summary**

- [G-Research: wrapping up the crypto forecasting competition](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/)

**Other entries**

- [Two Sigma 2016, 2nd: interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/25/two-sigma-financial-modeling-challenge-winners-interview-2nd-place-nima-shahbazi-chahhou-mohamed/)
- [Jane Street 2020, 3rd: Martin BB](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-)
- [Hull Tactical, 4th: YannFb](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te)
- [Hull Tactical, 7th: QuasarHeart's code and study](https://github.com/QuasarHeart/Hull_Tactical_solution)
- [Jane Street 2024, 8th: Evgeniia Grigoreva](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution)
- [Jane Street 2024, 9th: HAO](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554730)
- [Mitsui, 89th: SangSong's constant ranking](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution)

**Threads and notebooks**

- [G-Research: strict LightGBM without the overlap](https://www.kaggle.com/code/julian3833/proposal-for-a-meaningful-lb-strict-lgbm)
- [Optiver Realized Volatility: Fritz Cremer's post-mortem](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/300746)
- [Ubiquant: failures at the first live update](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/324898)
