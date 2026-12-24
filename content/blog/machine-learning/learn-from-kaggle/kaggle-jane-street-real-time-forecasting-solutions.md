---
title: "Kaggle Jane Street Real-Time Forecasting: the models that kept learning after the code was locked"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Every published solution from Jane Street's 2024 to 2025 live forecasting competition, matched to the final leaderboard: the second-place axial GRU recovered from its author's slides, the eighth-place auxiliary-target GRU, how daily online updates kept models alive for six months, and why first place is still a mystery."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "jane-street", "online-learning", "gru", "axial-attention", "time-series", "quantitative-trading"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 36
---

> **TL;DR.** Jane Street Real-Time Market Data Forecasting (October 2024 to July 2025) asked for a number, not a trade: predict an anonymous market signal for up to 39 instruments, one time step at a time, and keep doing it for six months after your code was locked. The best score, 0.013890, means the winner explained about 1.4% of the movement. The winner, ms capital, has not said how. The best documented solution is second place: Patrick Yam presented an axial network that compares symbols with attention and remembers the day with a GRU, averaged 17 copies, and took three small gradient steps every day on yesterday's answers. Eighth place did something close with four GRUs and home-made extra targets. **The lesson:** in a drifting market the model you submit matters less than how it learns after you submit it. In two teams' own tests on data more than 200 days past training, a frozen model scored 69% and 92% below the same model with daily updates.

![Timeline with a build phase scored on past data and a locked phase scored on new data, with small daily ticks marking weight updates](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-1.webp)

The figure above is the mental model for the whole post. The code froze in January 2025. The weights did not have to. Almost every technique below is a way to use that gap safely.

This is the sequel to a contest from four years earlier. The [2020 Jane Street competition](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) asked "take this trade, yes or no?" and gave no answers back during the live phase, so its best teams fought leakage and randomness. This one hands you yesterday's answers every morning, and that single rule change produced a different game. The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) covers how these contests run in general.

I found **14 solution writeups, all covered** below. One is a recorded talk rather than a forum post, and one (rank 58) was published twice. Beyond those, three more top-10 finishers described parts of their models in comments, and I report exactly those parts. Forum titles often quote a *public* rank. I matched every author's account to the final leaderboard, so "Public LB 17th" appears here under its real finish, 15th.

## The game in plain words

Picture a screen with 39 rows, one per instrument. The names are hidden. At each tick, each row shows 79 anonymous numbers. Your job is to fill in one more number per row, `responder_6`, before the next tick arrives.

A trading day in this dataset has 968 ticks (earlier days had fewer). When a new day opens, the system hands you a file of all the true answers from the day before. Then the ticks start again.

![A day of 968 predictions with hidden answers, followed by the next day's first step where all of yesterday's answers arrive and update the model](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-3.webp)

That morning file is the heart of the competition. It is far too old to be a useful input: the author of one analysis pointed out that [knowing the target 20 steps ago tells you nothing about it now](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555562), let alone a day ago. But it is a fresh set of labelled examples, so it can be used to *train*.

The practical limits, as competitors reported them:

- **One minute per prediction call.** The heavy work of learning has to fit in the first call of each day, or be spread over several.
- **Nine hours for the whole run**, which replays the public days and then the private ones.
- **No peeking.** Kaggle's evaluation server releases one tick at a time, so code cannot look ahead.

## The metric, with a worked number

The score is a [sample-weighted, zero-mean R-squared](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/evaluation):

$$
R^2 = 1 - \frac{\sum_i w_i\,(y_i - \hat y_i)^2}{\sum_i w_i\,y_i^2}
$$

Here $y_i$ is the true `responder_6`, $\hat y_i$ is your prediction and $w_i$ is a weight the host supplies. "Zero-mean" is the important word. Ordinary R-squared compares you with predicting the average. This one compares you with predicting zero.

Take three made-up rows:

| Row | Weight | Truth | Prediction | Weighted error² | Weighted truth² |
| --- | --- | --- | --- | --- | --- |
| A | 2 | 1.0 | 0.1 | 1.6200 | 2.0000 |
| B | 1 | -0.5 | 0.0 | 0.2500 | 0.2500 |
| C | 1 | 0.2 | 0.05 | 0.0225 | 0.0400 |
| Sum | | | | 1.8925 | 2.2900 |

The score is $1 - 1.8925/2.29 = 0.174$. That would have won by a factor of twelve. Always answering zero gives exactly 0, and 350 teams on the final board sit at exactly that score.

![A long bar of total movement with a sliver of 1.389 percent explained by the winner](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-2.webp)

How bad is 0.0139? If your predictions are scaled as well as they can be, zero-mean R² equals the squared correlation with the truth. So the winner's predictions had a correlation of about $\sqrt{0.01389} \approx 0.118$ with what happened. It is weak in absolute terms, and it was the best of 2,781 ranked teams. A useful side effect: a timid, small prediction costs little, and a confident wrong one costs a lot. This metric punishes overconfidence every tick.

## The data, and a puzzle somebody solved

Training data covers 1,699 days and [about 47 million rows](https://github.com/cweill/jane-street-causal-forecasting). It is ragged. Victor Shlepov, who finished 11th, [listed when each symbol first appears](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/547060): most start in the first weeks, eight arrive on day 484, others as late as day 1063. Feature 61 changes only by date. Many features are empty for the first 250 days or so.

Besides `responder_6` there are eight other "responders". Nobody was told what any of them meant. Five days before the deadline John Payne (final rank 19) [published a reverse engineering](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555562) that is the best piece of data detective work in the contest.

He looked at how each responder correlates with a delayed copy of itself. For `responder_6` the correlation falls in a straight line and hits zero at a delay of exactly 20 steps. `responder_7` does the same at 120 and `responder_8` at 4.

![A hidden per-step series with windows of 4, 20 and 120 steps, and the straight-line autocorrelation that drops to zero at lag 20](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-4.webp)

A straight line with a sharp corner is the fingerprint of a moving average. Two 20-step averages share fewer ingredients the further apart they are, and at 20 steps they share none. You can check it in a few lines:

```python
import numpy as np
rng = np.random.default_rng(0)
z = rng.normal(size=200_000)                  # hidden per-step signal
ma = lambda w: np.convolve(z, np.ones(w) / w, "valid")
r6 = ma(20)
acf = lambda x, k: np.corrcoef(x[:-k], x[k:])[0, 1]
for k in (1, 5, 10, 15, 19, 20, 40):
    print(f"lag {k:2d}  measured {acf(r6, k):+.3f}   theory {max(0, 1 - k/20):+.3f}")
n = 100_000
r10 = r6[:n] + r6[20:20 + n] + r6[40:40 + n]  # rank 8's trick, used later
print("max gap to a true 60-step average:", np.abs(r10 / 3 - ma(60)[:n]).max())
```

```console
lag  1  measured +0.950   theory +0.950
lag  5  measured +0.751   theory +0.750
lag 10  measured +0.504   theory +0.500
lag 15  measured +0.258   theory +0.250
lag 19  measured +0.060   theory +0.050
lag 20  measured +0.010   theory +0.000
lag 40  measured -0.004   theory +0.000
max gap to a true 60-step average: 2.220446049250313e-16
```

Payne's reading: responders 6, 7 and 8 are averages of one hidden series over 20, 120 and 4 steps, plus a little noise. That series behaves like per-minute returns. Responders 3 to 5 look like the same thing measured at a second venue, and 0 to 2 like the difference between the two. The features at time $t$ predict `responder_6` at $t-20$ very well (R² around 0.5), which suggests the target is shifted forward. In that reading, you are predicting the average return over the *next* 20 steps. He labels this a theory, and the host never confirmed it.

It explains two things. First, why scores are so low: this is forecasting returns. Second, why the other responders are worth training on: they are the same quantity viewed through shorter and longer windows. One caution when you read the writeups: several of them, including rank 8's, call these "20-day" averages. The code shifts by rows within a symbol, so the unit is time steps.

## Validation, and the shake-up that did not happen

Nearly everyone validated the same way: hold out the last 100 to 200 days, train on what came before, and replay the held-out stretch as if it were live, including the daily updates. The careful teams added a gap. Rank 2 trained on days 0 to 1379, let the model learn online through 1380 to 1499 without counting the score, then scored 1500 to 1698. That copies the real setting, where the private period starts months after the training file ends.

Shuffled folds failed. Yam tried grouped k-fold over 100-day chunks and dropped it, because it [did not agree with the leaderboard](https://www.youtube.com/watch?v=lfzzPZZyzjE).

One trap for anyone reading old forum posts: on December 9, 2024 the host [added about 80 days to the public test set](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/550790). Scores [jumped by 0.001 to 0.002](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/550849) without anyone improving a model. The final 6th-place finisher reported 0.0071 turning into 0.0089 on the same notebook. A public score is only comparable with others from the same side of that date.

Then came six months of live scoring, and the top of the table barely moved.

![Rank lines for the final top ten across six private leaderboard updates, with the top three perfectly flat](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-15.webp)

The first three teams held their exact places through all six updates, according to [James Trotman's tracking notebook](https://www.kaggle.com/code/jtrotman/lb-jane-st-real-time-market-data-forecasting), shown in Yam's slides. For a market competition that is remarkable. Rank 9 [wrote in February](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/562410) that the era of huge shake-ups was over.

Two explanations fit. The score sums errors over millions of rows, so luck averages out much more than in a Sharpe-style metric with one number per day. And the top teams were all updating daily, so none of them went stale. Lower down it was rougher. One observer saw [almost complete churn in the bronze zone](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/567316) in March. There the scores are nearly identical: 196 teams share exactly 0.007607 and 220 share exactly 0.006175, which is what many copies of one public notebook would look like.

Those identical scores were also a scandal. Competitors reported [clusters of duplicate accounts](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555273), and Kaggle's [closing post](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/593758) says it disqualified some teams. That is why the competition page says 3,757 teams while the final board ranks 2,781.

## Scorecard: all 14 writeups

| Final rank | Team | Final score | What was published |
| --- | --- | --- | --- |
| 1 | ms capital | 0.013890 | no writeup |
| 2 | Patrick Yam | 0.013273 | [talk](https://www.youtube.com/watch?v=lfzzPZZyzjE) and [slides](https://drive.google.com/file/d/1AdzXrOZN699SGHAyb32slLBkEMxBCYiJ/view) |
| 3 | shorturl.at/LKhAD | 0.013163 | no writeup |
| 4 | Haoze Hou | 0.011683 | no writeup |
| 5 | hyd | 0.011449 | no writeup |
| 6 | Thomas Dueholm Hansen | 0.010675 | comments only |
| 7 | leo | 0.010480 | comments only |
| 8 | Evgeniia Grigoreva | 0.010434 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) and [code](https://github.com/evgeniavolkova/kagglejanestreet) |
| 9 | HAO LI | 0.010417 | [partial writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544), many comments |
| 10 | ponythewhite | 0.010293 | comments only |
| 11 | Victor Shlepov | 0.009866 | [final remarks](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556686) |
| 13 | James Trotman | 0.009692 | [attention writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556750) |
| 14 | AttentionIsAllWeNeed | 0.009654 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701) |
| 15 | gold digger (snehal) | 0.009602 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556541) |
| 18 | Open to work (shiyili) | 0.009344 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556548) |
| 23 | Jon- | 0.008990 | [mid-contest post](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/550849) |
| 58 | Lecheng Yan and team | 0.008007 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) and [code](https://github.com/chronoscop/JS-Public-LB-26th-training-code) |
| 85 | NTTDATA | 0.007879 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556558) |
| 162 | MAX ~ zeroday | 0.007694 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/max-abhi-private-lb-162nd-solution) |
| 941 | Amedeo Biolatti | 0.006874 | [LightGBM notes](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556627) |
| 2,021 | Pumsa | 0.001791 | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556706) and [code](https://github.com/pau-mensa/jane-street-competition) |

## How it was won: nobody outside the team knows

ms capital led the private board at every update and finished 0.0006 ahead of second place. The team has three members. None has described the model in any source I could find. The only trace in the threads I read is one comment by a team member, Ethan, saying he [tried online CatBoost, saw no benefit, and gave up on boosted trees early](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544). That tells you what the solution probably is not. It does not tell you what it is.

Ranks 3, 4 and 5 are silent too, and two of them are repeat performers. yuanzhe zhou (rank 3 here) was on the team that won the [2020 edition](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions). hyd (rank 5) placed third in [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) and won [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions). Those earlier methods are public. Whether they reused them here is not.

So the rest of this post is about the best solutions we can *read*. The top of that list is one place below the winner.

## Rank 2: Patrick Yam, a network shaped like the data

Yam worked alone and scored 0.013273. He never wrote a Kaggle post. Instead he gave a 20-minute talk at the Abu Dhabi Machine Learning meetup, which Kaggle published as a [Winners Walkthrough](https://www.youtube.com/watch?v=lfzzPZZyzjE). His [slides](https://drive.google.com/file/d/1AdzXrOZN699SGHAyb32slLBkEMxBCYiJ/view) show the block code and a configuration file. Everything in this section comes from those two sources unless I say otherwise.

### The key idea: one day is one picture

Most tabular models treat each row as a separate example. Yam treated a whole trading day as a single example: a grid with symbols down the side, time along the bottom, and a vector of features in every cell.

A grid is something neural networks know how to read. Image models have a trick called axial attention: instead of letting every pixel look at every other pixel, let it look along its column, then along its row. That is much cheaper, and two passes still let information travel anywhere. Yam replaced one of the two passes:

- **Down the column (across symbols, same instant): self-attention.** "What is everything else doing right now?" The order of symbols has no meaning, so the operation must give the same answer if you shuffle the rows. Attention does.
- **Along the row (one symbol through the day): a GRU.** "What has this one been doing so far today?" A GRU is a small recurrent network that carries a memory forward one step at a time, so it can never see the future.
- **Then a feed-forward layer** to digest the result.

![A grid of symbols by time with one column highlighted for attention across symbols and one row highlighted for a GRU moving left to right](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-5.webp)

That three-part block repeats eight times. This is the core of it, trimmed from slide 22:

```python
import torch.nn as nn
from einops import rearrange

class TransformerLayer2d(nn.Module):          # after Patrick Yam, slide 22
    def __init__(self, d_model, nheads, d_hidden, rnn_multiplier, activation, norm):
        super().__init__()
        wide = rnn_multiplier * d_model        # 4 * 64 = 256 in his config
        self.norm1, self.norm2, self.norm3 = norm(d_model), norm(d_model), norm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nheads, batch_first=True)
        self.rnn = nn.GRU(d_model, wide, 1, batch_first=True)
        self.post_rnn = nn.Linear(wide, d_model)
        # `activation` is a gated unit: it halves the width
        self.ffn = nn.Sequential(nn.Linear(d_model, d_hidden), activation,
                                 nn.Linear(d_hidden // 2, d_model))

    def forward(self, x):                      # x: (batch, time, asset, features)
        B = x.shape[0]
        h = rearrange(self.norm1(x), "b t a d -> (b t) a d")   # each instant
        h = self.attn(h, h, h)[0]                              # assets look at assets
        x = x + rearrange(h, "(b t) a d -> b t a d", b=B)

        h = rearrange(self.norm2(x), "b t a d -> (b a) t d")   # each asset
        h = self.post_rnn(self.rnn(h)[0])                      # its own past today
        x = x + rearrange(h, "(b a) t d -> b t a d", b=B)
        return x + self.ffn(self.norm3(x))
```

**Why it fits this contest.** The features are anonymous, so clever hand-made ratios are hard to invent. Yam added exactly one feature, the time of day. The architecture does the feature engineering instead: every symbol can compare itself with the market and with its own past, at every layer.

### The small decision that paid: spend the budget on time

The configuration on slide 28 uses a model width of 64, which is tiny. Inside each block, though, the GRU is four times wider (256). Yam's reason: making the whole model wider made the cross-symbol part overfit badly, while extra width helped the time part. So he gave each axis its own size.

The arithmetic shows how lopsided the result is. A 64-to-64 GRU has 24,960 weights. A 64-to-256 GRU has 247,296, ten times as many. The attention layer beside it has 16,640. He is telling the network that the past of one symbol is a rich subject, and the relation between symbols is a simple one.

On his score table this step moved validation from 0.01967 to 0.02059.

**Assessment.** This is the most transferable idea in the solution. "Bigger or smaller?" is usually asked about a whole network. When your data has two axes with different amounts of signal, ask it per axis.

### Training: nine targets, recent days first

**All nine responders are outputs**, with only `responder_6` scored. The loss is the competition metric itself (negative R²), computed per responder. Each one is divided by its own current size so that easy and hard targets pull equally, then multiplied by a hand-set weight.

![Nine bars for the loss weights 1, 1, 1, 6, 2, 2, 12, 5, 5, with the seventh, responder_6, tallest](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-7.webp)

The weights follow how strongly each responder correlates with the target. Yam pasted the correlation matrix into ChatGPT, asked what to try next, repeated that two or three times, and stopped. He says it did not help much.

**Recent days count more.** Each day gets the weight $(200 + d)/(200 + d_{max})$. With the last training day at 1698, day 0 gets 0.105, day 849 gets 0.553 and day 1698 gets 1. The constant 200 is there so old days fade but never vanish. Days with the full 968 steps get another 1.5 times. This scheme took validation from 0.01695 to 0.01811.

**One fixed number of epochs, many seeds.** The usual recipe stops each model at its best validation epoch. Yam found that choice noisy: the best epoch on validation was not the best on test. It also wastes the newest days on validation. So he picked one epoch count for everything, retrained on all data, and averaged models that differ only in their random seed. In his slide chart the score climbs from about 0.017 with one model to nearly 0.020 with ten. He does not state the epoch count.

![Two rising lines, local validation and public leaderboard, across a first model and five cumulative changes](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-6.webp)

Notice in the chart above that both lines rise at every step. That is the payoff of a validation scheme that imitates the live phase: he could trust it. The steps are cumulative, so do not read each jump as an isolated measurement. The biggest one, +0.00375, is plain hyperparameter tuning.

### Learning every day, gently

When yesterday's answers arrive, the model takes **three Adam steps on yesterday's data only**, then goes back to predicting. Two details matter:

- **A fresh optimiser.** Adam keeps running averages of past gradients. Loading the averages left over from offline training made things "much worse".
- **A short memory.** Optuna chose beta values of 0.8 and 0.95, below the usual 0.9 and 0.999, so Adam forgets old gradients quickly.

He also tried including the two days before yesterday in each update. It was worse.

How much did it bring? His slide 35 plots the rolling 20-day score of the same models with and without updates. For the first weeks the lines are close. By the end of the 320 days the updating model is near 0.014 and the frozen one is slightly below zero (my reading of the chart). A frozen model did not just get worse. It became worse than predicting nothing.

### A runnable toy: why small steps win

Here is the mechanism in miniature. The "market" is 20 hidden weights that drift slowly. The model starts out perfect. We compare never updating with taking three Adam steps a day, at several step sizes. The signal is about 2% of the variance, close to the real contest.

```python
import numpy as np

def run(lr=None, steps=3, seed=0, days=320, warm=120, drift=0.02):
    rng = np.random.default_rng(seed)
    n, d = 1000, 20                       # rows per day, features
    truth = rng.normal(0, 0.03, d)        # the market's real, hidden weights
    w = truth.copy()                      # the model starts perfectly trained
    m, v, t = np.zeros(d), np.zeros(d), 0 # a FRESH Adam state
    b1, b2 = 0.8, 0.95                    # Patrick Yam's online betas
    err = tot = 0.0
    for day in range(days):
        X = rng.normal(size=(n, d))
        y = X @ truth + rng.normal(size=n)       # signal is ~2% of variance
        p = X @ w                                # 1. predict the day
        if day >= warm:                          # 2. score only the "private" days
            err += ((y - p) ** 2).sum(); tot += (y ** 2).sum()
        if lr:                                   # 3. labels arrive: 3 Adam steps
            for _ in range(steps):
                g = 2 * X.T @ (X @ w - y) / n
                t += 1
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                w -= lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + 1e-8)
        # the market moves: slow random walk that keeps its overall size
        truth = np.sqrt(1 - drift) * truth + np.sqrt(drift) * rng.normal(0, 0.03, d)
    return 1 - err / tot

for name, lr in [("frozen", None), ("online, lr 1e-4", 1e-4), ("online, lr 1e-3", 1e-3),
                 ("online, lr 1e-2", 1e-2), ("online, lr 5e-2", 5e-2)]:
    r = [run(lr, seed=s) for s in range(10)]
    print(f"{name:16s} R2 = {np.mean(r):+.4f}")
```

```console
frozen           R2 = -0.0120
online, lr 1e-4  R2 = +0.0053
online, lr 1e-3  R2 = +0.0149
online, lr 1e-2  R2 = +0.0095
online, lr 5e-2  R2 = -0.0140
```

A model that was *perfect* on day zero ends up below zero, just like Yam's orange line. Tiny steps follow the market too slowly. Large steps chase one day's noise and are as bad as freezing. The useful range is in the middle, and it has to be found by replaying history.

### An independent rebuild

In September 2026 Charles Weill [rebuilt the method from the talk](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/742687), with AI coding tools, and published [the code](https://github.com/cweill/jane-street-causal-forecasting). He is explicit that it is a reconstruction. Yam never stated the online learning rate or the epoch count, so those are Weill's choices. Two of his results are worth having.

First, the method reproduces. With 17 models on the same scoring window, his best version reaches 0.02078 with updates and 0.01433 without. Yam reported 0.02059.

Second, the step size matters as much as the toy suggests:

![Bars comparing a frozen model with daily updates at three learning rates, where only the smallest beats frozen](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-8.webp)

At a learning rate of 0.0001, updates raise the score from 0.0194 to 0.0241 on his development window. At 0.0005 they *lower* it to 0.0176. The real optimum is narrower than the toy's, and somebody who tried online learning once with a bad rate could easily conclude that it does not work.

### Fitting 17 models into the time limit

Nine hours sounds generous until you run many models for 968 steps a day. Two pieces of engineering solved it:

- **Stack the weights.** Seventeen models with the same shape can become one model whose weight tensors have an extra dimension. One `einsum` call then runs all of them at once. Yam says 40 models took the same prediction time as one.
- **Cache the GRU memory.** At each tick, feed only the new row plus the stored hidden state, instead of the day so far.

The whole run took 2.5 hours. The bottleneck was the daily update, which he still ran model by model.

**Assessment of the whole solution.** Nothing in it is exotic: a known architecture with one swap, the metric as the loss, seeds, and a replay-tested update rule. What stands out is how well the parts serve each other. Fast inference makes 17 seeds affordable. A trustworthy validation makes tuning safe. A shape that matches the data removes the need for feature engineering. What we cannot know is why it beat rank 3 by 0.0001 or lost to rank 1 by 0.0006, since neither of them has published. The fragile part is the online learning rate, and the talk leaves it out.

## Rank 8: Evgeniia Grigoreva, invent your own targets

Grigoreva worked solo, scored 0.010434, and is the only top-10 finisher who published both [a full writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) and [the code](https://github.com/evgeniavolkova/kagglejanestreet).

**The base** is a GRU that reads one symbol's day from start to finish. She trained on days from 700 onward, when the day length settles at 968 steps. Using older data gave no improvement. Inputs are standardised, with blanks set to zero.

Attention across symbols "didn't work" for her, so she gave the network the market view by hand. She picked the 16 features most correlated with the target and added, for each, the average over all symbols at that instant, plus a rolling mean and standard deviation over the last 1,000 steps. Those additions were worth about +0.002 in validation.

**The clever part** builds on John Payne's discovery. If `responder_6` is a 20-step average, then adding it to itself 20 steps later and 40 steps later gives an average over 60 steps. The toy above confirmed the identity to rounding error.

![Three 20-step tiles joining into a 60-step target, and two 4-step tiles joining into an 8-step target](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-9.webp)

So she created an 8-step target and a 60-step target, and used them with `responder_7` and `responder_8`. In the code, **four separate GRUs** each learn one of these four horizons, and a small linear layer mixes their four predictions into the final `responder_6`. All five errors are added up in the loss. Asked why not one network with several outputs, she answered that [separate ones simply worked better](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556542).

*Why does it help?* My reading: a 20-step return is mostly noise. A 60-step target contains the same drift with different noise, and an 8-step target isolates the part that resolves quickly. Forcing the network to explain all of them discourages it from memorising the noise in any one.

**The daily update** is a single gradient step on yesterday, at a learning rate of 0.0003, using only the `responder_6` error. The [code](https://github.com/evgeniavolkova/kagglejanestreet/blob/HEAD/janestreet/models/nn.py) creates a new optimiser inside the update function every day, so no gradient memory carries over. It takes 3.6 seconds.

To test the live gap, she trained the first-fold model and scored it 200 days later:

![Bars on a test 200 days after training: 0.0011 frozen, 0.0136 with daily updates, 0.0147 with auxiliary targets, 0.0161 for the second architecture and 0.0162 for the ensemble](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-10.webp)

| Version (writeup) | Validation average | 200-day-gap test |
| --- | --- | --- |
| GRU 1, no extras | 0.0112 | 0.0011 |
| plus daily update | 0.0190 | 0.0136 |
| plus auxiliary targets | 0.0201 | 0.0147 |
| GRU 2 (one GRU layer, two linear layers) | 0.0214 | 0.0161 |
| Both, three seeds each | 0.0222 | 0.0162 |

Look at the first two rows. In ordinary validation the update looks like a good improvement. With a realistic gap it is the difference between a dead model and a live one, about twelve times the score. She adds a warning for anyone who compares architectures offline: without updates, a plain MLP beat her GRU. With updates, the order flipped.

**Speed.** One tick took 0.06 seconds. A 968-tick day plus its update is about 62 seconds, so roughly 320 days would take about 5.5 of the 9 hours. She estimated that a full retrain just before the private phase could add another +0.001, but it would have to be split across many calls, and she left it out.

**Assessment.** This is the best solution to learn from, because you can run it. The auxiliary targets are elegant but worth about +0.001. The update is worth many times more and is a dozen lines of code. Compared with rank 2, she used one step instead of three, 6 models instead of 17, and hand-made market averages instead of learned attention. Any of those could explain the 0.003 gap between them, and no public ablation separates them.

## Rank 9: HAO, a map of the score ceilings

HAO scored 0.010417 and published [a post on online CatBoost](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544), while keeping his neural network private. His comments across the forum fill in much of the rest.

**His clearest measurement** shows why the contest was about drift. He [trained on days before 1339](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554730) and scored three later periods, with and without updates:

![Two lines over three successive periods; the frozen model falls from 0.0204 to 0.0040 while the updated one holds up better](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-11.webp)

The benefit grows from +0.0009 to +0.0061 to +0.0088 as the training data gets older. The last period is also harder for everyone: even the updated model falls to 0.0128.

**How each ceiling broke.** Asked [what makes a sequence model work here](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556859), he gave a ladder, marked as his experience and guesses:

1. *To pass 0.009:* feed one whole day as one batch. Sampling shorter sequences from mixed days was "much much worse". Rank 26 tried it on a plain MLP that same evening and reported +0.002 in validation.
2. *To pass 0.010:* combine memory through time with the state of the market at each instant.
3. *To pass 0.011:* add extra features, or a design that includes them, and train on all responders.
4. *To pass 0.012:* no idea.

On the second rung he was [more specific](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701). Layers that compute the mean and spread across symbols before the GRU took him from 0.0090 to 0.0096 on the public board. Replacing those fixed statistics with learned modules took him to 0.0106. That matches Yam's attention, reached independently.

**The CatBoost trick.** Boosted trees are slow to refit, and the limit is one minute per call. His solution: a boosted model is a sum of small trees, so stop after 300 of the 1,500, hand the current predictions to the next call as a baseline, and continue. Five calls later the model is complete. He also found that using half of the rows from the last 600 days scored as well as all of them (0.0177 against 0.0175, averaged over three periods). Refitting every 7 days reached above 0.008 publicly, very high for trees here.

He then pulled a tree prediction toward zero when his ensemble members disagreed, for a steady 0.0002 to 0.0003. It did nothing for his neural nets.

**Assessment.** The tree engineering is excellent and mostly beside the point. By his own account, once the networks passed 0.01, [blending trees added little](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/553561). The lasting value is the ladder: match the training batch to the way data arrives, then add the market view. The day-as-batch advice costs nothing and transfers to any live system.

## What ranks 6, 7 and 10 let slip

These three never wrote posts. In the [comments under rank 8's writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556542) they compared notes, and they turn out to have built very different machines.

**Rank 6, Thomas Dueholm Hansen: 21 small transformers.** Each had about 570,000 parameters, written in JAX. All weights were updated online. An LSTM did worse for him, and scaling the model up stopped helping. His local GPU was an RTX 2080 Ti, and he spent 40 dollars on cloud compute in the final week. The last models in the ensemble brought "very diminishing returns".

**Rank 7, leo: a GRU with attention across symbols.** Attention along the time axis failed for him. A GRU "with careful handling for hidden states" worked, and attention over symbols added to it. That is Yam's recipe in outline. He also found that creating a new optimiser each day [beat keeping one alive by about 0.001](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556541). Rank 8's code does the same. In Weill's rebuild, at a small learning rate, the reset made almost no difference (0.02395 against 0.02405), so treat it as something to test rather than a law.

**Rank 10, ponythewhite: a 200-million-parameter transformer that never had a training phase.** It starts empty and reads history one day at a time, one gradient step per day, from day 0 "to infinity". The live period is then just more of the same. Making this stable took heavy engineering: residual branches that start at zero, a modified optimiser without a schedule, multiplicative layers in place of the usual feed-forward ones, and a higher learning rate for the last layer and embeddings. Bigger kept being better until GPU memory ran out.

**Assessment.** Ranks 6 and 10 differ by a factor of about 350 in parameter count and by 0.0004 in score. Model size was not the lever. What the three share, along with every other documented top-10 team, is a neural network that updates on each new day. Rank 10's idea is the purest version, because it removes the difference between training and deployment. It is also the hardest to debug, and the reports do not show it paying for its cost.

## Just below the top ten

### Rank 11: Victor Shlepov, a hundred architectures later

Shlepov was the forum's most thanked teacher. His [early post](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/547060) in November argued that updates were worth about 0.003 and that yesterday's answers belong in training, not in the inputs.

His [final model](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556686) is a stack of transformer encoders over the 39 symbols, whose decoder looks back only at the encoder's output from the previous tick. The plain additions inside each block are replaced by a learned gate. One day is one batch, updated once. All responders are targets. He lowered Adam's betas so that its memory spans only 2 to 5 days, the same instinct as Yam's Optuna result.

The list of things that made no difference is as valuable: LSTM and GRU layers, time embeddings, moving-average features, four pretraining schemes and every fancy normalisation. **Assessment:** getting to 0.0099 with a one-tick memory suggests that much of the signal is in the cross-section. It also hints at what a longer memory might have added, though his own tests of it showed no gain.

### Rank 13: James Trotman, subtract the crowd

Trotman ran an LSTM over the day and [added a single attention layer across symbols on the last day](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556750). Feeding the attention output next to the original features did nothing. Adding a third input, the original features *minus* the attention output, lifted the public score from 0.0086 to 0.0094.

His queries and keys come from two small networks with one hidden layer. He checked them by turning attention maps into animations, and could see which symbols the rest were watching. **Assessment:** the subtraction is the insight. "How do I differ from my peers right now?" is the question a relative-value trader asks, and the network did not find it by itself in the time available. Rank 14 discovered the same thing with plain averages.

### Rank 14: AttentionIsAllWeNeed, a staircase with every step labelled

Maciej Zawadzki and Andrew Butler wrote [the most honest diary](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701) of the contest, dead ends included.

![A staircase of public scores from 0.0049 for boosted trees up to 0.0096 with one-hot time of day](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-12.webp)

They began with LightGBM plus Ridge at 0.0049. A small MLP (layers of 256, 128 and 64) went further. The biggest step came from replacing each raw feature with two: the average over all symbols and the distance from that average. In theory a network can do that subtraction itself. In practice, giving it the answer worked, and they dropped the raw features altogether.

Next came the change since the previous tick (0.0092). Then 12 targets instead of one, including the market average of `responder_6` and each symbol's distance from it, on a much larger network with 50% dropout (about 0.0094). Finally, one-hot encoding the time of day (0.0096), which they disliked on principle. A smoother sine and cosine version gave their best validation and a lower leaderboard score of 0.0091. Updates used the last 15 days, about two passes, at a learning rate of 0.00001.

**Assessment:** this is a strong recipe for a small team, with no attention or recurrence despite the name. Their diagnosis of the next ceiling, a better treatment of time, agrees with what ranks 2, 7, 8 and 9 were using.

### Rank 15: snehal, seven looks at every day

Published as [public 17th](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556541), finished 15th. Two three-layer transformers are averaged equally: one attends over symbols, the other over time. All nine responders are targets. GELU replaces ReLU because a dead ReLU unit can never wake up during online learning.

A single update on the newest day "barely helped". So each day he retrained on the last seven days with a tenth of the original learning rate.

![A calendar grid where each update day covers the latest seven data days, so every data day is used seven times](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-13.webp)

Each day of data is therefore seen seven times. After the deadline he found something better: retrain on the last 56 days, once every 8 days, for about +0.0012. Each day is still seen seven times, but each step averages over more days.

**Assessment:** this contradicts Yam, who found that replaying even two older days hurt. Both can be right. A model kept fresh by three steps with a short-memory optimiser gains nothing from old data, while a transformer that needs several passes may overfit to a single day. The number of steps, the window and the learning rate form one setting, so tune them together.

### Rank 18: shiyili, the tool builder

Shown on Kaggle as linux.do, and posted as [public 12th](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556548). The final blend has eight models: two architectures built from GRU, MLP and attention over symbols, each with two ways of combining features, trained on either 978 or 800 recent days. A 600-day version was dropped. Inputs include the mean and spread of yesterday's responders. All responders are targets, in the updates too, at 0.5 to 0.7 seconds per model per day.

It followed weeks of negative scores with iTransformer, PatchTST and convolutional networks. The largest contribution to the community was a [synthetic test set](https://www.kaggle.com/code/shiyili/js24-rmf-submission-api-debug-with-synthetic-test) that let everyone rehearse the live API offline. Rank 8 used it. **Assessment:** in a contest where a bug in the update loop is invisible until months later, a rehearsal stage is part of the model.

## The rest of the writeups

### Rank 23: Jon-, how far simple goes

In December Jon [reported 0.0064](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/550849) with a three-layer MLP on one symbol's 79 features and no updates. He credited careful training and did not publish the settings. Commenters noted that the score came after the test-set extension, which flattered everyone. He finished at 0.008990, and his later changes are not described.

He also [validated by leaving out symbol 0](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/551161), to check that the model could handle an instrument it had never seen. **Assessment:** few others mention testing for that, although the host had warned that new symbols might appear.

### Rank 58: TabM and an autoencoder, with a replay buffer

Four teammates [blended](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) networks that learn online with trees and a Ridge that do not.

- **TabM**, an MLP that behaves like 16 lightly different copies sharing most weights. Three layers of 512, dropout 0.25, and one-hot symbol and time of day, which helped "a lot". `responder_3` is an auxiliary target because it correlates with the target. A little noise is added to the inputs. Public score 0.0077 frozen, 0.0083 with updates.
- **An autoencoder MLP** that compresses the inputs to 96 numbers before predicting, an echo of the [2020 winner](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions). 0.0072 frozen, 0.0078 updated.
- **LightGBM, XGBoost and Ridge**, frozen, 0.0076 together.

Each morning they mix yesterday's rows with a random sample of up to 300,000 earlier ones and take five full-batch steps at a learning rate of 0.0001. The full blend reached 0.0092 publicly and 0.0080 privately. They also found that R² as a loss was steadier from epoch to epoch than mean squared error, even though the latter peaked higher in validation.

**Assessment:** a fine tabular solution that hits the ceiling HAO described, because each row is scored without seeing the other symbols. Part of the blend was also frozen for six months.

### Rank 85: NTTDATA, never train on new data alone

Published as [public 195th](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556558), final 85th. LightGBM, an MLP and TabM (0.0070, 0.0070 and 0.0075) blended to 0.0083. All three update every 400,000 rows on new data mixed with an equal amount of random old training data. New data alone "did not work well". Without updates they were stuck near 0.0065.

**Assessment:** the equal mix is a simple defence against forgetting. A climb of 110 places from public to private is consistent with every part of the blend staying fresh, though one team's climb proves nothing.

### Rank 162: MAX ~ zeroday, a fast half and a slow half

[This blend](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/max-abhi-private-lb-162nd-solution) is 70% a TabM network, refreshed daily on the last three to four days (10 passes at a learning rate of 0.00001), and 30% a frozen LightGBM on the features plus yesterday's nine responders. Outputs are clipped to the target's range of -5 to 5. They never found a validation set that tracked the leaderboard.

**Assessment:** a sensible hedge on paper. A frozen 30% is an anchor, though, and this contest punished anchors.

### Rank 941: Amedeo Biolatti, LightGBM on a stopwatch

[Two code fixes](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556627) rather than a full solution. A callback stops LightGBM when a time budget runs out. A small dataset subclass stops it from re-scoring all earlier trees whenever training resumes, so each resumed chunk takes constant time instead of growing. He estimated 0.0085 for an online version against 0.0065 frozen, but could not finish it in time. **Assessment:** a reusable trick for anyone training trees under a deadline, and a reminder that an unsubmitted estimate scores nothing.

### Rank 2,021: Pumsa, the model that believed its own answers

[An encoder-decoder transformer](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556706) with 1.5 million parameters that writes `responder_6` as a sequence, each value conditioned on the ones before. In training, where the previous true values are available, it looked superb (an implied R² near 0.6). Of course it did: neighbouring 20-step averages share 19 of their 20 ingredients.

Live, the previous values are the model's own guesses, and errors pile up. Scheduled sampling, which gradually replaces true values with predicted ones during training, brought validation to an honest 0.02. The submission still scored about 0.002, and the author suspects a bug. **Assessment:** the right diagnosis and a known cure, on a formulation that starts with a handicap. This is the clearest example of a rule Shlepov had posted in November: never train on an input you will not have live.

## What the techniques were worth

![Matrix of fourteen teams by seven techniques showing daily updates used by all](/imgs/blogs/kaggle-jane-street-real-time-forecasting-solutions-14.webp)

Read the top row first. Every team in the matrix updated at least part of its model during the live phase. No other row is full.

| Technique | Best evidence | What it bought |
| --- | --- | --- |
| Daily online update | rank 8, 200-day-gap test | 0.0011 to 0.0136 |
| | rank 9, latest period | 0.0040 to 0.0128 |
| | rank 58, public score | 0.0077 to 0.0083 |
| One day as one batch | rank 26's comment | about +0.002 validation |
| Market view across symbols | rank 9, public score | 0.0090 to 0.0106 |
| | rank 13, public score | 0.0086 to 0.0094 |
| Extra targets | rank 8 | about +0.001 |
| Recent days weighted up | rank 2, validation | +0.0012 (cumulative run) |
| Seeds and ensembling | rank 8, public score | 0.0105 to 0.0112 |
| Wider GRU only | rank 2, validation | +0.0009 (cumulative run) |

These come from different models and test sets, so compare sizes, not decimals. The order is still clear. Staying current comes first, seeing the whole market second, and everything else adds about 0.001 each.

The one real disagreement is *how* to update. Ranks 2, 8, 10, 11 and 13 use the newest day only. Ranks 14, 15, 58, 85 and 162 mix in older data. The first group treats a whole day as one ordered batch and takes one to three steps on it. The second group mostly makes more passes over the data, and I think the old rows are what stops it from memorising yesterday. Few gentle steps on one day, or more passes with replay: both held up. For rank 85, new data alone did not.

## What did not work

- **Yesterday's answers as inputs.** Several blends used them, but Shlepov found them ineffective and rank 58 saw extra lags hurt. The target forgets itself after 20 steps, and a day has 968.
- **Feeding the model its own predictions.** Beyond Pumsa, a competitor called tinkei reached a validation R² of 0.7 this way and then got their [most negative submission](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556553).
- **Pseudo-labels within the day.** The features reveal the target from 20 steps ago quite accurately, so why not update every few minutes on that? [John Payne tried it](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/598156), "with little success".
- **Trees at the top.** Ranks 1, 6, 9, 14 and 18 all say they started with or tried boosted trees and moved on. No documented top-20 solution reports keeping them.
- **Famous forecasting architectures.** iTransformer and PatchTST gave rank 18 negative scores.
- **Clever normalisation.** Rank 11 tried log, quantile, Yeo-Johnson and adaptive schemes. Plain standardisation did as well.
- **Pretraining on other tasks.** Rank 11 tried four versions and gained nothing.
- **Attention along time** failed for ranks 7 and 8 and worked for ranks 6 and 15. It is not a settled question.

## Lessons

1. **Test the update loop as part of the model.** Rank 8's MLP beat her GRU until both were allowed to learn. If you compare frozen models, you may be choosing the wrong one.
2. **Put the deployment gap in your validation.** A test that starts the day after training ends hides decay. A 200-day gap showed a twelvefold difference.
3. **Batch the way data arrives.** One day in, one update. It is free, and HAO put it first on his list.
4. **Give the network the comparison.** "This symbol minus the market" had to be handed over explicitly at ranks 13 and 14, and learned through attention at rank 2.
5. **Study the target before the model.** One plot of self-correlation revealed what nine anonymous columns meant, and rank 8 turned it into new training targets within days.
6. **Small steps, fresh optimiser, short memory.** Too large a learning rate is worse than not learning at all.

If you have a weekend, build this: rank 14's market-average inputs, a one-layer GRU over the day, all nine responders as targets, one gentle update per day, and as many seeds as the clock allows.

## What does not transfer to a real trading desk

**A score is not a profit.** R² counts every row by a supplied weight. It ignores trading costs, position limits and the effect of your own orders. A correlation near 0.12 with the next 20 steps could be valuable or worthless depending on what it costs to act on it, and nothing in this data tells you.

**Your answers never moved the market.** The data flowed on regardless of what you predicted. In production, other people react.

**The one-day label delay is artificial.** If Payne is right, the target is known about 20 steps later. A desk would learn during the day.

**Nobody could step in.** Six months without touching a self-updating model is a contest rule. A desk would want monitoring, limits on how far weights can move, a frozen fallback, and a way to roll back after one bad day of data. None of the writeups needed those, because the feed was clean.

**The features were free.** Jane Street supplied 79 inputs from its own production systems. Building them is most of the real work.

What does transfer is the discipline: replay history through the exact code that will run live, measure decay, and treat updating as a feature with its own tests. For another market contest where retraining during the live phase mattered, see [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions). For one where anonymous features were again compared across the market, see [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions).

## References

Ranks and final scores are from the final Kaggle leaderboard; validation and public scores are as stated by each author.

**Competition**

- [Overview](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting)
- [Evaluation metric](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/overview/evaluation)
- [Public test set extension](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/550790)
- [Recap and congratulations](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/593758)
- [Reverse engineering the responders](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555562)
- [Few lessons learned](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/547060)
- [Experimental design](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/551161)
- [Key to a successful sequence model](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556859)
- [Frozen against online scores by period](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/554730)
- [CatBoost against LightGBM and XGBoost](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/553561)
- [Ideas that did not pan out](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556553)
- [Intraday gradient updates](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/598156)
- [First private leaderboard](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/562410)
- [March 9 update analysis](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/567316)
- [Duplicate accounts thread](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/555273)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 2nd | Patrick Yam | [talk](https://www.youtube.com/watch?v=lfzzPZZyzjE) · [slides](https://drive.google.com/file/d/1AdzXrOZN699SGHAyb32slLBkEMxBCYiJ/view) |
| 8th | Evgeniia Grigoreva | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) · [comments, with ranks 6, 7 and 10](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556542) · [code](https://github.com/evgeniavolkova/kagglejanestreet) |
| 9th | HAO LI | [online CatBoost](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544) |
| 11th | Victor Shlepov | [final remarks](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556686) |
| 13th | James Trotman | [symbol cross-attention](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556750) |
| 14th | AttentionIsAllWeNeed | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701) |
| 15th | gold digger | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556541) |
| 18th | Open to work | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556548) |
| 23rd | Jon- | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/550849) |
| 58th | Lecheng Yan and team | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) · [code](https://github.com/chronoscop/JS-Public-LB-26th-training-code) |
| 85th | NTTDATA | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556558) |
| 162nd | MAX ~ zeroday | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/max-abhi-private-lb-162nd-solution) |
| 941st | Amedeo Biolatti | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556627) |
| 2,021st | Pumsa | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556706) · [code](https://github.com/pau-mensa/jane-street-competition) |

**Code and earlier work**

- [Rank 2 rebuild, announcement](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/742687)
- [Rank 2 rebuild, repository](https://github.com/cweill/jane-street-causal-forecasting)
- [Rank 8 model file](https://github.com/evgeniavolkova/kagglejanestreet/blob/HEAD/janestreet/models/nn.py)
- [Synthetic test set](https://www.kaggle.com/code/shiyili/js24-rmf-submission-api-debug-with-synthetic-test)
- [Leaderboard tracking notebook](https://www.kaggle.com/code/jtrotman/lb-jane-st-real-time-market-data-forecasting)

**Related posts on this blog**

- [How Kaggle market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Jane Street Market Prediction 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
