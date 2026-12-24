---
title: "Kaggle Two Sigma News: second place threw the news away and forked a public notebook"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A code-level reading of every published solution to Two Sigma's news and stock movements competition: the tiny market-only network that finished second, the Sharpe-shaped loss inside it, why news data hurt almost everyone, and how much of a six-month leaderboard is luck."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "quantitative-finance", "neural-networks", "sharpe-ratio", "custom-loss", "news-sentiment", "backtesting"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 42
---

> **TL;DR.** Two Sigma's second Kaggle competition (September 2018 to August 2019, 2,927 teams) gave out a decade of stock prices plus a matching archive of machine-scored Reuters news, and asked for a daily bet on every US stock. Models were frozen on January 8, 2019 and scored on the next six months of real markets. **The winner, Renjie Qian (1.004), published nothing about the method.** The best public solution is second place, U Technology (0.796): a neural network with at most 32 units in a layer, trained on two years of prices, with the news deleted. Comparing code shows it is a public starter notebook with four edits, the main one being a loss shaped like the score. The entry that says it finished fourth before being disqualified started from the same notebook. I found 31 entrants who described what they did, and almost all who measured the news found it added little or made things worse. **The lesson:** small models, a loss that matches the score, and suspicion of any leaderboard built on thirteen independent bets.

![Timeline showing training history from 2007 to 2016, a practice leaderboard over 2017 and 2018, the code freeze on 8 January 2019, and the six live months that decided the ranking](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-1.webp)

The timeline above explains most of what follows. Teams had years of history to study and a leaderboard to chase, but that leaderboard covered 2017 and 2018, dates that had already happened. The only score that counted came from days that did not exist when the code was locked. If this format is new to you, [how market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) covers the general mechanics.

A note on sources. The host never published winning code here, and Kaggle's solution list for this competition is nearly empty. So this post is built from what competitors left behind: one set of prize documents on GitHub, three other code repositories, one blog post, public notebooks and forum threads. For many of the notebooks I could check a detail that matters: Kaggle still lists each notebook's best score, and for twelve of them it equals, to five decimals, that team's score on an archived 2019 leaderboard. Those notebooks really were live entries, not experiments someone shared and abandoned.

## The game in plain words

Every trading day, at 22:00 UTC, you receive one row per stock: volume, open and close prices, and eight return columns. The returns say how the stock moved over the last 1 day and the last 10 days, measured open to open and close to close, both raw and *market-residualised*. Residualised means the part of the move explained by the whole market has been removed. If the market rose 2% and your stock rose 5%, a simple version of the residual is 3%. Two Sigma did not publish its exact formula, and competitors spent many posts trying to guess it.

You also receive the news since the last step. Each article comes pre-digested by Thomson Reuters into numbers: how positive, neutral or negative it is about a given company, how relevant, how novel compared with the last 12 hours to 7 days, how long, how urgent, plus the headline and topic codes.

You answer with one number per stock between −1 and +1, the **confidence value**. Plus one is a full-size bet that the stock will beat the market over the next ten trading days. Minus one is a full-size bet against it. Zero is no bet.

### The metric, with numbers

The host multiplies each confidence by what the stock then did, adds up the day, and compares the average day with how much days vary:

$$x_t = \sum_i \hat{y}_{ti}\, r_{ti}\, u_{ti}, \qquad \text{score} = \frac{\text{mean}(x_t)}{\text{std}(x_t)}$$

Here $\hat{y}_{ti}$ is your confidence in stock $i$ on day $t$, $r_{ti}$ is its residual return over the following ten trading days, and $u_{ti}$ is 1 if the stock was in that day's tradable universe, 0 otherwise. This is a **Sharpe ratio**: profit per unit of wobble.

Take three stocks and three days, with bets of +0.8, −0.5 and +0.2 held constant. On day one the stocks return +2%, −1% and −3%. Your day is 0.8 × 2 + (−0.5) × (−1) + 0.2 × (−3) = 1.6 + 0.5 − 0.6 = +1.5. Suppose the next two days work out to −1.0 and +1.9. The mean is 0.8, the standard deviation is 1.28, and the score is 0.8 / 1.28 = **0.62**.

![Three daily profit bars of plus 1.5, minus 1.0 and plus 1.9 with the average line at 0.8 and the spread of 1.28, giving a score of 0.62](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-2.webp)

Three consequences drive every solution below:

- **Scaling your bets changes nothing.** Halve every confidence and both mean and deviation halve. Only the relative size of bets matters.
- **Volatile stocks are expensive.** A wild stock adds to the bottom of the fraction whether or not you called it correctly.
- **Consistency beats brilliance.** One huge day raises the deviation as well as the mean.

What is a good score? The eventual winner answered this in his only substantive public post. A holding period of ten days fits 25.2 times in a 252-day trading year, so the yearly figure is the score times the square root of 25.2, about 5.02. By that rule the final winning score is an annual Sharpe near 5.0, second place near 4.0, and the median finisher near 2.2. Real funds are proud of 1 to 2. The gap is not genius. The game charges no trading costs, no slippage and no fee for short selling, and lets you hold well over a thousand positions.

### Two traps built into the data

**The target is a feature in disguise.** `returnsOpenNextMktres10`, the thing you predict, is the same series as `returnsOpenPrevMktres10`, a column you are given, shifted by eleven days. Training rows can therefore be labelled by accident with the future. Kaggle eventually warned people against "shifting dataframes by -11".

**The practice leaderboard was open book.** The stage 1 dates were public history, and the scoring module held them in memory. Scores rose without limit until Kaggle capped the metric at 1.51 in November 2018, then bulk-removed suspicious entries. The official position was that this did not matter, because stage 2 would run on real future days. That was correct, but honest teams scoring 0.6 spent months looking at a board topped by impossible numbers.

There was one more trap, and it was administrative. Kaggle usually picks your two best entries if you forget to choose. Here it did not. When live scoring began, 698 teams were on the board, and 663 were ranked at the end. The staff explanation for the drop from 2,927 was teams that never selected a submission.

## Six months is thirteen bets

Before reading any solution, ask how much a final rank can tell us. The scoring window from January 8 to July 15, 2019 holds 130 US trading days. Each day's result is a ten-day return, so neighbouring days share nine tenths of their outcome. As one market practitioner in the bronze range put it after the close, a loss on one day "will be counted 10 times". There are only about 13 non-overlapping ten-day stretches in the whole contest.

A simulation shows what that does. Every team below has exactly the same skill: a true score of 0.45, about the final median.

```python
# How noisy is a six-month score? Every team below has the SAME true skill.
import numpy as np
rng = np.random.default_rng(0)
H, D, SIMS = 10, 130, 4000          # 10-day holding return, ~130 scored days
true = 0.45                          # true 10-day Sharpe (about the final median)

def score(daily):                    # daily: (..., D+H-1) one-day P&L
    c = np.cumsum(np.concatenate([np.zeros(daily.shape[:-1] + (1,)), daily], -1), -1)
    x = c[..., H:] - c[..., :-H]     # overlapping 10-day P&L, one per day
    return x.mean(-1) / x.std(-1)

mu = true / np.sqrt(H)               # one-day drift that gives a 10-day Sharpe of `true`
one = score(mu + rng.standard_normal((SIMS, D + H - 1)))
print(f"one team : mean {one.mean():.2f}  sd {one.std():.2f}  "
      f"5%..95% = {np.quantile(one,.05):.2f} .. {np.quantile(one,.95):.2f}")

for rho in (0.0, 0.8):               # correlation between teams' daily P&L
    best = []
    for _ in range(200):
        common = rng.standard_normal((1, D + H - 1))
        own = rng.standard_normal((663, D + H - 1))
        s = np.sort(score(mu + np.sqrt(rho) * common + np.sqrt(1 - rho) * own))[::-1]
        best.append(s[[0, 1, 9]])
    b = np.mean(best, 0)
    print(f"663 equal teams, rho={rho}: rank1 {b[0]:.2f}  rank2 {b[1]:.2f}  rank10 {b[2]:.2f}")
```

```console
one team : mean 0.49  sd 0.31  5%..95% = 0.01 .. 1.02
663 equal teams, rho=0.0: rank1 1.62  rank2 1.49  rank10 1.23
663 equal teams, rho=0.8: rank1 0.95  rank2 0.89  rank10 0.78
```

![Histogram of simulated six-month scores for a team with true score 0.45, spreading from below zero to above 1.2, with the real median, second place and first place marked](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-6.webp)

A team of exactly average skill lands anywhere from zero to first place. The last line is the most uncomfortable. Teams all traded the same price patterns, so their results moved together. I assumed a correlation of 0.8, which is a guess, not a measurement. Under it, 663 **identical** teams produce a top ten that looks much like the real one: 0.95, 0.89 and 0.78 against the real 1.00, 0.80 and 0.67.

Does that make first place luck? Not quite. In a larger run of the same simulation, the best of 663 equal teams beat 1.004 about 46% of the time, so the winning *score* is unremarkable. But the winning *margin* over second, 0.208, appeared in only about 2% of runs. That is mild evidence that Qian had something the rest did not. It is not proof, because the simulation assumes every pair of teams is equally alike.

Keep this in mind below. When a 7th or 47th place notebook does something odd, "it worked" and "it got lucky" are both live explanations. The post on [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) reaches the same place with a three-month window.

## Final leaderboard and what was published

| Rank | Team | Score | What exists in public |
| --- | --- | --- | --- |
| 1 | Renjie Qian | 1.00397 | no writeup, no code |
| 2 | U Technology | 0.79583 | prize documents, slides, original notebook |
| 3 | Anatolii Belomestnov | 0.78732 | no writeup |
| 4 | yiran.chen | 0.70484 | no writeup |
| 5 | AtomicSamurai & HashNinja | 0.69655 | no writeup |
| 6 | Zoopal2OxfordRPZ | 0.68711 | no writeup |
| 7 | Yingge WAN | 0.67811 | public notebook, confirmed as one live entry |
| 8 | JDK | 0.67720 | no writeup |
| 9 | acheshkov | 0.67057 | no writeup |
| 10 | Katona Kristóf | 0.66895 | no writeup |

Below the top ten there is more. One entrant who reports finishing 4th before being removed published the full notebook. Ranks 24, 47, 71, 75, 89, 99, 102, 111, 117, 119, 132, 143, 153, 156, 173, 180, 185, 191, 193, 210, 226, 235, 251, 379, 483, 545 and 621 left code or a real description, and one unranked competitor wrote a detailed recap. **That makes 31 entrants found, all covered below.** Only one of them, 173rd place, used the solution format Kaggle now calls a writeup.

![Technique matrix of eleven documented entries showing that most used price data only, neural networks and random validation, and that only second place trained on a loss aimed at the score](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-15.webp)

Two rows deserve attention. Five of these eleven entries were built on one public notebook. And only one used a loss aimed at the competition score.

### How first place was won: unknown

Renjie Qian did not publish a solution. What can be verified is the path. A competitor archived the public board at each update, and Qian's rank reads 58, 54, 1, 1, 2, 2, 1, 1, then 1 at the end. After the third update he never left the top two. The board was cumulative, so these are not nine independent wins, but no other team came close to that record. The disqualified 4th-place entrant asked him in the forum, in Chinese, what strategy he used. The answer, if there was one, is not in the thread.

### Third place: one clue, not a method

Anatolii Belomestnov wrote no solution. His forum questions show what he worried about: whether the scorer clips returns to the range −1 to 1, because the data contained "crazy outliers in the thousands" that changed the standard deviation and therefore the score. That is a real issue, not a recipe, and several teams below handle it explicitly.

## The notebook that started it all

On October 17, 2018, Christof Henkel (Dieter on Kaggle, later one of the platform's strongest grandmasters) posted "Market Data NN Baseline" as a starting point for people who wanted a neural network instead of boosted trees. It uses price data only. The design has two branches:

- **The numbers branch** takes the 11 market columns, standardises them, and passes them through layers of 128 and 64 units.
- **The identity branch** takes the stock's code and looks up ten learned numbers for it, an *embedding*, then a layer of 32 units.

The branches join in a layer of 64 units, and a final sigmoid outputs the probability that the stock beats the market. The bet is twice that probability minus one, so 0.5 becomes zero.

On the practice board the notebook scored 0.649. Henkel's own final rank was 260. But look at who used the design:

| Final rank | Entrant | What they changed |
| --- | --- | --- |
| 2 | U Technology | much smaller layers, dropout, Sharpe-shaped loss, 2015 onward |
| 4 at the time, then disqualified | Shannon | dropout, sign labels with outliers zeroed, tanh output, mean absolute error |
| 7 | Yingge WAN | news and rolling features added, dropout, 2015 onward |
| 71 | Wilmer Henao | an LSTM branch over ten rows, 2015 onward |
| 111 | CharlesLandau | news features, wider sigmoid layers |
| 185 | Sushant Rao | layers replaced by LSTMs, news aggregates, time split |

I am not suggesting anything improper. Kaggle encourages this, and the runner-up's repository includes the notebook with its original heading intact. The interesting part is what it says about the problem. When one 0.649 baseline spawns finishers from 2nd to 185th, the network design was never where the edge was. The edits are where to look.

## 2nd place, U Technology: four edits to a public notebook

The team was two cousins: Andrzej Urbanowicz, a data engineer who had worked at IBM, HP and CERN, and Krzysztof Urbanowicz, a physicist with more than 15 years in quantitative finance. They report two weeks of intense work over Christmas. Their prize documents are candid, and their repository holds the original notebook, so I ran a line-by-line comparison against Henkel's public one. About 83% of the lines match. The differences come down to four edits.

One caution about that repository. The runnable scripts were later adapted to a European index dataset with a different target. Everything below comes from the file named as the original code, plus the documents.

### Edit one: shrink the network until it can barely memorise

![Layer widths drawn to scale: the public notebook with branches of 128, 64 and 32 units beside the runner-up with 32, 16, 8 and 8 units and 40 percent of units striped out by dropout](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-7.webp)

**What.** The numbers branch went from 128 and 64 units to 32, 16 and 8. The identity branch went from 32 to 8. The joining layer went from 64 to 16. Every layer got **dropout of 0.4**: during training, 40% of the units are switched off at random at each step, so no single unit can become a specialist in one historical accident. The regularisation penalties that appear in the code are set to zero.

Counting weights outside the stock lookup table, the public notebook has 16,461 parameters. The runner-up has 1,469, about eleven times fewer.

**Why it worked here.** The strongest input the team found, the last ten days' residual return, had a 9.1% correlation with the target. That sounds tiny, and in finance it is large. It means over 99% of the variation in the target is noise as far as that feature is concerned. A big network given noise will learn the noise.

The team justifies the size with a rule: the logarithm of the number of rows should be much larger than the number of degrees of freedom. The documents state this in opposite directions in the sentence and in the formula next to it. Their forum post settles it: parameters should be much fewer than the log of the data.

**Assessment.** Take the attitude, not the rule. Two years of about 1,800 stocks a day is close to a million rows, and the natural log of a million is 13.8. Their 11 inputs squeeze under that. Their 1,469 weights do not, and neither does a lookup table with ten numbers for every stock. By its own rule the winning model is oversized by a factor of a hundred. What the design really does is limit capacity *enough*, with dropout doing the rest.

### Edit two: train on the score, not on right and wrong

**What.** The public notebook learned with cross-entropy, the standard loss for yes-or-no questions. It asks whether the stock went up and does not care by how much. The team replaced it:

```python
def custom_objective(y_true, y_pred):
   x = y_true * (2 * y_pred - 1)
   return  100 -  (K.sum(x)/K.std(x))
```

Read it from the inside. `y_true` is now the actual ten-day return, not a yes or no. `2 * y_pred - 1` is the bet. So `x` is the profit on each row, and the loss is 100 minus total profit over the spread of profits. Lowering the loss raises something very like the competition score. The 100 is decoration that keeps the number positive. A later version adds 0.001 to the denominator to avoid dividing by zero.

**Why it worked here.** Cross-entropy treats a 0.1% move and a 20% move as equally important lessons. The score does not. More subtly, cross-entropy never tells the network that a wild stock is a bad place to put money. The Sharpe-shaped loss does, because a large bet on a wild stock inflates the denominator.

I tested that claim on made-up data. Each stock has a weak signal of the same strength and its own volatility, which the network can see. The same small network is trained twice, once with each loss.

```python
# The runner-up's loss against plain "up or down" cross-entropy, on made-up stocks.
import numpy as np, torch
torch.manual_seed(0); rng = np.random.default_rng(0)
DAYS, N = 1500, 200
vol  = np.exp(rng.normal(-3.2, 0.7, (DAYS, N)))        # each stock-day has its own volatility
sig  = rng.standard_normal((DAYS, N))                  # one weak predictive feature
mkt  = rng.standard_normal((DAYS, 1))                  # leftover common shock, hits every stock
ret  = 0.002 * sig + vol * (rng.standard_normal((DAYS, N)) + 0.15 * mkt)
X = np.stack([sig, (np.log(vol) + 3.2) / 0.7], -1)
cut = 1000
T = lambda a: torch.tensor(a, dtype=torch.float32)
Xtr, rtr = T(X[:cut].reshape(-1, 2)), T(ret[:cut].reshape(-1))

def bce(p, r):    return torch.nn.functional.binary_cross_entropy(p, (r > 0).float())
def sharpe(p, r): x = r * (2 * p - 1); return 100 - x.sum() / (x.std() + 0.001)

def day_score(conf, r): x = (conf * r).sum(1); return x.mean() / x.std()

for name, loss in (("cross-entropy", bce), ("sharpe loss", sharpe)):
    out = []
    for seed in range(5):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16),
                                  torch.nn.ReLU(), torch.nn.Linear(16, 1), torch.nn.Sigmoid())
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for ep in range(4):
            for b in torch.randperm(len(Xtr)).split(1024):
                opt.zero_grad(); loss(net(Xtr[b])[:, 0], rtr[b]).backward(); opt.step()
        with torch.no_grad(): c = (2 * net(T(X[cut:]))[..., 0] - 1).numpy()
        v = vol[cut:]; q = np.quantile(v, [.25, .75])
        out.append([day_score(c, ret[cut:]), np.abs(c[v < q[0]]).mean() / np.abs(c[v > q[1]]).mean()])
    m, s = np.mean(out, 0), np.std(out, 0)
    print(f"{name:14s} day score {m[0]:.3f} (sd {s[0]:.3f})   calm/wild position size {m[1]:.1f}x")
v = vol[cut:]
print("ideal 1/vol^2  day score %.3f" % day_score(sig[cut:]/v**2, ret[cut:]))
print("sign(signal)   day score %.3f" % day_score(np.sign(sig[cut:]), ret[cut:]))
```

```console
cross-entropy  day score 0.719 (sd 0.075)   calm/wild position size 6.6x
sharpe loss    day score 0.903 (sd 0.020)   calm/wild position size 17.5x
ideal 1/vol^2  day score 1.137
sign(signal)   day score 0.311
```

![Position size by volatility decile in the toy run: both losses bet less on wilder stocks, and the Sharpe loss falls to 4 percent of the calmest group's size against 10 percent for cross-entropy](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-8.webp)

Both networks learn to bet less on wild stocks. Cross-entropy does it by accident: when returns are noisy, "up or down" is closer to a coin flip, so the probability drifts to 0.5. The Sharpe loss does it on purpose and goes further, toward the textbook answer of sizing by one over variance. In this toy it is worth 0.72 against 0.90. Betting full size on every sign, which some competitors did, gets 0.31. The toy is built so that volatility matters a great deal and is visible to the model, so treat the direction as the finding, not the size.

**What the loss gets wrong.** There is a mismatch that the documents do not discuss.

![Two grids of stocks by days: on the left the training batch lights up scattered random cells, on the right the real score adds up whole day columns](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-9.webp)

The competition adds up all stocks *within a day*, then measures variation *between days*. The notebook splits rows at random and trains on Keras's default batches of 32. So `K.std(x)` measures variation between 32 unrelated stock-days. It punishes betting big on wild stocks. It cannot punish the other risk, that all your bets lose on the same day because they are secretly the same bet. The leader of the practice board, Vadim Nareyko, had spotted this. He suggested reshaping predictions into day-sized blocks and taking the deviation of the block sums. He also said that a differentiated Sharpe loss had not helped his boosted trees, and he used it only to decide when to stop training.

**Assessment.** This is the most transferable idea in the competition, and the team lists it as one of three things that set them apart. They published no ablation, so nobody can say how much of the 0.796 it earned. If you copy it, make each batch a set of complete days. That turns a per-bet risk penalty into a portfolio one, for the price of a custom data loader. Later contests in this series push the same idea further, and [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) is a good next stop for losses matched to a daily metric.

### Edit three: forget everything before 2015

**What.** One line drops all rows before January 1, 2015, leaving 2015 and 2016. The training data started in February 2007, so about four fifths of the history goes in the bin.

**Why it worked here.** Their words: a "financial system is structurally unstable, so one should operate only on the most recent data". Old data teaches relationships that may no longer hold, and 2008 in particular is full of extreme moves that dominate any loss based on returns. With a small model, two years of data was still plenty.

**Assessment.** Plausible, and widely shared: many documented entries dropped at least 2007 and 2008. But it is not settled. The disqualified 4th-place entry trained on everything. The 102nd-place entry trained *only* on 2007 to 2009 and spent weeks in the top ten. The unranked recap below found that models from periods with strong signals beat models from recent ones, even with a three- to four-year gap. The honest reading is that the training window is a bet on which past the future will resemble. Recency is a sensible default, not a law.

### Edit four: repair impossible prices

**What.** The raw data has errors such as a close twice the open. For each such row, the code compares both prices with the stock's own average and overwrites whichever is further away. When scoring its own validation, it also clips returns to the range −1 to 1, with a comment inherited from the public notebook: "get rid of outliers. Where do they come from??"

**Assessment.** Cheap and sensible, but incomplete. The repair fixes prices and leaves the return columns computed from them. The training returns are not clipped, although the Sharpe loss multiplies directly by them. It may be the first thing to fix if you rebuild this.

### What they tried and removed

The team trained XGBoost on the news and blended it with the network. Their report: "Ensembling current model with news model generated always the worst results." Their reasons for dropping news are noise, subjectivity of sentiment scores, misleading timing, and too many columns for a small model. They also did no hyperparameter tuning, built no new features, and used no ensemble.

Their recipe for someone who wants "90-95%" of the result is shorter still: the last two to three years of data, the Sharpe loss, one model, and four inputs, namely `returnsOpenPrevMktres10`, `volume`, `returnsOpenPrevRaw1` and `close`. They expect 0.6 to 0.8. One warning if you follow the PDF: its simplified list prints `returnsOpenNextMktres10`, which is the target itself. The slides have the correct name.

### Where the process was weak

The notebook validates on a random 25% of rows. Because targets span ten days, a random split puts almost the same outcome in both training and validation, which makes validation look better than it is. They also gave the model stock identities, which another competitor called "a deceptive feature": it lets the model learn that stock X usually rose in this period, and a random split will confirm it.

So why did it finish second? Partly because their other choices did not depend on validation. With no tuning, no feature search and one model, there was little for a misleading number to mislead. That is my reading, but it fits their own summary: "the past performance of algo has almost nothing to do with live evaluation". And partly, as the simulation shows, because second place in this contest is a place that several hundred models could have reached.

**Overall assessment.** The whole thing trains in under 20 minutes on four CPU cores. It outperformed teams that spent three months engineering lag features. The parts I would carry into real work are the loss and the refusal to tune. The parts I would not are the random split and the stock lookup table.

## 7th place, Yingge WAN: the one top-ten entry known to use news

Yingge WAN wrote no explanation, but a public notebook named "Plot model" scored 2.68766 on the live board of February 15, 2019, and that is exactly the score the board shows for the team. So it is one of the team's two live entries. Two cautions: the final 0.678 may belong to the other entry, and the version now visible stops after drawing the network diagram.

![Three news cards about one stock averaged into a single row and attached to its market data, while a stock with no news gets zeros](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-11.webp)

**What.** The data starts on January 1, 2015, the same date as second place. Cleaning is heavy: rows where the close is 1.5 times the open or half of it are dropped, returns beyond ±200% are dropped, two named stocks are removed, and many columns are clipped to their 2nd and 98th percentiles.

News is folded into the price table by averaging. All articles about a stock on a day become one row of mean sentiment, relevance, novelty and volume counts, article length, urgency, and a rough headline score from word frequencies. Stocks with no news that day get zeros. The market side adds per-stock average price and volume, a 7-day moving average and a 30-day exponential one.

The network is the public notebook with extra layers, dropout of 0.5 and extra normalisation, trained with cross-entropy on up or down.

**What the code really does.** The stock identity branch is dead. The loop that fills the code-to-number dictionary is commented out, so every stock maps to the same entry of a one-row lookup table. The network receives an identical embedding for all stocks, a constant. By accident, the notebook avoids the trap that second place walked into.

A second oddity goes the other way. The columns named `rolling_average_close_mean` are not rolling. They are the stock's average over the *whole* training period, so each training row knows a little about its own future. In live prediction the same formula would see different data, so the feature changes meaning.

**Assessment.** This is the best evidence that news did not make a top-ten finish impossible. It is not evidence that news helped, because there is no comparison without it. Set against second place, the pair shares a base notebook, a 2015 start and heavy dropout, and differs on news, loss and size. If the shared parts did the work, that would explain why both did well.

## The disqualified 4th place: Shannon

One entrant finished in the prize ranks and is missing from the final table. In September 2019, Shannon (Xianglong Tan) wrote in the forum that he finished 4th and was then disqualified because a company's name had appeared in his team name at some point. That is his account; I found no public reply. His archived scores agree with a strong run, including 8th in May. His notebook "The original 4th solution" matches the live board exactly, at 3.05926 in February. He also wrote a three-part explanation in Chinese on WeChat, which now sits behind a verification page I could not read, so this section relies on the code.

![A number line of returns with the zone from minus 30 to 0 percent labelled minus one, 0 to 30 percent labelled plus one, and everything beyond 30 percent labelled zero](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-10.webp)

**What.** Price data only, the same 11 columns, all years from 2007. Three things differ from the public notebook:

- **Labels are −1, 0 or +1.** Any ten-day return beyond ±30% becomes 0, treated as an error or an event nobody could predict. The rest becomes its sign.
- **The output is a tanh**, which already lives between −1 and +1, so the network emits a bet directly. The loss is mean absolute error against the label.
- **Nothing is held out.** The validation fraction is set to zero, and training runs for a fixed four epochs. Dropout is 0.5 throughout, on layers of 32, 32, 128 and 64 units.

**Why it worked here.** Zeroing extreme returns is an elegant fix for the outlier problem. In second place's notebook a bad 900% return multiplies straight into the loss. Here it votes for "no bet". Training on every row makes sense once you have decided on the recipe: the most recent months are the most valuable, and holding them out has a cost.

Mean absolute error has a side effect. The best constant answer to a mix of −1 and +1 labels is the *majority* label, not the average. In principle that pushes bets toward full size, while dropout and only four epochs pull them back.

**Assessment.** With second place, this makes two prize-level results from one small, price-only, heavily regularised network with different losses and opposite views on history. That is the strongest hint in the public record about what mattered: restraint, more than any single trick. The cost of the no-validation approach is that you must stop experimenting. You no longer have any way to tell whether a change helped.

## 24th place, JonnydosSantos: the consistent one

JonnydosSantos (0.620) was singled out by other competitors for doing well on both the practice and the live boards. The same handle later finished 5th in [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) with what I called the most careful pipeline there. No code was published here, but his forum posts add up to a method.

- **Bet sizing after the model.** He adjusted predicted probabilities by a lagged price momentum score, using a power law with an exponent of 3 as the best setting, then adjusted for each stock's historical volatility. He reports that the volatility step "gave an improvement on score".
- **Sector ranking tested and rejected.** He tried ranking within sectors and found it worse than the momentum adjustment.
- **News as a hedge.** One of his two entries included news "in the spirit of the competition", and it "scored much less" on the practice board. News averaged across sectors improved his training validation and lowered the leaderboard.
- **Years as a hedge.** His best market models excluded 2007 and 2008. He considered including those years in one of the two entries in case 2019 turned volatile.

**Assessment.** The valuable part is structure. A forecast and a position are separate things, and he worked on both. Dividing by volatility after the model is the hand-made version of what second place's loss learns inside it, and it is easier to inspect. Using two final entries as deliberate hedges, instead of two copies of the best score, is good practice in any live-scored contest.

## From forecast to bet: four ways to size positions

Several other competitors put their effort in the same place. The pictures below apply four of their rules to one set of example forecasts.

![The same ten example forecasts turned into four different books: raw, volatile stocks set to zero, long only on the top fifth, and evenly spaced ranks](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-13.webp)

**Zero the wild ones (143rd, Stephen Smith, 0.551).** Smith's blog post is the clearest long-form account outside the prize documents. He used an Extra Trees model, a relative of the random forest that picks split points at random. He sorted stocks by the standard deviation of their returns and set the most volatile to zero. Neural networks did not converge for him. News "never seemed to contribute much". He also wrapped his code in defensive checks, since a crash on some unseen day in May would have ended his run. *Assessment:* the crudest form of volatility control and very robust. A hard cut wastes a good forecast on a wild stock, but it cannot be broken by a bad volatility estimate.

**Long only, top 20% (132nd, Davut Polat's team rda, 0.556).** They bought the top fifth and set the rest to zero, no shorts, no news, one week of work. The team expected a rising 2019, reasoned that shorts would hurt a simple model, and found the middle of the forecast range noisy. They held 3rd or 4th for much of the spring. Then came the May 2019 trade-war sell-off, and they fell. *Assessment:* a hidden market bet. The target is market-residualised, so in theory direction should not matter, but a one-sided book keeps whatever the residualisation fails to remove. A long and short book was insurance they chose not to buy.

**Ranks inside sectors (545th, markmipt, 0.311).** Predictions became evenly spaced ranks from 0 to 1, then each stock's sector average was subtracted, with sectors read from the news topic codes. He reports the ranking step helped a lot and the sector step a little. He reached 0.76 on the practice board. *Assessment:* a sound professional idea, and one of the few real uses of the news table. The final rank is a reminder that sound ideas also lose over thirteen bets.

**Stretch the probabilities (235th, Trainer Brock, 0.511).** His LightGBM predicted up or down with news left out. Its probabilities huddled around 0.5, so he applied, per day,

$$c = \tanh\big(7\,(p - \bar{p})\big) + \bar{p}$$

where $p$ is the day's vector of probabilities and $\bar{p}$ its average. He reports about +0.05 on both validation and the practice board.

![Before and after histograms of 1,800 simulated bets: a narrow hump around zero becomes a wide, nearly flat spread reaching past plus and minus one](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-12.webp)

He worked out why. The factor 7 roughly matches the spread of his probabilities, so the formula turns a bell-shaped hump into a nearly flat distribution. In my simulated example some bets land beyond ±1, which the rules do not accept, so clip the result. Using ranks gave the same gain. Remember that scaling alone cannot change the score, so the benefit comes from the change of *shape*: the most extreme forecasts lose their outsized share. Raising the values to the 7th power helped validation and hurt the leaderboard.

His other two choices are just as useful. He trained only on stocks in the tradable universe, and he **weighted each row by the size of its return**, so that a 20% move counts for more than a 0.005% one. *Assessment:* return weighting is half of the Sharpe loss, available in any boosting library with one argument. It fixes the numerator. It does nothing about risk, so pair it with volatility scaling.

## The news: what everyone measured

This contest was named for its news data. Here is what people who measured its value reported.

| Entrant (final rank) | What they tried | Reported effect |
| --- | --- | --- |
| U Technology (2) | XGBoost on news, blended in | "always the worst results" |
| JonnydosSantos (24) | news in one of two entries, sector averages | better validation, lower leaderboard |
| Silvernine (47) | correlation of news columns with target | no strong correlation, dropped |
| Felipe Loque (75) | news in XGBoost | "not so relevant" |
| StephenSmith (143) | news in Extra Trees | never contributed much |
| Naveen Asaithambi (191) | earnings and analyst headlines, strong sentiment only | best entry had no news |
| CoreyJamesLevinson (210) | news aggregates | +0.06 validation, −0.1 leaderboard |
| Trainer Brock (235) | CNN on headlines with the company name masked | no predictive power |
| manaz (253) | news only | close to 0.3 alone, small gain on top of prices |
| bobutis (483) | hand-picked event types | did not help |
| markmipt (545) | one news idea | about +0.01 |
| Ivan Klenovskiy (unranked) | topic analysis, not submitted | about +0.02 on average |

The best way to read this is that news alone carried some signal, but almost nothing beyond what prices already held. A competitor compared 0.3 for news alone with above 0.4 for simply betting on the last ten days' residual return.

![A one-day clock: news during the session is already in the price, news after 22:00 is not visible to the model, and the ten-day return starts at the next open](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-3.webp)

Four reasons came up repeatedly:

1. **The clock.** You see data until 22:00 UTC, and the return you are scored on starts at the next open. News during the session has already moved the price. News that arrives overnight, which matters most, is not shown to you.
2. **The horizon.** News tends to act in minutes or hours. Ten trading days later, its effect is buried in everything else.
3. **Backward-looking stories.** Many articles explain a move that already happened, such as "shares jump 15% on earnings". One competitor plotted this and concluded that it is easier to predict the news from the stock than the stock from the news.
4. **Sparse coverage.** One competitor counted news for only about 20% of stocks on a prediction day. A feature that is blank for four stocks in five adds uneven bets, and uneven bets raise the denominator.

### Teams that got something out of it anyway

**The clusters (153rd, mera_research, 0.549).** This team grouped companies by how often they appear *in the same article*. For each stock it then computed the average of each feature over the rest of its group: how are my relatives doing today? The features ranked high in LightGBM importance, though the team ran out of time to measure the effect on score. **Assessment:** the most original use of news here. It treats articles as a map of business relationships, not as opinions. That map changes slowly, so it survives the ten-day horizon that kills sentiment.

**Sectors and regions (226th, RunningWolf, 0.514; 483rd, bobutis, 0.357).** Topic codes reveal a company's industry and country. RunningWolf subtracted group averages from features, by news-derived industry or by return clusters, and reports a significant boost. bobutis shrank the day's average bet to about 5% of its original value, leaving a nearly balanced long and short book, and reports steady gains in validation and leaderboard. His best model then needed only two inputs, the previous 1-day and 10-day returns.

**Careful plumbing (191st, Naveen Asaithambi, 0.530).** He kept only stories that were relevant and strongly positive or negative (0.6 and above), and separated earnings previews from analyst rating changes. He also documented two bugs found in many public notebooks. Joining news to trading days silently deletes all weekend and holiday news. And moving averages of news must be computed on a full calendar, or a "5-day average" becomes an average over the last five days that happened to have a story.

**Two models, one per case (99th, Emily_Yao, 0.564).** One LightGBM was trained on price and news columns together, another on prices only. At prediction time stocks with a story used the first and the rest used the second. **Assessment:** a clean answer to sparse coverage. It stops the model from treating "no news" as "sentiment zero". The random validation split leaves the size of the gain unknown.

## The rest of the field, entry by entry

Scores are final private scores. "Live-confirmed" means the notebook's listed score equals one the archived board shows for that team, so at least one version was scored live. The visible version may be a later edit.

**47th, Silvernine (0.598, live-confirmed).** A two-layer network of 32 units each, mean squared error on the raw return, and only three inputs, all 10-day returns. It drops rows beyond the 2nd and 98th percentiles of the raw returns and the target, splits by time with a **30-day gap**, then bets exactly +1 or −1 on the sign. At prediction time it refits the scaler on each day's stocks. That looks like a slip, but it turns the inputs into "compared with other stocks today", which is arguably what you want. *Assessment:* the cleanest validation among the neural entries. Full-size sign bets should be costly according to my toy above, and it still took 47th.

**71st, Wilmer Henao, team "Sofia Vergara" (0.578).** The public network plus a small LSTM over ten consecutive rows of the previous day's residual return, from 2015. The code prepares 22 news averages, then sets the list of news features to empty. *Assessment:* the rows are split at random before the windows are cut, so the ten rows are ten arbitrary stock-days, not ten days of one stock. The recurrent branch could only have seen noise, and the base network carried the result.

**75th, Felipe Loque (0.574).** One XGBoost model, his first competition. No further detail was published.

**89th, xiao-xiao (0.568, live-confirmed).** The most copied tree notebook: XGBoost with 250 trees of depth 8 at a learning rate of 0.1, on prices plus daily news averages, and a random split. It also uses the stock code as an ordinary number. *Assessment:* every choice is a default, and it won silver. That says a lot about how flat the skill curve was.

**102nd, Chris Hemmens (0.563).** The most entertaining entry. A finance PhD who had just learned Python, he noticed his models did poorly on the practice data and decided to be different on purpose. He trained a **linear regression only on 2007 to 2009**, so that it "might win" if the economy crashed. Inputs were standardised volume, two 10-day returns and their products. His rank ran 8, 7, 4, 7 through spring, dropped to 329 in early June, and ended at 102. *Assessment:* a rational tournament strategy. If prizes go to the extremes, a different bet is worth more than a slightly better version of everyone's bet.

**111th, CharlesLandau (0.561, live-confirmed).** The public network with sigmoid layers of 512, 256, 128 and 64, plus news averages. He engineered two neat ratios: where in the article the company is first mentioned, and what share of the words concern it. He logged his versions openly: 0.609 on the practice board for the baseline, 0.602 for the first attempt to improve it. *Assessment:* the bigger version finished well below the smaller second-place one, though several choices differ, so width alone cannot be blamed.

**117th, yuusha_aaaaa, team kakapo2 (0.560, live-confirmed).** The best-engineered public code, with tests. Of the two final entries, one is a PyTorch network (128, 64, 16, dropout 0.4) on normalised lags of up to 14 days with news removed, from 2010. The other is a LightGBM with 2,500 leaves on news features, without headline and subject text. The confirmed entry is the news one. Both use time-ordered validation. *Assessment:* he hedged across model family *and* data source, which is the right use of two slots.

**119th, oriormeir (0.559).** XGBoost with 200 trees on prices plus averaged news from 2009, trained on everything without validation. His notebook unfolds articles so that each mentioned company gets its own row, where many public notebooks kept only the first code in the list. *Assessment:* a small correctness fix that more teams needed.

**156th, Harshit Sheoran (0.546, live-confirmed).** Five shuffled folds of paired LightGBMs with about 2,500 leaves. Two bugs in the public version: only the last fold's models survive the loop, and training inputs are rescaled while live inputs are not, because that line is commented out. *Assessment:* a model fed inputs on the wrong scale still beat three quarters of the ranked field. If you needed one exhibit for the noise argument, use this one.

**173rd, redshellspy, team gravity (0.538, live-confirmed).** The only formal writeup, a few lines long and honest: "I think that I was lucky." The notebook is better than that. It drops 2007 and 2008, then trains four XGBoost models of depth 7 on data up to the end of 2011, 2012, 2013 and 2014, and averages them.

![Two calendar strips: a random split mixes validation days into training so ten-day labels overlap, and a time split leaves a two-month gap between training and validation](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-14.webp)

Each model is validated only on later data, with a **two-month gap** so no ten-day target straddles the border. *Assessment:* this is the validation design to copy. Its weakness is the last step. None of the four models is ever trained on 2015 or 2016, the freshest data available, because no final refit was done.

**180th, FabienDaniel (0.534).** LightGBM trained with absolute error on the return itself, 51 leaves, a slow learning rate of 0.01, and an evaluation function that computes the competition score by day. Features include returns over extra horizons (3, 5, 7 and 12 days) and lag statistics over 7, 14 and 21 days, from 2009. *Assessment:* a well-structured tutorial, and an example of monitoring the real metric while training on something smoother.

**185th, Sushant Rao (0.532, live-confirmed).** The public network with its layers swapped for LSTMs of 128 and 256 units, plus news aggregates and an 80/20 time split. *Assessment:* the sequence length is one, so there is no sequence. An LSTM fed one step is an expensive dense layer.

**193rd, ChriS (0.530).** LightGBM of depth 10 on prices and averaged news, joined by company name instead of stock code. *Assessment:* another default recipe, about 0.02 short of a silver medal.

**210th, CoreyJamesLevinson (0.519, live-confirmed).** The most generous forum contributor. His best entry fed three LightGBM variants (standard, DART and GOSS) and a GRU network into a logistic regression. It scored 0.519. The GRU alone, tuned toward the practice board, scored 0.395. He blames validating on a single year. *Assessment:* blending helped, but the diversity was in algorithms while every model shared the same data and the same validation mistake.

**251st, m-nagao (0.499, live-confirmed).** The only documented attempt at **learning during live scoring**. Each day the notebook waits ten days for the outcome of an old prediction, then refits the LightGBM leaf values on that day's stocks. *Assessment:* the right idea, years early. But it refits on one day at a time, and one day of stocks is one noisy market outcome. The outcome it learns from is also the raw return, not the residualised one being scored. Later winners retrained at intervals on a growing history, as in [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions).

**379th, ReLU Systems (0.412).** First on the practice board with about 0.9. Vadim Nareyko and Yury Zelensky used a LightGBM classifier on data from 2010, fast lag features, and a filter that zeroes bets on stocks whose recent returns are too volatile relative to their trend. They tuned with five folds but chose the final entries differently: they picked "not good models in the average but the best models for specific periods", because an average model would land in the middle of the board. *Assessment:* a clear-eyed gamble that lost. It is the same reasoning as Hemmens, and the pair shows both outcomes.

**621st, Steliyan Georgiev (0.225).** An LSTM entry whose advice was better than its rank: never use stock identity as a feature, always split by time, and after tuning, retrain on everything for the number of rounds you found.

**Unranked, Ivan Klenovskiy.** A detailed recap posted the day after the freeze. XGBoost, no news. He tested the whole procedure year by year, training on two years and trading the next. He then tried five ways to cut volatility, including dividing bets by each stock's volatility and by predictions from quantile models. Classical portfolio optimisation with a covariance matrix gave a decent local boost but could not finish within the kernel limits. His finding that small choices swing the score by 0.1 to 0.2 in some years is the noise floor again, seen from inside one model.

## What the live months did to the leaderboard

Stage 2 was rescored about every two weeks, and a competitor archived eight of those boards.

![Line chart of best and median scores across nine boards, falling from 5.7 and 1.8 in February to 1.0 and 0.45 in the final](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-4.webp)

The first board covered about twelve trading days. The best score was 5.66 and the median 1.79, which by the usual conversion would be an annual Sharpe of 9 for an average hobbyist. Every update pulled the numbers down, and the final median was 0.45. Nothing broke. The early weeks were good for the momentum-style bets nearly everyone held, and few days make for wild ratios.

![Rank chart for four teams over nine updates: Renjie Qian rises to first and stays, U Technology climbs to second, acheshkov jumps from 258th to 2nd to 9th, Chris Hemmens falls from 4th to 329th and recovers to 102nd](/imgs/blogs/kaggle-two-sigma-news-stock-movements-solutions-5.webp)

Matching team names across boards, the rank correlation between the first live board and the final one is 0.73, and it is still only 0.83 between early June and the final. So even late in the window, positions were moving a lot. Between June 4 and the final, Hemmens went from 329th to 102nd.

## How to validate for a game like this

Many competitors reported the same frustration: whenever local validation improved, the leaderboard dropped. One thread shows local scores of 0.33, 0.41, 0.43 and 0.49 mapping to leaderboard scores of 0.64, 0.54, 0.57 and 0.54. Combining the better posts gives a workable procedure:

1. **Split by time, and leave a gap.** At least ten trading days, plus the length of your longest rolling feature. One competitor, marketneutral, explained in October 2018 that overlapping targets make a random split "significantly over optimistic", and most public notebooks kept using one anyway.
2. **Use many periods.** Brock scored consecutive half-years from 2009 on. A half-year is also the length of the live window, so the spread across those folds tells you how much luck the real result will contain.
3. **Accept changes that win in most periods**, not the ones that win on average because of one great year.
4. **Score with the real metric, by day.** Two models with the same accuracy can have very different Sharpe ratios.
5. **Refit on everything** when you are done choosing.
6. **Treat the practice board as one more fold.** It is 2017 and 2018, nothing special.

[Jane Street's 2020 competition](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) shows the mature version of steps 1 and 2, purged group cross-validation.

## What did not work

- **Adding news to a good price model.** See the table above. Gains were 0.01 to 0.02 at best, losses up to 0.1.
- **Chasing the practice board.** Its leader finished 379th. Levinson's entry at about 0.70 there ended at 0.39.
- **Recurrent networks.** Several were tried, some without a real sequence. None of the documented ones beat the plain small network.
- **Stock identity as a feature.** It looks excellent under random validation and encodes the past.
- **Naive ensembling.** Second place found it harmful, and Levinson saw an average of several 0.64 models score 0.31 on the practice board. The cause was never established.
- **Swinging harder at strong forecasts.** The 7th-power transform improved validation and failed on the board.
- **One-sided books.** They looked great until the market turned in May.

## What transfers to a real desk, and what does not

**Transfers: the loss.** Training on something close to the thing you are paid for is worth the trouble. Build batches from whole days.

**Transfers: sizing by risk.** The 24th and 143rd places, the practice-board leader and Klenovskiy all reduced bets on volatile stocks, and second place's loss learned to do it. It is the closest thing to a consensus in the record.

**Transfers: fewer decisions.** Each choice you make on noisy validation is a chance to be fooled. The best documented entry made very few.

**Does not transfer: the scores.** An annual Sharpe of 4 with no costs, no market impact, free shorting and more than a thousand positions is a statement about the game. Second place's authors make the point themselves: past performance has almost nothing to do with live results.

**Does not transfer: the momentum signal as given.** Several competitors found the ten-day residual return suspiciously strong. One simple strategy on that column scored above 0.4, and a forum user who rebuilt the dataset from his own price data reported a score near zero for a similar regression. One theory is that the residualisation itself leaves a predictable trace. Nobody settled it. If a public dataset gives you an effect you cannot reproduce from raw prices, assume that the dataset is the source.

**Does not transfer: the verdict on news.** This contest showed that daily averages of pre-computed sentiment do not help a ten-day forecast starting at the next open. It says nothing about reacting to a headline within seconds, reading the full text, or using language models that did not exist in 2018. A fund also judges a signal differently. As RunningWolf argued, a news-only model scoring 0.3 could be worth more to Two Sigma than a price model scoring 0.8, because the firm already has the price signals.

## When to reach for each idea, and when not to

Reach for a **Sharpe-shaped loss** when your score is a portfolio ratio and the model is a neural network. Skip it for boosted trees at first; weight rows by return size and divide by volatility instead.

Reach for a **very small network with heavy dropout** when the best feature has a single-digit correlation with the target. Do not reach for it when signal is strong and structured, as in [Optiver's realised volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions), where capacity pays.

Reach for a **short training window** when you can name what changed in the market. Do not use it just because a prize-winner did.

Reach for **alternative data** such as news only after a price-only baseline is frozen, and keep it only if it wins in most periods. And if a leaderboard rests on thirteen independent bets, read the ideas and the code, and give the ranks very little weight.

## References

Ranks and scores come from Kaggle's final private leaderboard, interim scores from a competitor's archive of the live boards, and method details from the teams' own code, documents and posts.

**Competition**

- [Competition overview](https://www.kaggle.com/competitions/two-sigma-financial-news)
- [Host welcome and rules on look-ahead](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/66804)
- [Metric ceiling and Qian's note on annualising](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/70373)
- [First rescore complete](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/80635)
- [Archived live leaderboards](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/83895)
- [Post-competition thoughts](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/102914)
- [Final rescore and the disqualification post](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/102903)
- [Validation strategy thread](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/69673)
- [Local CV against public LB](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/68473)
- [Improving CV lowers LB](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/72354)
- [Are news working?](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/72708)
- [Results using only news](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/73327)
- [Market-residualised returns](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/74048)
- [Blending models](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/71461)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 2nd | U Technology | [code and documents](https://github.com/wonabru/kaggle-two-sigma-winner) |
| 7th | Yingge WAN | [notebook](https://www.kaggle.com/code/gracewan/plot-model) |
| 4th, then disqualified | Shannon | [notebook](https://www.kaggle.com/code/xianglong/the-original-4th-solution) · [links to WeChat articles](https://github.com/XianglongTan/Two-Sigma-Using-News-to-Predict-Stock-Movements-4th-solution) |
| 24th, 235th, 545th | JonnydosSantos, Trainer Brock, markmipt | [post-processing thread](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77167) |
| 47th | Silvernine | [notebook](https://www.kaggle.com/code/silvernine/very-simple-nn-model-market-data-only) |
| 71st | Sofia Vergara | [code](https://github.com/wilmerhenao/NLP-EMBEDDING-LSTM) |
| 89th | xiao | [notebook](https://www.kaggle.com/code/alluxia/lb-0-6326-tuned-xgboost-baseline) |
| 99th | Emily_Yao | [notebook](https://www.kaggle.com/code/emily2008/two-sigma-stock-news-market) |
| 111th | CharlesLandau | [notebook](https://www.kaggle.com/code/charleslandau/iterative-approach) |
| 117th | kakapo2 | [code](https://github.com/tssfwriter/kaggle-two-sigma-financial-news) |
| 119th | oriormeir | [notebook](https://www.kaggle.com/code/oriormeir/xgboost-2-market-news) |
| 143rd | StephenSmith | [blog post](https://smist08.wordpress.com/2019/08/16/playing-the-kaggle-two-sigma-challenge-2018-2019/) |
| 153rd, 191st, 226th, 483rd | mera_research, Naveen Asaithambi, RunningWolf, bobutis | [news brainstorm thread](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77150) |
| 156th | Harshit Sheoran | [notebook](https://www.kaggle.com/code/harshitsheoran/5-split-lgbm-fe) |
| 173rd | gravity | [discussion](https://www.kaggle.com/competitions/two-sigma-financial-news/writeups/gravity-175th-place-solution) · [notebook](https://www.kaggle.com/code/suchith0312/multiple-time-based-validation-try-xgb) |
| 180th | FabienDaniel | [notebook](https://www.kaggle.com/code/fabiendaniel/my-2cents-to-2sigma) |
| 185th | Sushant Rao | [notebook](https://www.kaggle.com/code/raosushant/lstm-model-with-market-and-news-data) |
| 193rd | ChriS | [notebook](https://www.kaggle.com/code/chrisiew/kerneldd5874fb16) |
| 210th | CoreyJamesLevinson | [notebook](https://www.kaggle.com/code/returnofsputnik/fulltimeseriesvalid-lstm-lgbm-goss-dart-v2) |
| 251st | m-nagao | [notebook](https://www.kaggle.com/code/mnagao/lightgbm-with-online-training) |
| 379th | ReLU Systems | [Q&A thread](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77019) · [volatility filter notebook](https://www.kaggle.com/code/nareyko/conservative-model-universe-negative) |
| 621st | Steliyan Georgiev | [0.7 tier thread](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/75585) |
| Unranked | Ivan Klenovskiy | [recap](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77093) |

**Code and earlier work**

- [Market Data NN Baseline (Christof Henkel)](https://www.kaggle.com/code/christofhenkel/market-data-nn-baseline)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [JPX Tokyo Stock Exchange Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
