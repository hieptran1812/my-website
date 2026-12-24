---
title: "Kaggle MITSUI Commodity Prediction: 12 writeups, and a forecast that never changed"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Every published solution from Kaggle's MITSUI&CO. Commodity Prediction Challenge: how the 424 daily targets and the consistency score work, what ranks 5, 6, 7, 8 and 10 built, why three medal-winning entries submitted the same ranking every day, and simulations that show how much of the final order luck can explain."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "commodities", "time-series", "ranking-loss", "covariance-shrinkage", "lightgbm", "online-learning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 35
---

> **TL;DR.** MITSUI&CO. asked for a daily ranking of 424 commodity-related returns and scored entries on how consistently good that ranking was. Submissions closed on October 6, 2025. The final score came from live market days up to January 16, 2026. Ranks 1 to 4 published nothing, so **how the contest was won is unknown**. We found 12 writeups, the best at rank 5, and all are covered here. Three of them (ranks 10, 26 and 89) submitted **the same ranking every single day** and still won medals, one of them with prize money. Our simulations suggest that luck alone could spread scores almost as widely as the real leaderboard. **The lesson:** before you credit a model, find out what a forecast that ignores the market would have scored.

![Histogram of 1,126 final scores centred near zero, with markers for the constant forecast at 0.388, rank 10 at 0.480, rank 5 at 0.532 and rank 1 at 0.638](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-1.webp)

The picture above holds most of the story. Final scores run from -0.55 to 0.64 and pile up around zero: 606 teams finished above zero and 520 below. The marker at 0.388 is one line of code that averages the past and never looks at a price again. It beat 92% of the field.

This is a competition post in our series on Kaggle market contests. The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) explains live phases and the family of metrics.

## The game in plain language

Mitsui is a Japanese trading house. It buys, ships and sells metals, energy and food, so it cares about how commodity prices move relative to each other. If copper is about to do better than zinc, that is useful even when nobody knows whether both will rise or fall.

The contest turned this into 424 numbers per day, called targets. Four of them are the return of a single asset. The other 420 are the return of one asset minus the return of another, which is called a spread.

![Two made-up price lines with the forecast made on day t and the return measured from day t+1 to t+3, giving a target of +0.0299](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-2.webp)

Each target has a lag of 1, 2, 3 or 4 days, meaning how long the return is measured for. The [host's example code](https://www.kaggle.com/code/sohier/mitsui-target-calculation-example) shows a detail that is easy to miss: the clock starts tomorrow. A forecast made on day t with lag 2 covers the move from the close of day t+1 to the close of day t+3.

Here is one with made-up prices. Asset A goes from 100 to 102, a log return of +0.0198. Asset B goes from 50 to 49.5, a log return of -0.0101. The target is 0.0198 + 0.0101 = +0.0299.

The rules set by the host:

- **Code contest.** You submit a notebook, not predictions. Kaggle runs it with the internet off, for up to 8 hours in training and 9 hours in the live phase.
- **One day at a time.** An API hands the notebook one day of prices, waits for 424 numbers, then moves on.
- **Known answers come back late.** Each day the API also hands over the newest true labels. They arrive as four files, one per lag.
- **Prizes.** 100,000 USD in total: 20,000 for first, 10,000 each for second and third, 5,000 each for ranks 4 to 15.

## The metric, with a worked number

The score has two steps, and the [metric code](https://www.kaggle.com/code/metric/mitsui-co-commodity-prediction-metric) is public.

**Step 1: score each day.** Rank the 424 forecasts, rank the 424 true values, and take the correlation of the two sets of ranks. This is the Spearman correlation. It is 1 for a perfect order, 0 for no relation and -1 for a perfectly backwards order. Size does not matter: a forecast of 0.001 and a forecast of 1,000 are the same if they sit at the same rank.

A tiny example with five targets. The true ranks are 4, 2, 5, 3, 1 and our ranks are 5, 3, 4, 2, 1. Four of the five ranks are off by one place, and the correlation is 0.80. Real daily values here are far smaller, often a few hundredths.

**Step 2: reward consistency.** Average the daily correlations over all scored days, then divide by their standard deviation, which measures how much they jump around.

$$
\text{score} = \frac{\text{mean of daily correlations}}{\text{standard deviation of daily correlations}}
$$

![Two sets of five daily correlations with the same average of 0.10: the jumpy set scores 0.71 and the steady set scores 3.16](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-3.webp)

Take five days at 0.30, 0.10, -0.10, 0.20 and 0.00. The mean is 0.10, the standard deviation is 0.141, and the score is 0.71. Now take 0.15, 0.10, 0.05, 0.10 and 0.10. The mean is still 0.10, but the standard deviation drops to 0.032 and the score rises to 3.16. Same skill on average, more than four times the score.

Finance people will recognise a Sharpe ratio. The difference is that this one is built from correlations, not from money. A score of 0.5 here is not a trading Sharpe of 0.5, because no profit is measured and no cost is charged.

One [forum thread](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/607739) argued that dividing by the standard deviation is a poor way to reward consistency, since a forecast that is weak but steady can outscore one that is strong but uneven. Several solutions below lean on exactly that. The series post on [metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses) covers how other contests handled the same problem.

## The data

`train.csv` holds 1,917 days and 557 columns of prices and volumes. A [public overview notebook](https://www.kaggle.com/code/negoto/mitsui-dataset-overview-visualization) matched the gold fund GLD to public data and dated it from January 2, 2018 to May 23, 2025.

| Source | What it holds |
| --- | --- |
| LME (London Metal Exchange) | Closing prices of aluminium, copper, lead and zinc |
| JPX (Japan Exchange Group) | Six commodity futures, including gold and platinum |
| US stocks | 95 stocks and funds, with prices and volumes |
| FX | 38 currency pairs built from 10 currencies |

Three facts about this data shape everything that follows.

**Six assets are everywhere.** The same author [showed](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/591643) that all 420 spreads contain at least one of six "hub" assets: gold futures, platinum futures, aluminium, copper, lead and zinc. If copper jumps, every spread containing copper moves together. So 424 targets do not mean 424 independent chances to be right. A daily score is really decided by a handful of big moves.

**Days overlap.** A 4-day return starting today shares three of its four days with the one starting tomorrow. Neighbouring labels are partly the same event.

**The raw count of days is small.** With 557 columns and 1,917 rows, a flexible model can easily memorise the past.

There is also some dirt. A US stock in four of the targets was [delisted](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/606650). The host kept those targets in the file and ignored them when scoring. Holidays differ between exchanges, so gaps are common, and each team had to choose how to fill them.

## Validation and the shake-up

![Timeline from January 2018 to January 2026 showing the training data, the public test copied from its last 90 days, the October 6 deadline and the scored live period](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-4.webp)

The public leaderboard was meaningless by design. Its test set was a copy of the last 90 days of the training file, so anyone could submit the true answers. The host said so on the data page. What counted was the period after October 6, 2025, about 73 trading days by the 97th-place team's count.

That left teams with their own validation, and a hard question: how long does a test need to be before the score means something?

### The baseline everyone should have run

In September 2025, Victor Shlepov posted a [simple test](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/608827). Compute the average of each target over days 0 to 1826. Use those 424 averages as the forecast for every later day. Score it on 90-day windows.

The average score was 0.2918 with a standard deviation of 0.0880, over 45 windows taken from days 1827 to 1960. A commenter pointed out the catch: the windows overlap almost completely, so they are closer to one and a half samples than to 45. Still, the message was clear weeks before the deadline. A forecast with no model could plausibly score 0.4 or more.

### How big is luck here?

Another participant, paperxd, [scored half a million random submissions](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/599772). The average was zero, the standard deviation 0.107 and the best 0.55. That fits theory: with 90 independent days, the expected spread is one over the square root of 90, or 0.105.

But that test draws a fresh random forecast each day. Many real entries do nothing like that. Their ranking hardly changes from one day to the next. A fixed ranking that happens to be long copper will be right on many days in a row if copper is having a good month, because of the hubs and the overlapping days.

We simulated both cases. The code appears in the rank 10 section below.

![Spread of scores: 0.111 for a new random forecast each day, 0.214 for one random ranking kept fixed, and 0.270 for the 1,126 real scores](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-5.webp)

A fresh random forecast gave a spread of 0.111, matching paperxd. One random ranking held fixed for 90 days gave 0.214, almost twice as much. The real leaderboard has a spread of 0.270.

So most of the width of the real leaderboard is what you would expect from useless but stubborn forecasts. Take it one step further. If 1,126 teams each drew from a bell curve with a spread of 0.214, the luckiest would land near 0.69. The winner scored 0.638. This does **not** show that the winner was lucky. Our simulated market is a rough copy, many entries were duplicates of public notebooks, and the winner may have had real skill. It shows that the score alone cannot tell the two apart.

The other market contests in this series have their own version of this problem, collected in [cross-validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up).

### The scores moved while nobody touched the code

Notebooks were frozen on October 6. Kaggle re-ran them as new data arrived and updated the leaderboard. The same frozen code gave very different readings.

![Score paths over three leaderboard readings for four teams; the 89th-place team rises from -0.273 to 0.387](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-16.webp)

The 89th-place entry went from -0.273 to 0.171 to 0.387. Its forecast was identical on every day of the contest, so all of that movement came from the market. In a [thread on stable scores](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668552), the 186th-place finisher reported -0.31, -0.099 and 0.293. Muurur, who finished 14th without a writeup, reported 0.2, 0.42 and 0.45 and was pleased to be "consistently positive".

The practical rule: if a fixed forecast can move by 0.66 between readings, a change of 0.1 in your own validation is not evidence of anything.

### Validation can point the wrong way

The [97th-place writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/97th-place-solution) by Morim is the most honest look at this. He built 10 time-ordered folds of 73 days, matching the live period, and published every fold for both of his final entries.

![Fold scores for the two entries of the 97th-place team: the first averages 0.304 and ends at 0.242, the second averages 0.194 and ends at 0.385](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-15.webp)

Submission 1 averaged 0.304 in validation and scored 0.242 live. Submission 2 averaged 0.194 and scored 0.385. The weaker one won. Single folds ran from -0.150 to 0.671. Validation was done properly here. It just could not resolve a difference of 0.11 with folds that short.

## How it was won: what is known and what is not

| Rank | Team | Score | Writeup |
| --- | --- | --- | --- |
| 1 | anonemaus | 0.63834 | none |
| 2 | m1ngka1 | 0.61027 | none |
| 3 | AYUSH KHAIRE | 0.60229 | none |
| 4 | Head of Meme Trading | 0.54176 | none |
| 5 | ZLF | 0.53231 | [yes](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/zlf-solution-of-the-mitsui-commodity-predict) |
| 6 | Poidenko Artem | 0.51444 | [yes](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/artem777-in-mitsui-6th-Place) |
| 7 | Tatru | 0.50632 | [yes](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/tatru-in-mitsui-and-co-commodity-prediction) |
| 8 | honkai01031227 | 0.49066 | [yes](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/transformer-based-solution) |
| 9 | pixavor | 0.48792 | none |
| 10 | miguel perez | 0.47974 | [forum post](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668589) |

Ranks and scores come from the final private leaderboard. Its verified flag is set, and Kaggle's [closing post](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/669343) counts 1,126 teams. The competition record lists 1,711 teams. The page does not explain the gap, though the same post says some teams were disqualified.

**The winning method has not been published.** We read all of the forum threads we could retrieve and found only these facts from anonemaus:

- They had not done anything on Kaggle for [roughly eight years](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610624).
- In the same thread they described the serving loop they were testing: add each new day to the training history, rebuild the features, run the model, return one row.
- After the contest they [dedicated the win](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/687186) to a former boss, calling themselves "one of his old traders".

That tells us there was a model with features that depend on history. It does not say which model, which features or which loss. We will not guess. Ranks 2, 3, 4 and 9 left no description of their final solution either.

The rest of this post covers the best **public** solutions. We found 12 writeups, all covered: ranks 5, 6, 7, 8, 10, 15, 16, 25, 26, 37, 89 and 97. Every reported score is the team's own unless it matches the table above.

![Technique matrix for the 12 teams with writeups, showing which used one model for all targets, recent labels, ranking losses, hand-built features, model averaging, output adjustments, a fixed ranking or live retraining](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-17.webp)

Read the matrix by rows. No row is filled for all five of the top-10 teams that published. The most common choices are structural: one model for all targets, and some use of recently revealed labels.

## Rank 5: ZLF, a calm network averaged with a jumpy one

[ZLF](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/zlf-solution-of-the-mitsui-commodity-predict) (Zhu Linfeng, a fourth-year student) wrote the highest-placed public solution. He spent two to three weeks on it, and each model trains in three to four minutes on a free Kaggle T4 GPU.

**What it is.** Two small neural networks, averaged with equal weight:

1. An RNN, a network that reads days in order, looking at the last **4 days**.
2. An MLP, a plain feed-forward network, looking at **one day**.

There is no feature engineering. All raw columns go in, missing values become -1, and a normalisation layer (LayerNorm) inside each network handles the different price scales. Both networks train on the same mixed loss, with a learning rate that decays.

![Sketch of rank 5: a calm RNN line from a 4-day window, a jumpy MLP line from a single day, and their average in between](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-6.webp)

**Why it helped.** ZLF describes the RNN's output as stable and conservative and the MLP's as more volatile and sometimes more accurate. The RNN alone scored 0.509 on the private board, and the average scored 0.532. The gain of 0.023 fits the metric. If two forecasts make partly different mistakes, their average has less day-to-day noise, and noise sits in the denominator.

He also reports that windows longer than 4 days did not help and may have added noise. He adds that this rests on limited experiments. It is still a sensible default here, because each extra day adds another 557 inputs while the number of training rows stays at about 1,900.

**Assessment.** The approach is cheap, and small enough that little can break in the live phase. The single RNN would have finished 7th, so averaging moved him two places. A gain of 0.023 is far below the noise level we measured, so nobody can say the ensemble beats the RNN in general. What does transfer is the reasoning: average models that behave differently, not several copies of one.

### What the ranking loss really does

ZLF credits part of his result to a loss adapted from [takeshimorimura's public notebook](https://www.kaggle.com/code/takeshimorimura/mlp-baseline-cv), itself based on an [idea by hengck23](https://www.kaggle.com/code/hengck23/lb0-456-no-leak-no-lag-no-date-mlp-list-rank-loss). The notebook adds two parts:

- **MSE**, the usual squared error between forecast and return.
- **A listwise ranking term.** It turns the day's true returns into weights that sum to 1 with a softmax, does the same for the forecasts, and penalises the gap. The idea goes back to [ListNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-from-pairwise-approach-to-listwise-approach/).

This sounds as if it trains the model on order. We checked the numbers with returns of realistic size, about 2% per day.

```python
import numpy as np
rng = np.random.default_rng(1)
K = 424
y = rng.normal(0, 0.02, K)              # one day of true log-return spreads
p = rng.normal(0, 0.002, K)             # timid forecasts, as nets give here
softmax = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()

g_mse  = 2 * (p - y) / K                # gradient of mean squared error
g_list = (softmax(p) - softmax(y)) / K  # gradient of the listwise term, divided by K as in the notebook
print(f"target weights: smallest {softmax(y).min()*K:.3f}, largest {softmax(y).max()*K:.3f} (flat = 1.000)")
print(f"cosine(list gradient, day-centred MSE gradient) = {np.corrcoef(g_mse, g_list)[0,1]:.4f}")
print(f"size ratio, MSE / listwise = {np.linalg.norm(g_mse - g_mse.mean()) / np.linalg.norm(g_list):.0f}")

z = (y.argsort().argsort() - (K - 1) / 2) / (K * 0.2887)   # same day, rank-standardised
print(f"after rank-standardising: smallest {softmax(z).min()*K:.3f}, largest {softmax(z).max()*K:.3f}")
```

```console
target weights: smallest 0.949, largest 1.066 (flat = 1.000)
cosine(list gradient, day-centred MSE gradient) = 0.9999
size ratio, MSE / listwise = 848
after rank-standardising: smallest 0.112, largest 3.561
```

![Softmax weights over 424 targets: nearly flat between 0.949 and 1.066 on raw returns, and spread from 0.112 to 3.561 after rank-standardising](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-7.webp)

Returns are tiny numbers, and the softmax of tiny numbers is almost flat. The best target of the day gets a weight of 1.066 and the worst 0.949. In that range the ranking term pushes the model in the same direction as squared error with the day's average removed. In this example it also pushes 848 times more weakly.

So with the public notebook's settings (both parts weighted 1, raw returns as targets) the mixed loss behaves almost exactly like plain MSE. ZLF adapted the loss and did not publish his weights, so this may not apply to his version. If you use this loss, rank-standardise the targets first or multiply them by a large constant. After that, the ranking term has something to work with.

## Rank 6: Poidenko Artem, forecast the prices and then do the arithmetic

[Artem Poidenko](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/artem777-in-mitsui-6th-Place) entered his first Kaggle contest as a university course challenge. His professor offered a high grade to anyone who could match his own result, and one student out of 50 accepted.

**What it is.** Most teams predicted the 424 targets directly. This solution predicts the market columns and then computes the targets by formula:

1. An LSTM, a recurrent network with 256 hidden units, reads the last 50 days and forecasts tomorrow's columns.
2. That forecast is added to the window as if it were real, and the model runs again. Five steps give five days of forecasts.
3. The known formula turns those forecasts into log returns and spreads.
4. The result is blended with recent known answers: 0.7 times the model plus 0.3 times the mean of the latest revealed labels.

![Rank 6: a 50-day window sliding forward five times and filling with its own forecasts, then a blend of 0.7 times the model and 0.3 times recent labels](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-8.webp)

Missing values take the training mean, inputs are standardised, and training uses MSE, Adam at a learning rate of 0.001, and 25 epochs with early stopping on the last 15% of days. It takes two to three minutes on a CPU.

The writeup says the model uses "all 424" feature columns. The data has 557 feature columns, and 424 is the number of targets. We cannot tell from the text which 424 columns were used.

**Why it helped.** Step 4 is the part Poidenko calls the biggest boost. As a worked number, take a target the model puts at +0.010 whose recent labels average -0.020. The blend gives 0.7 × 0.010 + 0.3 × (-0.020) = +0.001. The strong call becomes a neutral one.

He adds that using only the recent labels, with no model at all, "captures a significant portion of the performance baseline". No score is given for that version.

Why would recent labels carry information? One candidate is momentum. Another is mechanical: a target's own past average is a noisy copy of its long-run average, and we will see below that long-run averages went a long way in this contest.

**Assessment.** Forecasting first and computing the spreads after has a real benefit: the 424 answers are always consistent with each other. If copper is forecast to rise, every copper spread agrees. The cost is that errors feed back through the loop, since step five rests on four earlier guesses. Poidenko found it more stable than predicting the returns directly but reported no comparison number. The blend is cheap to test in any contest that reveals labels, and it needs no retraining. The [online learning post](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase) compares it with heavier ways to stay current.

## Rank 7: Tatru, the tuned ensemble that lost to its weaker half

[Tatru](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/tatru-in-mitsui-and-co-commodity-prediction) (Alejandro Sierra Serna) attached his notebooks to the writeup, so more can be checked here than for most teams. He spent 10 days and used the project to teach his brother some basics of machine learning.

**What it is.** Three submissions: XGBoost alone, a TensorFlow network alone, and a weighted blend. The tuning tool Optuna searched all settings together, including the blend weight, which came out at 0.685 for XGBoost and 0.315 for the network.

The submission notebook builds 677 inputs. It takes the 557 raw columns and adds three simple features for the first 40 price columns: one-day return, 5-day average and 5-day volatility. That is 557 + 120 = 677. XGBoost fits one model per target. The network handles all 424 at once.

![Rank 7 network drawn to scale: 677 inputs narrow to 122, then 96, then 28 units, before widening to 424 forecasts](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-9.webp)

**Why the network won.** XGBoost was better in local validation. The network was better live and produced the 0.506. The writeup puts this down to better generalisation without explaining it. The tuned settings offer a clue. The search chose layers of 122, 96 and 28 units with 49% dropout, which randomly switches off half of each layer during training. Every one of the 424 forecasts must be rebuilt from 28 numbers.

A network that small, trained with squared error on data this noisy, cannot learn 424 separate stories. Our reading is that it drifts toward a safe answer: something close to each target's own average, with a small daily adjustment. The team did not test this. XGBoost had 424 separate models and far more freedom to fit noise.

The attached notebook also holds a warning. Its last cell scores the tuned blend on the held-out final 20% of the training days, 383 days in all. The result is **-0.039**. A blend tuned with care scored below zero on its own validation set in that run, and the project still produced a gold medal through a different submission.

**Assessment.** The lasting idea is the bottleneck: if you must predict many noisy, related things, force them through a narrow layer. The joint tuning was the expensive part and bought little, because it optimised a validation score that did not predict the live one. Submitting the simple parts as well as the blend is what saved the entry. With two final slots, that is a better use of the second one than a near copy of the first.

## Rank 8: Wong Ye Fei, a Transformer over columns

[Wong Ye Fei](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/transformer-based-solution), a second-year mathematics undergraduate, used one model and no ensemble. The code was written with help from ChatGPT Plus, and the notebook runs in 12 minutes and 21 seconds.

**What it is.** A Transformer usually reads words. This one reads columns. Each numeric input becomes a token, a small vector that combines the column's value with a learned label saying which column it is. The attention layers then let every column look at every other column. A final layer outputs all 424 targets together. The design is known as a feature tokenizer, introduced in the [FT-Transformer paper](https://arxiv.org/abs/2106.11959).

![Rank 8 input tokens to scale: 557 market columns and 424 past targets, all attending to each other, giving 424 forecasts](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-10.webp)

There are 981 inputs: the raw market columns plus all 424 targets from **four days earlier**. The writeup lists 587 raw columns, but 587 + 424 is 1,011. The data has 557, and 557 + 424 gives the stated 981, so 587 looks like a typo.

Gaps are filled with the last known value and then with zero. Scaling uses training data only. The loss is a masked MSE, meaning missing targets are skipped rather than filled. Training uses AdamW, a learning rate that warms up and then decays, gradient clipping and early stopping.

**Why it helped.** The author names the lagged targets as a key contributor. The choice of four days is careful engineering. Lag-1 labels are known sooner than lag-4 labels, and mixing them up leaks the future, a mistake [forum users](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610866) saw in many public notebooks. Shifting everything by the longest lag is simple and matches what the API provides.

The author reports 0.271, 0.306, 0.337 and 0.490 across score releases, and reads this as the model adapting to new market conditions. We would be more careful. The model was not retrained live, and the constant forecast at rank 89 also climbed over the same period, from -0.273 to 0.387. A rising market tide for fixed rankings explains both.

**Assessment.** This is a good result for a single model, and it shows that no feature work was needed. A Transformer with 981 tokens is heavy for about 1,900 rows, and the writeup gives no comparison with a simple network, so we cannot say attention earned its cost. The safest parts to copy are the masked loss and the conservative lag.

## Rank 10: miguel perez, one ranking for the whole contest

This is the entry to study. [miguel perez](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668589) finished in the money with a forecast that never changes, and he explained why he expected that to work.

**The argument.** He looked at the setup and concluded there was probably nothing for machine learning to find. The targets are return spreads, not price gaps that close over time. The adjusted price series seemed to have had carry effects removed. And three months is too short for a small edge to beat chance. He still tried some models, and they confirmed his view.

He then turned the problem around. If daily prediction is hopeless, what is the best **single** ranking to submit every day? That question has an exact answer on past data.

**The method.** Turn each day's 424 true values into ranks and standardise them. Now treat each target as an asset whose "daily return" is its rank that day. A fixed ranking is then a portfolio, and the contest score is that portfolio's mean divided by its standard deviation. The best portfolio for that ratio is a classic result, the Kelly or maximum-Sharpe portfolio:

$$
w = \Sigma^{-1} \mu
$$

Here `μ` (mu) is the list of average ranks, `Σ` (sigma) is the covariance matrix, which records how targets move together, and `w` is the ideal score for each target. Rank `w` and submit it.

In words: like targets with a high average rank, but do not bet on 70 copper spreads as if they were 70 separate ideas.

**The step that makes it usable.** A 424 by 424 covariance matrix has about 90,000 distinct entries, estimated here from fewer than 2,000 overlapping days. Its inverse magnifies the errors. So he shrank it, pulling it toward a simpler matrix, and chose the amount using validation windows as long as the live period. In the comments he added that strong shrinkage moves the answer toward the plain average rank, without ever quite reaching it.

Other details: prices are forward-filled before building targets, and ranks are standardised per day. One entry left out 2020 and 2021. The one using all of 2018 to 2025 did better. Late validation windows scored around 0.4 "with high variance", and the final was 0.480.

### A toy you can run

This simulated market has 60 assets, 424 spreads that all touch one of six hubs, lags of 1 to 4 days, and a small fixed drift per asset that the model cannot see. It compares the ideas in this post over 60 repeats.

```python
import numpy as np
rng = np.random.default_rng(0)
A, K, T = 60, 424, 1800                    # assets, targets, training days
hubs = rng.choice(A, 6, replace=False)     # every spread touches one of six hubs
a = rng.choice(hubs, K)
b = np.array([rng.choice([j for j in range(A) if j != h]) for h in a])
sign, lag = rng.choice([-1, 1], K), rng.integers(1, 5, K)

def ranks(x):                              # rank-standardise each row: mean 0, sd 1
    r = x.argsort(-1).argsort(-1).astype(float)
    return (r - r.mean(-1, keepdims=True)) / r.std(-1, keepdims=True)

def world(drift, days):                    # daily log returns -> 424 ranked spreads
    r = rng.normal(drift, 0.012, (days + 5, A))
    c = np.vstack([np.zeros(A), r.cumsum(0)])
    L = np.stack([c[1 + k:1 + k + days] - c[1:1 + days] for k in range(1, 5)])
    spread = L[lag - 1, :, a] - L[lag - 1, :, b]
    return ranks((sign[:, None] * spread).T)

def sharpe(order, Z):                      # the competition metric
    c = (ranks(order) * Z).mean(-1)
    return c.mean() / c.std()

lams = [0, 0.03, 0.3, 3, 30]
out = {k: [] for k in ["random daily", "random static", "mean rank", *lams]}
for _ in range(60):
    drift = rng.normal(0, 0.0004, A)       # small, persistent, unknown to the model
    tr, te = world(drift, T), world(drift, 90)
    mu, S = tr.mean(0), np.cov(tr.T)
    out["random daily"].append(sharpe(rng.normal(size=te.shape), te))
    out["random static"].append(sharpe(rng.normal(size=K), te))
    out["mean rank"].append(sharpe(mu, te))
    for l in lams:
        w = np.linalg.solve(S + (l + 1e-6) * np.trace(S) / K * np.eye(K), mu)
        out[l].append(sharpe(w, te))
for k, v in out.items():
    name = k if isinstance(k, str) else f"Kelly, lambda={k}"
    print(f"{name:20s} mean {np.mean(v):+.3f}   sd {np.std(v):.3f}   worst {min(v):+.3f}   best {max(v):+.3f}")
```

```console
random daily         mean -0.014   sd 0.111   worst -0.313   best +0.212
random static        mean +0.025   sd 0.214   worst -0.632   best +0.573
mean rank            mean +0.223   sd 0.219   worst -0.292   best +0.773
Kelly, lambda=0      mean +0.173   sd 0.175   worst -0.251   best +0.665
Kelly, lambda=0.03   mean +0.301   sd 0.167   worst -0.082   best +0.765
Kelly, lambda=0.3    mean +0.344   sd 0.205   worst -0.177   best +0.759
Kelly, lambda=3      mean +0.345   sd 0.206   worst -0.205   best +0.727
Kelly, lambda=30     mean +0.276   sd 0.216   worst -0.260   best +0.834
```

![Average simulated score against shrinkage: 0.173 with none, a peak near 0.345, then down to 0.223 for the plain mean rank](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-11.webp)

Four readings from the output:

- **No shrinkage is worst among the portfolios.** The exact in-sample optimum scores 0.173, below the plain mean rank at 0.223.
- **Moderate shrinkage is best.** It averages about 0.345, roughly 50% more than the mean rank. The winning zone is broad: 0.3 and 3 give the same result.
- **The noise is large.** Every fixed method has a spread of about 0.2 between repeats. The best method still scored below zero in some of its 90-day windows.
- **The gap matches the contest in direction.** The real pair were 0.480 for the shrunk portfolio and 0.388 for the mean rank. One live period proves nothing, but the toy says the order is the expected one.

The absolute values depend on the drift we chose. Only the comparison is meaningful.

**Assessment.** This is the strongest piece of reasoning among the 12 writeups. It costs seconds to run, cannot crash on a strange day, and uses the metric's own mathematics. Its weakness is that it bets everything on the past order holding for three more months. It is also fragile in a way the score hides: one bad month for a hub asset sinks it, and nothing in it can react. As a baseline it is excellent. As a trading strategy it is one frozen position.

## Are those fixed rankings real?

Three of the 12 writeups turn out to use a fixed ranking. Rank 10 says so. So does [SangSong at rank 89](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution), whose whole model is one line:

```python
predictor = train_labels[TARGETS].to_pandas().rank(axis=1).mean()
```

That is the average daily rank of each target, submitted unchanged every day. It scored 0.388. He expected a "lottery", wanted something that could not fail in the live phase, and used it as one of his two entries.

The third is less obvious. [dhue123 at rank 26](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/26th-place-mitsui-and-co-commodity-prediction) trained a LightGBM model and scored 0.428. The writeup describes features that stay stable over time:

- the rank of each target's average past rank,
- the rank of its standard deviation,
- a cluster number, from compressing each target's history with UMAP and grouping it with K-Means into two clusters that tended to move in opposite directions,
- a flag for targets whose most common rank was near the very top or bottom,
- a hand-assigned asset class.

We read the [public code](https://github.com/kono-k/Kaggle-MITSUICommodityPredictionChallenge). Every one of these is a stored number per target. No price enters the feature list, and the forecast function ignores the revealed labels. So the model returns the **same 424 numbers every day**. LightGBM is used here to blend several summaries of the past into one fixed order.

His check was better than most: a hold-out of 575 days, eight times the live period, and a plot of the running sum of daily correlations, where a straight rising line means steady skill. He reports 0.159 on training days and 0.190 on validation. For the mean-rank feature alone, he gives a mean daily correlation of 0.0358 with a standard deviation of 0.193.

### Can chance explain the average ranks?

That repository also stores the average rank of all 424 targets over the first 1,341 days. This lets us test the raw material. If no target were truly better than another, all averages would sit near 212.5, the middle, with some scatter from luck. How much scatter?

![Observed spread of average ranks for lags 1 to 4 next to the spread expected from chance: about equal at lag 1 and smaller than chance at lags 2 to 4](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-12.webp)

| Lag | Observed spread | Expected from chance |
| --- | --- | --- |
| 1 day | 2.92 | 2.79 |
| 2 days | 3.55 | 4.59 |
| 3 days | 5.17 | 6.00 |
| 4 days | 5.55 | 7.27 |

The chance column takes each target's daily scatter from the same repository and allows for overlapping days, which cut the number of independent samples by the lag. This is an approximation, because ranks are not returns and the targets are linked through the hubs.

The observed differences are about what luck would give, or smaller. The averages run only from 195 to 228 on a scale of 1 to 424. So the training period alone does not show that some targets are truly better than others.

There are two pieces of evidence on the other side. The 26th-place model kept its score on 575 later days, and the fixed forecast in Shlepov's test did well on days 1827 to 1960. A plausible story is that long-lived trends, such as gold's strong run, made some spreads drift one way for years. Both stories fit. The fair summary is that fixed rankings had at best a small edge and then met a period that suited them.

## Rank 15: Lonnie, retraining every seven days

[Lonnie](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) took the opposite view: markets change, so the model must too. This is the only writeup that trains during the live phase, and it took the last prize place.

**What it is.** The first models are trained on history. When the API reveals labels, they go into a buffer. Every seven labelled days, a new set of models is trained, with the newest seven days as its validation set, and added to the ensemble.

![Rank 15 timeline: every seven labelled days a new fold of models is trained and joins the ensemble, with newer folds given more weight](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-13.webp)

- **Models.** Three networks: one with an attention layer (1024, 768, 512, 384, 256, then 424 outputs), one with skip connections, and an autoencoder that compresses the inputs to 128 numbers while also predicting.
- **Weights.** Folds are weighted 0.1 on performance and 0.9 on how recent they are.
- **Loss.** 0.2 times MSE plus 0.8 times one minus the Spearman correlation. True ranks have no usable gradient, so some smooth stand-in is needed. The writeup does not say which.
- **Features.** 2,658 generated, then cut to 800 by mutual information, a measure of how much one variable tells you about another. They cover momentum, volatility, moving averages, trading volume, links between markets, trend strength and distribution shape.
- **Validation.** Purged, grouped folds, which leave gaps between training and test days so overlapping labels cannot leak.

**Two flaws, one admitted.** The author points out that feature selection was scored on target 0 only and then applied to all 424 targets. The other concerns the published weighting code, `ranks = len(scores) - np.argsort(np.argsort(scores)) + 1`. It gives the largest weight to the **lowest** score. With three models the weights are 4/9, 3/9 and 2/9 from lowest to highest. That is right if the scores are losses and backwards if they are correlations. The writeup does not say which they are, so check this before copying it.

**Did the retraining work?** The writeup reports 0.134, then 0.110, then 0.445, and credits the jump to adaptation. (In a forum comment he gives the first reading as 0.196.) The frozen forecasts at ranks 8 and 89 jumped in the same period, so the jump is not evidence for retraining. There was no frozen copy of the same model to compare with.

**The entry that failed.** Lonnie's second notebook was simpler, built features only from each target's own pair, and was ahead at 0.357 against 0.110 on the second reading. It then crashed in the last run. He suspects growing memory use and no saved models to fall back on.

**Assessment.** The design is thoughtful but heavy, and the key claim is untested. The best lesson is the failed twin. Live training adds ways to break, so it needs a saved fallback, a cap on stored history, and a full-length rehearsal. It also shows the value of using both final slots for different code.

## Rank 16: EVVSK, smoothing across neighbours

[EVVSK](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/evvsk-mitsui-and-co-commodity-prediction-challenge) (Eshwar Kanuru, another first-time competitor) missed the money by 0.00011.

**What it is.** The data is reshaped so that each day becomes 424 rows, with the target's number as an input column. One model then learns from about 813,000 rows instead of 424 models learning from 1,917 each. Four models are blended: a small neural network (30%), random forest (25%), XGBoost (25%) and CatBoost (20%).

About 230 features are chosen by fixed quotas: up to 50 price spreads between markets, 30 ratios, 100 lagged values and 50 technical indicators. Extreme inputs are clipped at the 0.1% and 99.9% points. The writeup says spreads between markets and rolling links between currencies and metals carried more signal than raw prices.

**The unusual trick.** After blending, the 424 forecasts are treated as a line and smoothed with weights 0.25, 0.5 and 0.25.

![Smoothing across neighbouring targets: the values 1, 5, 2, 3, 0 become 3.25, 3.00 and 2.00 in the middle positions](/imgs/blogs/kaggle-mitsui-commodity-prediction-solutions-14.webp)

Take neighbours with forecasts 1, 5 and 2. The middle one becomes 0.25 × 1 + 0.5 × 5 + 0.25 × 2 = 3.25. The outlier shrinks.

**Why it might help.** The author calls it "theoretically unconventional", and it is: target 57 is not related to target 58 the way neighbouring pixels are. There is one real structure to lean on. Targets are numbered in blocks of 106 by lag, so neighbours almost always share a horizon. Beyond that, the filter mixes different assets. It lowers daily variance, but it can lower the average correlation just as much, and the writeup gives no before and after score.

**Assessment.** We would copy the reshaping and the clipping and skip the filter. If you want smoother forecasts, average over things that are truly related, such as targets sharing a hub asset or the same target over recent days. Forecasts were also nudged by scaled labels from lags 2 to 4, weighted at 0.1, a lighter version of the rank 6 blend.

## The other writeups

**Rank 25, Halil İbrahim Akça (0.432).** [This solution](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/25th-place-silver-mitsui-commodity-prediction) sorts targets into groups by market, separating single-market from cross-market spreads, and gives each group only the features that concern it. Every target gets three models averaged equally: LightGBM, CatBoost and ridge regression.

The largest gain, by his account, came after the models. The revealed labels are blended in with strong weight on lag 1 and less on older lags, plus a small momentum term. The forecasts are then smoothed over recent days, normalised across targets and clipped. No weights or scores are given for these steps. *Assessment:* smoothing over time makes more sense than smoothing across target numbers, because the same target on neighbouring days shares most of its label window. The weak spot is model selection, which relied on leaderboard consistency on a board built from public data.

**Rank 37, AndNov (0.412).** [One CatBoost model](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/andnov-37th-place-solution-for-MITSUI-CO-commodity) predicts all targets at once with a loss that skips missing labels (`MultiRMSEWithMissingValues`). It uses 100 trees of depth 5, a learning rate of 0.05, raw features, and an average over five ordinary folds. *Assessment:* a joint tree ensemble this small starts from each target's average and moves only a little, so it probably acts much like a fixed ranking. That is our inference, not the author's claim. It took a silver medal with about 10 lines of settings, which makes it the best value here after the constant.

**Rank 97, Morim (0.385).** The [two entries](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/97th-place-solution) compared earlier are built very differently.

- *Submission 1* is a LightGBM model with three inputs: asset A, asset B and a coarse momentum reading (RSI) of the pair. It predicts the day's rank scaled to between 0 and 1, using a Huber loss that limits the pull of outliers.
- *Submission 2* enlarges the data. If A minus B is a target, then B minus A is one too with the sign flipped, and the same pair can be measured over other lags. That turns 424 targets into 2,561. It predicts one of five rank classes and takes the weighted average, then applies feature neutralisation, which removes the part of a forecast that a chosen feature explains.

He chose the two because their fold scores were unrelated, to raise the chance that one would be lucky. *Assessment:* the swap trick is the best data augmentation in the contest, because it is exactly true rather than approximately true. The selection logic is rational for a prize and wrong for real money, where variance is a cost.

**An idea without a rank.** One [forum post](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610904) shared a "Rank Adaptive Optimizer". It is AdamW with a learning rate that speeds up when the smoothed daily correlation improves and slows down when it falls. The factor is one plus 0.5 times the improvement, limited to between 0.5 and 1.5. *Assessment:* daily correlations here change by hundredths, so an improvement of 0.02 changes the learning rate by 1%. At that setting it is close to plain AdamW. No score was reported.

## What did not work

| What was tried | Who | What happened |
| --- | --- | --- |
| Windows longer than 4 days | 5th | No gain, possibly more noise |
| Tuned XGBoost and network blend | 7th | Beaten live by the network alone; -0.039 on validation in the attached notebook |
| Machine learning in general | 10th | Tested, found nothing learnable, submitted a fixed ranking |
| Leaving out 2020 and 2021 | 10th | Scored below the full-history version |
| Pair-specific features with live training | 15th | 0.357 at the second reading, then crashed |
| Percentage changes, more trees, MLP, embeddings, CNN | 37th | No improvement over 100 raw-feature trees |
| MLP, 1D CNN, LSTM, GRU | 97th | No gain in cross-validation |
| Choosing the entry with better validation | 97th | It scored lower live: 0.242 against 0.385 |

Two patterns stand out. Neural networks appear on both sides, winning at ranks 5 to 8 and failing at ranks 37 and 97, so model family was not the deciding factor. And crashes were common enough to matter. Rank 10 opened his post by sympathising with the many entries that failed in the last run, and [several](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668489) [threads](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668482) describe notebooks that ran twice and then vanished from the board.

## Lessons

**1. Score a constant first.** Average the past, submit it for every day, and write the number down. Here it was worth 0.388. Anything you build has to beat it by more than the noise, and the noise was about 0.2.

**2. Test luck with the right kind of random.** Fresh random forecasts gave a spread of 0.11. Fixed random rankings gave 0.21. If your model changes slowly, compare it with random forecasts that change slowly.

**3. Solve the metric before you model.** Rank 10 noticed that the best fixed ranking is a portfolio problem with a known answer. A short derivation beat most of the machine learning in the field.

**4. Shrink every covariance you invert.** In our toy the raw optimum scored 0.173 and the shrunk version about 0.345.

**5. Check what your loss sees.** A softmax over raw returns is nearly flat. Print the weights once before trusting a ranking loss.

**6. Use what the API reveals.** Of the eight published teams at ranks 5 to 25, four fed revealed labels into their forecasts, and a fifth retrained on them. Shift by the full lag to avoid leaks.

**7. Use the second slot for something different and simpler.** It rescued ranks 7, 15, 89 and 97.

## What does not transfer to a trading desk

- **There is no money in the score.** Trading costs, borrowing fees and position limits are absent. A daily reshuffle of 424 spreads would pay costs on every change.
- **Consistency is not profit.** Rank correlation treats a 0.1% move and a 5% move alike if their ranks match. Profit does not.
- **Choosing high variance is rational only with a prize.** A contest entry cannot lose more than zero dollars, so Morim's lottery logic is sound there. A fund that thinks this way eventually has the bad draw.
- **A frozen ranking is a hidden bet.** At a desk, someone would ask why the book has been long the same spreads since October and what happens if gold turns.
- **Three months is not a track record.** A real desk would want years of evidence, results by asset, and a reason for the edge to exist.

What does transfer is the discipline: simple baselines, honest noise estimates, shrinkage, and code that survives a bad day. For contrast, the [Hull Tactical post](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions) covers a contest scored on actual positions, and the [JPX post](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) covers another ranking contest judged on live data.

## References

Ranks and scores come from the final private leaderboard; numbers attributed to a team are self-reported in its writeup.

**Competition**

- [Overview](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge)
- [Metric code](https://www.kaggle.com/code/metric/mitsui-co-commodity-prediction-metric)
- [Target calculation example](https://www.kaggle.com/code/sohier/mitsui-target-calculation-example)
- [Closing recap](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/669343)
- [Six hub assets](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/591643)
- [Delisted stock in four targets](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/606650)
- [Dividing by std is bad](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/607739)
- [Constant-forecast benchmark](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/608827)
- [Half a million random submissions](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/599772)
- [Who had a stable score](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668552)
- [Lags and leaks](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610866)
- [Serving loop, with comments by the winner](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610624)
- [The winner's dedication](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/687186)
- [Dropped out of the leaderboard](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668489)
- [Testing phase rules](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668482)
- [Rank Adaptive Optimizer](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610904)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st to 4th | anonemaus, m1ngka1, AYUSH KHAIRE, Head of Meme Trading | no writeup |
| 5th | ZLF | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/zlf-solution-of-the-mitsui-commodity-predict) |
| 6th | Poidenko Artem | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/artem777-in-mitsui-6th-Place) |
| 7th | Tatru | [writeup, notebooks attached](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/tatru-in-mitsui-and-co-commodity-prediction) |
| 8th | honkai01031227 | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/transformer-based-solution) |
| 9th | pixavor | no writeup |
| 10th | miguel perez | [discussion](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/668589) |
| 15th | Lonnie | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) |
| 16th | EVVSK | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/evvsk-mitsui-and-co-commodity-prediction-challenge) |
| 25th | Halil Akça | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/25th-place-silver-mitsui-commodity-prediction) |
| 26th | dhue123 | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/26th-place-mitsui-and-co-commodity-prediction) · [code](https://github.com/kono-k/Kaggle-MITSUICommodityPredictionChallenge) |
| 37th | AndNov | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/andnov-37th-place-solution-for-MITSUI-CO-commodity) |
| 89th | SangSong | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/89th-place-solution) |
| 97th | Morim | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/97th-place-solution) |

**Code and earlier work**

- [MLP baseline with rank loss (takeshimorimura)](https://www.kaggle.com/code/takeshimorimura/mlp-baseline-cv)
- [Listwise rank loss MLP (hengck23)](https://www.kaggle.com/code/hengck23/lb0-456-no-leak-no-lag-no-date-mlp-list-rank-loss)
- [Dataset overview and dates (negoto)](https://www.kaggle.com/code/negoto/mitsui-dataset-overview-visualization)

**Papers**

- [Learning to Rank: From Pairwise Approach to Listwise Approach (Cao et al., 2007)](https://www.microsoft.com/en-us/research/publication/learning-to-rank-from-pairwise-approach-to-listwise-approach/)
- [Revisiting Deep Learning Models for Tabular Data (Gorishniy et al., 2021)](https://arxiv.org/abs/2106.11959)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Cross-validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up)
- [Metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses)
- [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase)
- [Hull Tactical market prediction](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
