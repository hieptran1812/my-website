---
title: "Kaggle DRW Crypto Market Prediction: a three-layer network, a leaked shuffle seed, and linear regression in 11th place"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Every published solution from DRW's 2025 crypto competition, explained: how the winner boiled 780 secret features down to about 30, why linear models nearly won prizes, how a shuffle seed broke the leaderboard, and what the public code shows that the writeups leave out."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "crypto", "feature-selection", "autoencoder", "linear-regression", "data-leakage", "pearson-correlation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 35
---

> **TL;DR.** DRW, a trading firm, gave Kaggle one year of minute-by-minute crypto data with 780 unnamed columns from its own trading systems, and asked for a forecast of the next price move. The score was the Pearson correlation between forecast and truth. The winner, Tony271YnoT, reached **0.13959** with a small neural network, against 0.11682 for second place. Most of his work was choosing columns: 780 became about 60, then 40, then 30, plus 8 made by an autoencoder. Plain linear regression finished 11th. In between, someone found the random seed used to shuffle the test set, scores above 0.9 appeared on the public leaderboard, and the host replaced the data 16 days before the deadline. **The lesson:** when features fade between training and test, adding more steady features helped the winner where more regularisation did not.

![Number line of private scores, with the noise band near zero, ranks 2 to 20 bunched together and rank 1 alone on the right](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-1.webp)

The figure above is the whole contest on one line. A random forecast lands near zero. The median team scored 0.052. Ranks 2 to 20 are packed between 0.103 and 0.117, and one team stands apart.

This post is part of a series on market competitions. The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) covers the shared vocabulary. The closest relative is [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions), which also used a correlation metric on minute-level crypto data.

**Coverage.** I found 11 published solutions, and all are covered: eight Kaggle writeups, two solution notebooks and one forum thread with code. Two of the ranks were not obvious from the writeups. EL Younes calls his entry "2nd and 25th"; his team, BOOBA, is 24th on the final board. The writeup titled "40th" belongs to team KYP, which is indeed 40th. Of the top ten teams, only two have public solutions: rank 1 (a writeup) and rank 4 (a notebook).

## The game in plain language

You get a table. Each row is one minute of trading in a crypto market. The label is a number describing how the price moved afterwards. You learn from a year of labelled rows, then predict the label for a second table whose rows have been shuffled.

The [competition](https://www.kaggle.com/competitions/drw-crypto-market-prediction) ran from May 21 to July 25, 2025, with 1,091 teams on the final board. The prize pool was USD 25,000, split into five equal prizes of USD 5,000. It was a [community competition](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/584811), so there were no medals, and the host ran it without Kaggle's staff managing it.

Equal prizes change the incentives. First and fifth place paid the same, so the target was "safely in the top five", not "first at any cost".

Teams could upload a plain CSV file. There was no live phase and no code that had to run on Kaggle's servers. Prize candidates had to supply a notebook that reproduced their predictions, and the host reviewed it.

## The metric, with a worked number

Pearson correlation asks one question: when the truth is above its average, is the forecast above its average too, and by a proportional amount? It runs from -1 to 1.

Take five minutes. The labels are 0.4, -1.0, 0.2, 1.6 and -0.7. The forecasts are 0.1, -0.1, -0.2, 0.2 and 0.1.

1. Subtract the averages (0.1 for labels, 0.02 for forecasts). The labels become 0.3, -1.1, 0.1, 1.5, -0.8. The forecasts become 0.08, -0.12, -0.22, 0.18, 0.08.
2. Multiply pairwise and add: 0.024 + 0.132 - 0.022 + 0.270 - 0.064 = 0.340.
3. Divide by the square root of the two sums of squares: 4.20 times 0.108 is 0.4536, whose root is 0.673.
4. The score is 0.340 / 0.673 = 0.50.

![Five minutes of labels and forecasts drawn as paired bars, with the product for each minute and the resulting score of 0.50](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-2.webp)

Minute 4, the big move, supplies 0.270 of the 0.340 total. Large moves dominate Pearson, which will matter when we reach the team that tried clipping them.

Two more properties shape every solution below:

- **Size does not matter.** Multiply all forecasts by ten and the score is unchanged. Only the shape counts.
- **Small numbers are normal.** The winning 0.13959, squared, is 0.0195. The best model explained about 2% of the variance of the label. On five rows 0.50 is luck; on hundreds of thousands of rows 0.14 is a real signal.

### How big is luck here?

The 40th-place writeup by [durvorezbariq](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/a-short-crypto-alpha-chasing-race) starts with a habit worth copying. He scored 100 random forecasts and got correlations between -0.005 and 0.006. His rule followed: a change in the third decimal is noise.

That floor is too optimistic for real models, though. His random forecasts were independent from minute to minute. Real forecasts and labels are smooth. A participant who [studied the label](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/585756) fitted it as a series in which each minute keeps 0.9812 of the previous one. In the replies, the eventual winner said the label is an exponential moving average of the asset's minute returns. A factor of 0.9812 means a shock takes about 37 minutes to fade by half.

Smoothness means fewer independent observations. Here is the effect on synthetic data, using about as many rows as the public half of the test set.

```python
import numpy as np
from scipy.signal import lfilter
rng = np.random.default_rng(0)
n = 263_000                              # about 49% of 538,150 test rows

def series(half_life):                   # AR(1) noise; half_life in minutes
    phi = 0.0 if half_life == 0 else 0.5 ** (1 / half_life)
    return lfilter([1], [1, -phi], rng.standard_normal(n))

for hl in (0, 10, 37, 120):
    r = [np.corrcoef(series(hl), series(hl))[0, 1] for _ in range(200)]
    print(f"half-life {hl:>3} min   std {np.std(r):.4f}   range {min(r):+.4f} to {max(r):+.4f}")
```

```console
half-life   0 min   std 0.0020   range -0.0056 to +0.0056
half-life  10 min   std 0.0074   range -0.0218 to +0.0254
half-life  37 min   std 0.0141   range -0.0415 to +0.0391
half-life 120 min   std 0.0269   range -0.0799 to +0.0739
```

![Range of scores reached by useless random forecasts, widening as the forecast and label become smoother](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-3.webp)

With independent rows, the noise is about 0.002. With forecasts as smooth as the label, it is about seven times larger. The gap between rank 1 and rank 2 was 0.0228, roughly 1.6 of those larger standard deviations. The whole spread from rank 2 to rank 20 is only about one. This is a toy, and rival models share much of their error, so it does not give an exact significance test. It does say the order within the pack is mostly not worth interpreting.

## The data

The training file holds one row per minute from March 1, 2023 to February 29, 2024. The [data page](https://www.kaggle.com/competitions/drw-crypto-market-prediction/data) lists these columns:

| Column | Meaning |
| --- | --- |
| `bid_qty`, `ask_qty` | Amount waiting to be bought or sold at the best price |
| `buy_qty`, `sell_qty` | Amount actually traded on each side that minute |
| `volume` | Total traded that minute |
| `X1` to `X780` | DRW's own production features, unnamed |
| `label` | The price move to predict, anonymised |

The test file has 538,150 rows, about 374 days of minutes. Its timestamps were removed and its rows shuffled, so a model could not look at the previous minute. That turned a time series problem into an ordinary table problem. When someone asked the winner why he had not used a time-series model, he [answered](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st): "This is not a time-series competition."

Three facts about the columns drive everything else:

- **They repeat each other.** A widely read [early analysis](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/580617) of the first dataset found over 20 pairs with correlation above 0.98. In a 50-column sample, 23 principal components held about 90% of the variance.
- **Each one is weak.** In that same analysis the best single columns correlated about 0.07 with the label.
- **They fade.** Column X752 alone scored 0.09 in durvorezbariq's validation and 0.06 on the public leaderboard.

The host did not name the asset. One participant [added up the labels over time](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/580239) and found the curve looked like the Bitcoin price. That made it possible to match rows against public price history, which leads to the next section.

## The leak and the reboot

![Timeline of the contest from May 21 to August 13, 2025, with the data replacement on July 9 separating old from new data](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-4.webp)

By June, scores such as 0.8 had [appeared on the public board](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/584032), where honest models reached roughly 0.1. No forecast of a liquid market correlates 0.8 with the future. Those teams had recovered the order of the test rows.

On July 7 the method became public. A [forum post](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588610) reported that the test set had been shuffled with `random_state=700`. One commenter explained how such a seed can be found: try seeds one after another, undo each shuffle, and check whether neighbouring rows look alike. Real minutes are similar to the minutes beside them. Only the right seed makes the table smooth.

![Twelve minute tiles in true order, shuffled, and restored by reversing a known seed](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-5.webp)

Once the order is known, cheating is easy. The label describes the move after minute t, and later rows reveal what happened after minute t. A model that reads the next rows is reading the answer.

The host's response came in three steps:

1. **July 8.** A [clarification](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588839) that every test row must be predicted on its own, with no use of other test rows. Reconstructing the order was forbidden, and so was joining outside data to the test set.
2. **July 9.** The [reboot](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/589052). The test rows were reshuffled and moved to different dates, columns with extreme values were dropped (890 features became 780), and the rest were normalised. Earlier submissions were deleted.
3. **After the deadline.** A [screening pass](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/591259) for scores that were too high, too stable, or much worse on the roughly 30% of private rows absent from the older data.

The reboot did not end the problem. Participants reported within days that the new order had been decoded, and public notebooks reached 0.95. What protected the result was the review. The host wrote that tuning on leaked labels gave little benefit on the private score unless models were trained directly on them, and that suspicious entries did not advance.

Participants raised an objection that review cannot answer. Someone could use the unshuffled test labels to choose features, then submit a clean notebook with those features typed in. Nothing in the code would show it. We should read every feature list in this post with that in mind, without accusing anyone.

The review also had critics. Gleb Shanshin, whose notebook is covered below, [said](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/599017) he was removed without being asked anything. I found no public reply from the host on his case.

## Validation and the shake-up

The [public leaderboard](https://www.kaggle.com/competitions/drw-crypto-market-prediction/leaderboard) used 49% of the test rows. I compared it with the final private ranking:

| Team | Public rank | Public score | Private rank | Private score |
| --- | --- | --- | --- | --- |
| Tony271YnoT | 37 | 0.12914 | 1 | 0.13959 |
| Farukcan Saglam | 1 | 0.16335 | 2 | 0.11682 |
| WangCai | 84 | 0.11864 | 3 | 0.11663 |
| Chirag Mc | 140 | 0.10703 | 4 | 0.11474 |
| reboot is all you need | 259 | 0.09397 | 12 | 0.10630 |
| Rafał Pawłowski | 2 | 0.16228 | 19 | 0.10284 |
| ganipesu | 8 | 0.15165 | 809 | 0.02787 |

![Slope chart from public rank to private rank for eight teams](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-6.webp)

Of the 100 best public teams, 50 stayed in the private top 100, and their median private rank was 101. The board was informative in bulk and unreliable at the top. This is the board after the host's clean-up, so the raw picture was worse.

Several participants [saw something stranger](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/593920): among their own submissions, public and private scores moved in opposite directions. Rafał Pawłowski reported pairs such as 0.05 public with 0.11 private, and 0.12 with 0.06. That fits a market with changing conditions. Features tuned to one half of the test rows can hurt on the other.

Validation inside the training year was also hard. In the [thread on the subject](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/583000), experienced Kagglers reported that neither plain K-fold nor time-ordered splits tracked the leaderboard. The published solutions each chose a different compromise:

| Team | Split |
| --- | --- |
| 1st | Six blocks of about two months, with one block removed on each side of the validation block |
| 4th | One split: middle third held out, outer thirds for training |
| 11th | Train on one month, validate on the next |
| 12th | Train four months, skip one, validate four; four folds |
| 16th | Time-ordered outer split, ordinary K-fold inside |
| 40th | Four expanding windows, each predicting everything up to the end of the year |

## Winner: Tony271YnoT

One person, Kaggle name A_A, private 0.13959. The [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st) is short, but he answered detailed questions beneath it, and those answers correct two points that the main text leaves unclear.

The final model is an ensemble. Its core is a **multilayer perceptron with three layers**, the simplest kind of neural network. Alone it scored 0.124 public and 0.131 private (writeup). XGBoost, which builds many small decision trees, played a smaller part. He did not publish layer sizes, learning rate, ensemble weights or code. He called the code "a mess".

A single model at 0.131 would still have won by 0.014. So the ensemble is not the explanation. The columns are.

### Step 1: from 780 columns to about 60

Imagine 780 weather reporters, where groups of ten stand in the same street. Asking all of them does not give 780 opinions. The first step is to find the streets and keep one reporter from each.

He measured the distance between two columns as 1 minus the absolute value of their correlation, and grouped columns whose correlation passed 0.6. From each group he kept the **medoid**: the member with the highest total correlation to the rest of its group. In his words, it is the column that is hardest to replace. About 60 columns were left. The number came from the threshold; he did not pick it.

![Correlated blocks of columns reduced to one ringed medoid each, then strips showing 780 columns shrinking to 30 plus 8 new ones](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-7.webp)

**Why it worked here.** With near-copies in the table, importance scores mislead. If ten columns carry the same signal, a tree model spreads the credit over all ten, and each looks unimportant. A lone mediocre column can then outrank them. Removing copies first makes the later ranking meaningful. A medoid also stays a real column, unlike a principal component, which mixes hundreds of columns and inherits the drift of each one.

**Assessment.** This is the most portable step in the solution. The cost is one correlation matrix. The risk is that the 0.6 threshold is loose: two columns with correlation 0.6 share only 36% of their variance, so real information is thrown away. He later found he had to bring some of it back.

### Step 2: from 60 to about 30

First he dropped columns with essentially no correlation to the label (0.0001 or less), leaving about 40. That is a mild filter: by the noise estimate above, even pure noise columns would often pass it.

The harder filter used SHAP, which measures how much each column moves a model's predictions. He trained XGBoost on each of his six folds and looked at the top 20 columns.

The writeup says he took "the union" of columns appearing "consistently", which puzzled readers. In the comments he agreed with this reading: within each of the six models, keep only the columns that are in the top 20 for every fold, then join the six lists. A column that ranks 15th in one fold and nowhere in the others is dropped. About 30 survived. The exact bookkeeping stays unclear, since a single strict "top 20 in every fold" list could never hold more than 20 columns. The intent is clear: keep what several periods agree on.

**Why it worked here.** Requiring agreement across periods is a direct test of the thing that hurts in this contest. A column that matters in only one two-month window is exactly the kind that fades.

**Assessment.** The idea is strong and the settings are arbitrary, as he said himself. Rank 16 used SHAP together with two other rankings, and rank 12 used SHAP inside a time-ordered split. Three of the ten distinct solutions name SHAP as a selection step, so it is not what separates first from sixteenth.

### Step 3: combine columns

The writeup says "linear combinations". In the comments he corrected this. He built **second-order** combinations of two columns, such as sums, products, ratios, maximum and minimum, and **third-order** ones such as `X*Y*Z`, `(X+Y)/Z` or `max(min(X,Y),Z)`. New columns then went back through the SHAP step.

**Why it worked here.** Trees approximate a ratio or product with many small steps, which costs data. In a problem where 2% of variance is predictable, there is little data to spare. Handing the model the finished ratio is cheaper.

**Assessment.** This step also creates the greatest risk of false discovery. Thirty columns give 435 pairs. With about five operations each, that is over 2,000 candidates, and third-order combinations add far more. Some will look good by chance. Sending them back through the every-fold test is what keeps the step honest. He did not report the gain from this step alone.

### Step 4: recycle what was thrown away

After the reboot, models that had worked got worse. He first treated that as overfitting and increased regularisation, the usual medicine. Every version scored lower.

His second diagnosis was different: some columns that were strong in training had lost their power by the test period. So he took previously dropped columns, put them back one at a time, and kept those that helped. After this step the public score was about 0.10.

A small synthetic example shows why the two remedies differ. One "star" column is strong in training and nearly dead in the test year. Several weak columns are steady.

```python
import numpy as np
rng = np.random.default_rng(7)
rho = lambda a, b: np.corrcoef(a, b)[0, 1]
n, steady = 200_000, 6

def year(beta_star):
    X = rng.standard_normal((n, 1 + steady))
    y = beta_star * X[:, 0] + X[:, 1:] @ np.full(steady, 0.03) + rng.standard_normal(n)
    return X, y

Xtr, ytr = year(0.12)          # the "star" feature is strong in training
Xte, yte = year(0.01)          # and nearly dead in the test year

def fit(cols, lam):
    A = Xtr[:, cols]
    w = np.linalg.solve(A.T @ A + lam * np.eye(len(cols)), A.T @ ytr)
    return rho(A @ w, ytr), rho(Xte[:, cols] @ w, yte)

print("model                     train    test")
for name, cols, lam in [
    ("star + 1 steady, ridge 0", [0, 1], 0),
    ("same, ridge 1e5",          [0, 1], 1e5),
    ("same, ridge 1e6",          [0, 1], 1e6),
    ("recycle: +2 steady",       [0, 1, 2, 3], 0),
    ("recycle: +5 steady",       list(range(7)), 0),
]:
    a, b = fit(cols, lam)
    print(f"{name:<25} {a:.4f}  {b:.4f}")
```

```console
model                     train    test
star + 1 steady, ridge 0  0.1231  0.0146
same, ridge 1e5           0.1231  0.0146
same, ridge 1e6           0.1231  0.0146
recycle: +2 steady        0.1301  0.0274
recycle: +5 steady        0.1398  0.0439
```

![Train and test scores for the toy: ridge penalties leave the test score at 0.015 while adding steady columns raises it to 0.044](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-11.webp)

The ridge penalty changed nothing at all. It shrinks both weights by the same factor when columns are unrelated, and Pearson ignores overall size. Adding steady columns tripled the test score, because it diluted the bet on the star. With correlated columns, ridge does change the mix a little, so the real effect is less absolute than in the toy. The direction of the argument holds: a penalty limits how strongly you trust your columns, but it cannot know which one is about to die.

**Assessment.** This is the most original idea in the writeup and probably the most fragile. He judged "helped" with his validation and the public score. Testing dropped columns one at a time against a leaderboard is a slow way of fitting that leaderboard. He was protected by having a validation score that moved with the public one.

### Step 5: eight autoencoder features

An autoencoder is a network trained to copy its input through a narrow middle layer. To succeed it must summarise. He used the eight numbers in the middle as new columns beside the originals. He called this step "very important", with gains in both local validation and the leaderboard, but gave no figures.

**Assessment.** Treat this one with care, because the evidence is mixed. Rank 12's [repository](https://github.com/justpqa/drw-crypto-market-prediction) lists a supervised autoencoder with an MLP under "What Didn't Work". The later Optuna writeup also used autoencoder features, ten of them, and its author's team is 197th. The method has a famous precedent in [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions). A plausible reading is that the input matters more than the autoencoder: he fed it about 30 columns already screened for stability. He warned that black-box features make the robustness of the whole pipeline more important.

### Training: the loss and the optimiser

The network was trained on a blend: 0.6 times the mean squared error (MSE) plus 0.4 times a Pearson term. The writeup writes it as "0.6MSE + 0.4Pearson_corr"; since training minimises the loss, the correlation presumably enters with a minus sign. He kept the version with the best validation correlation. With MSE alone, the network's correlation was poor, while XGBoost did fine on MSE. He asked readers why.

![The same forecast at three sizes: MSE changes, Pearson stays at 0.117](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-10.webp)

The figure suggests part of the answer. I took a synthetic forecast with a true correlation of about 0.12 and scaled it. At full size its MSE is 1.770. At the ideal size it is 0.989. Shrunk almost to zero it is 1.002. So a perfect fit improves MSE by barely 1% over predicting nothing. A network trained on MSE alone gets almost all of its reward for making small predictions and almost none for the right shape. The Pearson term rewards shape directly. Boosted trees start from a constant and add small corrections, so they reach a sensible size without that struggle. This is my reading, not his.

He also found that plain SGD beat Adam and AdamW. He offered no reason. One commenter reported that a newer optimiser, Muon, did better still in his own runs; that person finished 99th, so it is an interesting note and nothing stronger. A CVaR version of the loss, which focuses on the worst errors, did not help.

### Validation

![A six by six grid: each fold validates on one two-month block and leaves out the blocks on either side](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-8.webp)

He divided the year into six blocks of about two months. To validate on one block, he also removed the block on each side from training. This is a wide moat. The label only looks ahead by minutes or hours, so a gap of a day would stop direct leakage. Two months does something else: it checks whether a pattern survives when the model has not seen anything nearby in time. That is close to the real test, which came after the training year.

![The winner's six fold scores with their mean of 0.131; the third is only 0.034](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-9.webp)

He listed the fold scores in the comments: 0.1961, 0.1598, 0.0338, 0.1420, 0.1457 and 0.1114. The average is 0.131. The spread matters more. The same recipe earned 0.196 in one period and 0.034 in another. He said leaving out the bad fold changed little. He also said validation was much higher than his public score, yet the two moved together, and that is what let him make decisions.

### What the winner tried that failed

- More regularisation after the reboot, every time.
- Adam and AdamW for the network.
- MSE alone as the network's loss.
- A CVaR generalisation of MSE.

### Can it be reproduced?

Partly. A reader, Long SanYe, rebuilt the pipeline from the text and reported in the comments that the fold scores tracked the winner's closely, with an average of 0.144. The best late submissions still reached only about 0.08 public and 0.10 private. That reader suspects the gap lies in the final column list, which was never published.

That is the most useful evidence we have about where the edge was. The recipe alone is worth about 0.10, which is top-30 territory. The remaining 0.04 came from which columns he chose, and perhaps from some luck. It also shows how a better validation average (0.144 against 0.131) can come with a worse test score.

## Rank 4: Chirag Mc, a linear model with a tree model beside it

Private 0.11474, public 0.10703. There is no writeup, but the [annotated notebook](https://www.kaggle.com/code/chiragmc/drw-crypto-market-prediction-chiragmc) contains the full code. It is the only prize-range solution with code that I found, so it deserves a close reading.

![The training year split in thirds with the middle held out, 72 columns split by sign, and a final blend of 68% ARD and 32% XGBoost](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-12.webp)

**What it does.**

1. Split the year into three equal parts. Hold out the middle one. Train on the first and last.
2. Drop 49 weak columns listed by hand, then keep the 72 with the highest F-score, a one-column-at-a-time measure of linear fit.
3. For each kept column, fit a one-variable regression and score it on the held-out third. Put columns with a positive score in one group and the rest in another.
4. Add `ask_qty`, `bid_qty`, `sell_qty` and `volume` to both groups.
5. On each group, train two models: ARD regression, a Bayesian linear model that pushes useless weights toward zero, and XGBoost.
6. Average the two groups within each model type, then blend 0.32 XGBoost with 0.68 ARD.

XGBoost was held back hard: each tree saw about 6.6% of the rows, with heavy penalties (`reg_alpha` 39, `reg_lambda` 75).

**What the code shows that the text does not.** The notebook describes the second group as columns with a negative relationship to the label, and multiplies them by -1. But a one-variable regression already learns the sign. If its score on the held-out third is negative, the relationship *reversed* between the training thirds and the middle third. That group holds unstable columns, not negative ones. Multiplying by -1 then has no real effect on a linear model or on trees. Separately, the code checks whether each ARD model scores below zero on the held-out third, and flips its predictions if so.

The text also describes the blend as 10% to 38% ARD with the rest XGBoost. For the submitted predictions the code does the opposite: XGBoost gets the smaller share. This was mainly a linear solution.

**Why it worked here.** The linear part is stable and the tree part is timid. Averaging models from two column groups spreads the risk that one group fades. The middle-third holdout uses both the oldest and the newest data for training, which a normal "last months" split does not.

**Assessment.** The held-out score of 0.119 is flattering, because the same third was used to sort columns and to compare blends. The final file was chosen for its public score. Against that, very few settings were tuned at the end, and its private result (0.115) landed near its estimates. That consistency is rarer in this contest than a high number.

**A near-twin.** [Gleb Shanshin's notebook](https://www.kaggle.com/code/gleb270/4th-place-drw-crypto-prediction) is titled "4th place" but he is not on the final board. He [wrote](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/598440) that his entry and Chirag Mc's both came from the same earlier public notebook, differing in a blend weight of 0.30 against 0.32. I could not find that original notebook, so this is his account. His simplified version keeps 70 columns and, tellingly, **throws away** every column whose held-out score is not positive. That is the cleaner response to a reversed relationship. He added that the simplified version was slightly better than his original.

## Ranks 2, 3 and 5 to 10

Farukcan Saglam (2nd, 0.11682), WangCai (3rd, 0.11663), MLFINANCE (5th, 0.11116), KIT (6th, 0.10999), allforfirefly (7th, 0.10993), Bearspaw bros (8th, 0.10914), Hitha arun (9th, 0.10824) and Tifyy (10th, 0.10706) have published no writeup that I could find. Their methods are unknown. The host reviewed code for the prize places, so second, third and fifth are known to DRW and not to us.

## Rank 11: Thian Liang, linear regression on 29 columns

Private 0.10664, public 0.10630. The [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/linearregression) is one page and describes the simplest strong solution in the contest.

![A long strip of 780 columns with only the last 29 kept, above twelve rows that each leave out one month](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-13.webp)

**What it does.** First remove constant and duplicate columns. Then remove columns one at a time *in file order*: drop the first, score, drop the next, score, until one is left. Each candidate set is scored by fitting on one month and testing on the next, then averaging. The final month is tested on the first. The best set was the last 29 columns, X752 to X780. Finally, fit 12 linear regressions, each leaving out a different month, and average them.

**Why it worked here.** Removing columns in file order sounds naive, yet it tests only about 780 nested sets instead of an astronomical number of combinations. Fewer tests mean less chance of being fooled. It worked because the file order carried meaning. The strongest columns sit at the end, probably because the firm's feature families were written out in sequence.

Independent evidence agrees. Rank 40 found X752 to be the single most correlated column. Rank 12's final list of 30 includes X752, X753, X757, X758 and X759.

**Assessment.** He reports a variant that did better: the last 50 columns and one regression on all rows gave 0.09877 public and **0.11127 private**. Fifth place, with a USD 5,000 prize, was 0.11116. A single linear regression would have been in the money by 0.0001. He could not have known, since its public score was lower.

He also noticed that scikit-learn 1.2.2 and 1.7 gave different predictions for the same linear regression, with the older version worse. He did not explain it. A likely cause is near-duplicate columns: when columns almost repeat each other, many sets of weights fit equally well, and the solver's numerical details decide which one you get. If two versions of a solver disagree on your data, treat it as a warning about the data.

## Rank 12: Anh Quang Phan, many windows of the same year

Team "reboot is all you need", private 0.10630, public 0.09397. The [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/top-13-solution) is titled "Top 13"; the final board has him 12th. The [repository](https://github.com/justpqa/drw-crypto-market-prediction) includes notebooks and the full tuning databases, so we can check the claims.

**What it does.** Take the 100 columns most correlated with the label and keep the 30 best by SHAP. Train XGBoost on those plus 11 interaction columns, and a two-layer network on the 30 alone. Blend equally. Every model is trained many times on different stretches of the year.

![Eighteen horizontal lanes showing training windows of 12, 6 and 3 months sliding across the year](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-14.webp)

There are 18 windows: the whole year, seven windows of six months, and ten of three months. With three seeds and two model types, that is 108 fits. (The code passes the same fixed seed to XGBoost inside the seed loop, so its three sets are identical. The number of distinct models is nearer 72.)

**Why it worked here.** A model trained on March to May learns one market; one trained on December to February learns another. If you do not know which market the test period resembles, averaging across windows is a hedge. The [README](https://github.com/justpqa/drw-crypto-market-prediction#readme) puts the gain at about 0.015 to 0.02 correlation, the largest single gain he reports.

![Best cross-validation scores from the repository's tuning databases for six setups](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-15.webp)

I read the best score from each tuning database:

| Setup | Best validation Pearson | Trials |
| --- | --- | --- |
| XGBoost, all 100 columns | 0.097 | 200 |
| XGBoost, 30 columns | 0.101 | 400 |
| XGBoost, 30 columns plus market columns | 0.094 | 100 |
| XGBoost, 30 columns plus interactions | 0.112 | 600 |
| Network, 30 columns | 0.133 | 400 |
| Network, 30 columns plus interactions | 0.187 | 100 |

These are best-of-many-trials figures with unequal trial counts, so they are optimistic. Three things still stand out. Cutting from 100 columns to 30 did no harm. Adding order-book quantities hurt, which he traces to the reboot: once those columns were normalised, ratios between them lost their meaning. And the highest score was the one he **refused to use**. The network with interactions reached 0.187 in validation but was unstable on the leaderboard, so he went back to the plain version.

**Assessment.** That refusal is the most instructive decision in the repository. A jump from 0.133 to 0.187 in a problem where the winner scored 0.14 should prompt suspicion, not joy. He credited luck for his rank, and his jump from 259th supports that in part, but the windowed ensemble gave luck something sturdy to act on. One portability note: his prediction code scales the test rows by the test set's own average and spread. A live system could not do that, and a strict reading of the "each row on its own" rule would question it too.

## Rank 16: "for ulas!", three rankings and nested validation

Private 0.10439. A team of four, with a [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/private-17-solution) about process. It never names the model.

- **Nested validation.** The outer split respects time and correlated well with the leaderboard. Inside each outer training set, ordinary K-fold picks the settings. They found K-fold gave steadier settings there. The Optuna search tool optimised only the outer, time-ordered score.
- **Three rankings.** LOFO removes one column and measures the damage. SHAP measures influence on predictions. mRMR prefers columns related to the label but not to each other. They combined all three.
- **Train against test check.** They compared the distributions of the top columns in the training and test sets, to judge which would generalise.
- **Interactions**, then a final fit on the whole year.

**Assessment.** The three rankings fail in different ways, so their agreement means more than any one of them. With near-copies, for example, LOFO reports that nothing matters, because a copy steps in; mRMR handles that case. The distribution check is cheap, but it only catches columns whose *values* shift. A column can keep the same distribution while its link to the label dies, and that was the winner's diagnosis of this dataset. The check also uses the test set to guide modelling, which sits close to the line in the rules.

## Rank 19: Rafał Pawłowski, averaging without limit

Private 0.10284, after second place on the public board at 0.16228. The [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/rafa-paw-owski-lost-in-space-solution) describes one trick applied with great patience.

![Strided subsets: one full strip, two combs, four combs, so neighbouring minutes go to different models](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-16.webp)

**What it does.** He used AutoGluon, a tool that trains and stacks many model types, on hand-chosen and hand-made columns. (AutoGluon could not find good columns from the full set, he said in the comments.) The first solution trains on all rows. The second averages two models, one on even rows and one on odd rows. The nth averages n models, each trained on every nth row. He went up to 100.

**Why it worked here.** Neighbouring minutes are near-copies, because the label is smooth. Training on every 100th row loses far less information than it seems, and it makes the rows within each subset more independent. Averaging many such models cuts variance.

**Assessment.** The recipe attaches to any model, which is its charm. Its limits are cost and scope. He gave the host a one-in-a-hundred version because the full one took too long to run. And averaging reduces variance, not a shared mistake. Every subset spans the same year, so all the models believe the same fading columns. Rank 12 split the year into *windows*, which do disagree about regimes. The result fits: Pawłowski's score fell from 0.162 to 0.103. His own verdict in the comments was "A simple linear regression could win it."

## Rank 24: EL Younes, choosing rows by leaderboard

Team BOOBA, private 0.10042, public 0.11978. The [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/emphasizing-data-quality-over-model-complexity-2nd) claims "2nd and 25th place". His [24th-place notebook](https://www.kaggle.com/code/youneseloiarm/drw-24th-place-in-the-private-lb) shows the same public score as the team's final entry. For the other, he [says](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/598440) the host removed it during review, for reasons he disputes. The final board has someone else in second, so treat "2nd place" as his claim.

**What it does.** The model is a linear regression on 450 columns, many of them sums, averages and extremes over two ranked lists of features. The work is in choosing rows. He grouped the training data by hour, clustered the hours, removed a cluster, and submitted. If the public score rose, the cluster stayed out. The notebook contains a typed-in list of about 1,500 hours to train on, out of 8,784 in the year. The [other notebook](https://www.kaggle.com/code/youneseloiarm/drw-2nd-place-in-the-private-lb) does the same with individual minutes, loaded from a file.

**Assessment.** Do not copy this. The idea that some periods teach the wrong lesson is reasonable, and rank 40 gained from removing extreme rows. The problem is the judge. Selecting rows by public score fits the training set to half the test set. The rules say the test set may not be used "to aid the modeling process", and participants with five submissions a day have plenty of chances to fool themselves. When a reader asked about cross-validation, he replied that he had focused on the leaderboard because it covered 49% of the data. The same filter driven by a held-out period would be a legitimate experiment.

## Rank 40: durvorezbariq, a careful linear model

Team KYP, private 0.09454, public 0.07329. The [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/a-short-crypto-alpha-chasing-race) is the best teaching text of the set.

- **Forward selection.** Start empty, and add a column only if validation improves by more than the third decimal. The final model has 22 columns: the 15 most correlated with the label, six order-imbalance measures, and one leverage feature.
- **The leverage feature.** For each row, compute how unusual its combination of inputs is, using the diagonal of the regression's hat matrix. High leverage means the row sits far from the crowd and can pull the fitted line toward itself. He used this number as an input, as a gauge of fat tails.
- **Removing high-leverage rows** and smoothing had the largest effect on stability, and improved both validation and leaderboard scores.
- **Leaving large labels alone.** Clipping extreme labels made things worse. When he kept the extremes in training but dropped the top 2% from evaluation, the score rose by 0.015. So his model was losing points on exactly those rows, and he saw them as the place with the most left to gain.
- **Two bets.** With two final submissions allowed, he aimed one at the leaderboard and one at validation.

**Assessment.** Note the distinction, which many people blur. Rows with extreme *inputs* distort a linear fit and can be removed. Rows with extreme *labels* are where Pearson is decided, as minute 4 showed in the worked example, and should stay. The leverage feature has a catch in live use. Its scale depends on the set of rows used to compute it, so it must be computed from the training matrix and applied to each new row.

## The remaining solutions

**Rank 197: ahmed Maalej, a search over column masks.** This [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/optuna-based-feature-selection-for-anonymized-tabu) appeared in April 2026. Instead of ranking columns, he let Optuna switch each one on or off, scoring each subset with LightGBM over five folds and adding a small penalty for size. That took about 600 columns to 270. Ten autoencoder features followed, then LightGBM, XGBoost and an MLP, stacked with ridge regression. His team TruthMiner scored 0.07392. *Assessment:* judging whole subsets respects interactions, which ranking cannot. But 600 switches allow 2 to the power 600 subsets, and a search over that space with a noisy judge will find lucky ones. Keeping 270 columns, against the winner's 30, leaves much more to fade. The writeup does not say whether the folds respected time.

**Rank 447: Inga Kuznetsova, partial least squares as a ranking.** Partial least squares (PLS) builds a few combined columns chosen to move with the label. She used its weights to rank the originals, kept the top 25, and gave them to XGBoost. The [thread](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/593940) reports 0.092 private from a public score of 0.054, rising to 0.0976 with engineered columns. She had not selected it, and her final entry scored 0.05873. A [later notebook](https://www.kaggle.com/code/kuzn137/xgboost-with-90-pls-vip-features-score-0-1005) uses 90 columns ranked by a related importance measure, with 0.1005 in the title. *Assessment:* PLS handles near-copies gracefully, because it ranks directions first and columns second, in one quick fit. For a dataset like this, it is the ranking I would try before SHAP.

## The technique matrix

![Matrix of eleven techniques against ten solutions, with filled cells where the source reports the technique](/imgs/blogs/kaggle-drw-crypto-market-prediction-solutions-17.webp)

The matrix has ten columns because Gleb Shanshin's entry repeats rank 4. A blank means "not reported", which is weaker than "not used". Reading across:

- **All but one cut the columns down**, by grouping, SHAP or another ranking. The exception, rank 24, kept 450 columns and selected rows instead.
- **Linear models appear at 4th, 11th, 24th and 40th.** The winner agreed: "Linear models are powerful."
- **Only the winner combines** duplicate removal, SHAP agreement, combined columns, autoencoder features and a correlation-aware loss. No other published solution reports training on the metric.
- **Averaging over rows or time windows** appears in four, and never in the winner's text.

## What did not work

| Attempt | Who | What happened |
| --- | --- | --- |
| Stronger regularisation after the reboot | 1st | Every version scored lower |
| Adam and AdamW for the network | 1st | Worse than plain SGD |
| MSE alone for the network | 1st | Poor correlation |
| CVaR version of MSE | 1st | No gain in validation |
| MLP on 19 selected columns | 4th | Weak signal, left out of the blend |
| Order-book quantities after the reboot | 12th | Useful before, harmful after |
| Supervised autoencoder with MLP | 12th | No gain, though an autoencoder helped the winner |
| Interactions in the network | 12th | High validation, unstable on the leaderboard |
| Incremental PCA | 12th | About 100 components for 80% of variance, no help in modelling |
| Automatic column selection on the full set | 19th | Could not find good columns |
| Clipping extreme labels | 40th | Often lowered the score |
| Powers, logs and similar transforms | 40th | Only the leverage feature and regime-aware features stayed |

Two rows contradict each other in a useful way: autoencoders helped first place and failed for twelfth. Techniques in this contest depended on what they were fed.

## Lessons

1. **Remove copies before you rank.** Importance scores mean little while ten columns carry the same signal.
2. **Demand agreement across periods.** Keep what matters in every fold, not what matters on average.
3. **When performance fades, ask which inputs died.** More penalty cannot fix a dead input; spreading the bet can.
4. **Match the loss to the metric when the signal is tiny.** With 2% of variance explained, squared error barely notices a good forecast.
5. **Measure your noise floor with smooth forecasts.** Independent random numbers make it look several times smaller than it is.
6. **Run the linear model first and take it seriously.** Here a one-line regression, submitted but not relied on, scored above fifth place.
7. **Distrust your best validation number.** Rank 12 dropped his highest, and the attempt to rebuild the winner scored higher in validation and lower on the test.
8. **If you host a contest, a fixed small seed is not a lock.** Smooth data lets anyone test seeds until one fits. DRW said it plans to use Kaggle's time-series API next time, which serves rows one step at a time. [Jane Street's 2024 contest](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) shows that format.

## What does not transfer to a real trading desk

- **Shuffled, isolated rows.** A desk always knows the last minute. The rule that made this contest fair also removed the most natural inputs.
- **A score without costs.** Pearson ignores fees, the bid-ask spread and market impact. A forecast of a smoothed minute-level return may be real and still too small to pay for the trades.
- **One asset, one year.** Desks spread weak forecasts over many assets. A correlation of 0.14 on one series is a single concentrated bet with fold scores between 0.03 and 0.20.
- **Finished features.** The 780 columns came out of DRW's production systems. In practice, building them is most of the job.
- **A frozen model.** Everyone learned from one year and predicted roughly another, with no updates. With columns that fade, a desk would retrain regularly and watch each input, as in [Optiver's Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions).

What does transfer is the discipline: strip out duplicates, demand stability, measure luck honestly, and keep a linear model beside the clever one.

## References

Ranks and final scores come from the competition's final leaderboard after the host's review. All other numbers are as each author reported them, except where the text says they were read from code or computed here.

**Competition**

- [Overview](https://www.kaggle.com/competitions/drw-crypto-market-prediction)
- [Data description](https://www.kaggle.com/competitions/drw-crypto-market-prediction/data)
- [Leaderboard](https://www.kaggle.com/competitions/drw-crypto-market-prediction/leaderboard)
- [Host clarification on future peeking](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588839)
- [Leaderboard reboot](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/589052)
- [Final review process](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/591259)
- [Winners announcement](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/599017)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | Tony271YnoT | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st) |
| 2nd | Farukcan Saglam | no writeup |
| 3rd | WangCai | no writeup |
| 4th | Chirag Mc | [notebook](https://www.kaggle.com/code/chiragmc/drw-crypto-market-prediction-chiragmc) |
| 5th | MLFINANCE | no writeup |
| 6th | KIT | no writeup |
| 7th | allforfirefly | no writeup |
| 8th | Bearspaw bros | no writeup |
| 9th | Hitha arun | no writeup |
| 10th | Tifyy | no writeup |
| 11th | Thian Liang | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/linearregression) |
| 12th | reboot is all you need | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/top-13-solution) |
| 16th | for ulas! | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/private-17-solution) |
| 19th | Rafał Pawłowski | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/rafa-paw-owski-lost-in-space-solution) |
| 24th | BOOBA (EL Younes) | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/emphasizing-data-quality-over-model-complexity-2nd) |
| 40th | KYP (durvorezbariq) | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/a-short-crypto-alpha-chasing-race) |
| 197th | TruthMiner (ahmed Maalej) | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/optuna-based-feature-selection-for-anonymized-tabu) |
| 447th | Inga Kuznetsova | [thread](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/593940) |
| Not on the final board | Gleb Shanshin | [notebook](https://www.kaggle.com/code/gleb270/4th-place-drw-crypto-prediction) |

**Code and earlier work**

- [Rank 12 repository](https://github.com/justpqa/drw-crypto-market-prediction)
- [EL Younes, 24th place notebook](https://www.kaggle.com/code/youneseloiarm/drw-24th-place-in-the-private-lb)
- [EL Younes, disputed 2nd place notebook](https://www.kaggle.com/code/youneseloiarm/drw-2nd-place-in-the-private-lb)
- [Inga Kuznetsova, 90 PLS-ranked columns](https://www.kaggle.com/code/kuzn137/xgboost-with-90-pls-vip-features-score-0-1005)

**Discussion threads**

- [Feature selection and analysis](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/580617)
- [The label as an AR(1) process](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/585756)
- [Is the label the BTC price change?](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/580239)
- [The order of the test rows](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/588610)
- [Breakaway leaderboard scores](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/584032)
- [Validation against leaderboard](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/583000)
- [Public and private score reversal](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/593920)
- [Delay in results](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/598440)
- [Community competition, no medals](https://www.kaggle.com/competitions/drw-crypto-market-prediction/discussion/584811)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions)
- [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
