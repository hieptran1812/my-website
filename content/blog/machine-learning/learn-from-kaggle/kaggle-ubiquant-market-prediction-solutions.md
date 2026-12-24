---
title: "Kaggle Ubiquant Market Prediction: a time-step average, a transformer over stocks, and five scoring updates"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Every published solution from Kaggle's Ubiquant Market Prediction, explained: why the winner added 100 per-time-step feature means, how a transformer read the whole cross-section, what the five-update forecasting phase did to the leaderboard, and which of it transfers to a real desk."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "quantitative-finance", "lightgbm", "tabnet", "transformer", "cross-validation", "pearson-correlation", "feature-engineering"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 28
---

> **TL;DR.** Ubiquant, a Beijing quantitative fund, asked 2,893 teams to predict an obfuscated return-like `target` for thousands of investments from 300 anonymised features. The score was the Pearson correlation across investments, computed separately at every time step and then averaged, on market data that did not exist when submissions closed. The winner, K I Y, scored **0.126987** with LightGBM and TabNet on the 300 raw features plus **100 columns that hold the average of a feature over all investments at that time step**. Rank 2 used the same idea, rank 8 averaged every feature, and rank 3 skipped it and let a transformer attend across all investments. **The lesson:** when the metric only compares stocks with each other inside one moment, the model has to know what that moment looks like.

![A grid of investments by time step with one column averaged into a market feature](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-1.webp)

The picture above is the whole winning trick in one frame. Take one time step, look down the column of all investments, average one feature, and write that average back onto every row. The rest of this post explains why such a plain operation is worth so much here, what the other top teams did instead, and how much of the final ranking you should trust. It is part of a series that starts with [how Kaggle market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work).

I found **7 solution writeups from final-standings teams** (ranks 1, 2, 3, 5, 7, 8 and 17), and all seven are covered below, along with the method threads that competitors posted before the final results. Ranks 4, 6, 9 and 10 published nothing I could find, and I do not guess what they did.

## The game in plain language

Think of a long table. Each row is one investment at one moment. There are 300 columns of numbers, named `f_0` to `f_299`, that Ubiquant calls features generated from market data. The winning team describes them as the host's "alphas", the quant word for hand-built signals that are supposed to predict returns. There is one more column, `target`, which the host describes only as "an obfuscated metric relevant for making trading decisions".

You are given that table for a long stretch of history. Then you hand in a notebook, and it is run on history that happens afterwards. At each moment your notebook receives the rows for that moment, returns one number per investment, and only then gets the next moment. The [data page](https://www.kaggle.com/competitions/ubiquant-market-prediction/data) puts it this way:

- `time_id` identifies the moment. The ids are in order, but the real time between them is not constant, and the host warned it "will likely be shorter for the final private test set".
- `investment_id` identifies the instrument. Not every investment is present at every moment.
- About one million test rows are served by a time-series API, one `time_id` per batch, so a model cannot peek forward.

The host never says these are Chinese A-shares. Competitors inferred it: the winner plots the Shenzhen index over the competition period, and the rank 17 team reasons about Chinese trading suspensions. Treat "A-shares" as a strong community reading, not a fact from the data page.

### The budget

This was a code competition: notebooks with no internet, up to 9 hours on CPU or GPU. Time was rarely the problem. **Memory was.** The table has millions of rows and 300 float columns, the notebook had about 13 to 16 GB of RAM depending on the setup each team reports, and several winners designed their models around that ceiling. Prizes were USD 100,000 across ten places, with USD 40,000 for first.

## The metric, with a worked number

The [evaluation page](https://www.kaggle.com/competitions/ubiquant-market-prediction/overview/evaluation) is one sentence: the mean of the Pearson correlation coefficient for each time id. Written out, with $\hat y_t$ the vector of predictions for all investments at time $t$ and $y_t$ the vector of targets:

$$
\text{score} = \frac{1}{T} \sum_{t=1}^{T} \operatorname{corr}(\hat y_t, y_t)
$$

Pearson correlation measures how well two lists move together on a straight line, from -1 to +1. Here is one time step with five investments:

| Investment | Prediction | Target |
| --- | --- | --- |
| A | 2 | 1.0 |
| B | 1 | 0.2 |
| C | 0 | 0.4 |
| D | -1 | -0.6 |
| E | -2 | -1.0 |

Both columns average to zero, so the correlation is the sum of products divided by the geometric mean of the sums of squares: $4.8 / \sqrt{10 \times 2.56} = 0.949$. Flip every prediction and you get -0.949. Replace every prediction $p$ with $10p + 3$ and you still get 0.949. Keep the same predictions against a noisy target of (0.3, -0.5, 0.1, 0.4, -0.3) and the score falls to 0.122, which is about where the best teams in this competition ended up.

![One time step scored: a tight scatter at 0.949, the same ranking rescaled, and a noisy step at 0.122](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-2.webp)

Three consequences drive every solution in this post:

1. **Level and scale are free.** Adding a constant to all predictions at one time step, or multiplying them all by a positive number, changes nothing. Predicting whether the market goes up is worth zero.
2. **Every time step counts the same.** A thin moment with 200 investments weighs as much as a crowded one with 3,000.
3. **A constant prediction is punished.** A submission with only one prediction value scores -1.

So the job is to rank investments against each other, again and again. Keep consequence 1 in mind. It makes the winner's trick look impossible at first sight.

## Data, validation and the forecasting phase

The timeline had two phases. Training ran from January 18, 2022 to a final submission deadline of April 20 (extended 48 hours after reports that people could not submit). After that, nobody could change code. The two notebooks each team had selected were rerun on newly arrived market data about every two weeks until July 18, 2022, and the scores accumulated over **five updates**.

One detail shaped several solutions. A file called `supplemental_train.csv` was noise during the competition, and after the lock it was replaced by the period that had been used for the public leaderboard. A notebook that reads it and trains at inference time therefore gets fresher data for free, if it survives the memory peak.

![Timeline of training data, the public leaderboard window, the supplemental refill and five forecasting updates, with purged folds underneath](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-3.webp)

### What a sound split looks like here

Ordinary K-fold shuffles rows, so the model trains on rows from the same moment it is tested on, and on rows from the future. The usable schemes all split on `time_id`:

- **Time-series split:** train on a prefix, validate on the block after it.
- **Purged K-fold with embargo:** folds are contiguous blocks of time, and a few time steps next to each validation block are removed from training, so that overlapping target windows cannot leak across the boundary. Ranks 1, 2 and 5 used a variant.
- **Last-k holdout:** validate on the final $k$ time ids. Rank 3 used $k$ of 100, 200 and 300.

A competitor's [GroupTimeSeriesSplit thread](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/304036) made the case early, and the [CV against leaderboard thread](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/303627) shows why it mattered: one participant reported about 0.16 cross-validation when grouping by `time_id` and 0.23 to 0.24 when grouping by `investment_id`, on the same data.

### The shake-up

The public leaderboard was computed on history that competitors could iterate against, and it was not a guide to the future. Public scores of 0.15 and above were common. The final winner scored 0.126987, and the field behind was far lower.

![Rank trajectories of four top teams across the public board and five updates](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-4.webp)

The trajectories above are reported by the teams themselves. Rank 3 went from below 900th on the public board, through a failed first update, to 7th, 7th, 4th and 3rd. Rank 5 went from 1,344th to 16th, 24th, 11th, 13th and 5th. Rank 8 went from about 900th to 8th. A competitor posted a thread titled [Public LB 10th, first rerun 1850th](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327574), and Fritz Cremer's shake-up plots, cited there, showed little relationship between rank at update 1 and rank at update 2.

The reruns also broke notebooks. Kaggle staff reported a submission failure rate of roughly 15% on the [first update](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/324898). The host's [FAQ](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/328221) blames causes such as hard-coded `time_id` to calendar mappings, memory use with no stress test, and runtime with no margin.

## Winner: K I Y, "our betting strategy"

K I Y (yuuniee, Karbitrage and kimimgo) scored 0.126987, ahead of rank 2 by 0.0038. Their [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy) is short and candid, including the line that they were "lucky enough that the market conditions made our model smile".

The pipeline is:

1. Concatenate `train.csv` and `supplemental_train.csv`, keep the last 2.4 million rows.
2. Build 300 raw features plus 100 time-step means.
3. Train LightGBM (RMSE loss) and TabNet (MSE loss), 5 folds each, with Pearson correlation as the evaluation metric.
4. Average the ten models.

### The 100 extra columns

The code is worth reading closely, because it does something slightly different from "the top 100 features":

```python
features = [f'f_{i}' for i in range(300)]
corr = train_df[features + ['target']].corr()['target'].reset_index()
corr['target'] = abs(corr['target'])
corr.sort_values('target', ascending=False, inplace=True)
best_corr = corr.iloc[3:103, 0].to_list()

for col in best_corr:
    mapper = train_df.groupby(['time_id'])[col].mean().to_dict()
    train_df[f'time_id_{col}'] = train_df['time_id'].map(mapper).astype(np.float16)
```

The sorted list starts with `target` itself, whose correlation with itself is 1. Starting the slice at position 3 therefore skips the target and also the two features most correlated with it. The writeup does not explain that choice, so I will not invent a reason.

At inference the same columns are built from the batch the API serves, which holds every investment for one `time_id`. That is legal and causal: the mean uses only features observed at that moment, never a target.

The team reports the effect on a single LightGBM: **cross-validation from 0.141 to 0.154, and public leaderboard from 0.141 to 0.149**. That is +0.013 and +0.008, from columns that carry no per-investment information at all.

### Why a column that is constant within a time step can help

Here is the puzzle. The metric ignores any constant added at one time step. A time-step mean is constant across investments at that moment. In a linear model, `prediction = a * feature + b * mean` differs from `a * feature` only by a constant inside each step, so the score at that step is identical.

The answer is **interactions**. A tree or a neural network can use the mean to decide *how* to read the other columns. A tree can split first on "is the market-wide value of this feature high today?" and then rank investments by a different feature, or in the opposite direction, on each side of the split. The mean never ranks anything. It tells the model which ranking rule applies.

![A tree splits on the time-step mean, and the same stock-level alpha ranks in opposite directions on each side](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-6.webp)

A toy makes this checkable. Below, a hidden market state flips the sign of a stock-level signal `g`. Each row sees only a noisy view `f_mkt` of the state, but averaging `f_mkt` over 200 stocks recovers it well.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GBM

rng = np.random.default_rng(0)
T, N = 600, 200                                  # time steps, stocks per step
t = np.repeat(np.arange(T), N)
regime = rng.standard_normal(T)[t]               # hidden market state per time step
f_mkt = regime + rng.standard_normal(T * N)      # a noisy per-stock view of it
g = rng.standard_normal(T * N)                   # a stock-specific alpha
# the alpha works with one sign in up markets and the other in down markets
y = 0.10 * g * np.sign(regime) + rng.standard_normal(T * N)

def time_mean(x):                                # one number per time step
    return (np.bincount(t, weights=x) / np.bincount(t))[t]

def score(pred, mask):                           # competition metric
    return np.mean([np.corrcoef(pred[mask & (t == s)], y[mask & (t == s)])[0, 1]
                    for s in np.unique(t[mask])])

train, test = t < 450, t >= 500                  # a 50-step gap in between
raw = np.column_stack([g, f_mkt])
plus = np.column_stack([g, f_mkt, time_mean(f_mkt)])
for name, X in (("raw features only ", raw), ("plus time-step mean", plus)):
    m = GBM(max_iter=150, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
    m.fit(X[train], y[train])
    print(f"{name}  mean Pearson = {score(m.predict(X), test):.4f}")

# the mean is constant inside a step, so on its own it cannot rank anything
a = score(g, test)
b = score(g + 5.0 * time_mean(f_mkt), test)
print(f"g alone {a:.4f}   g + 5 * mean {b:.4f}")
```

The output:

```console
raw features only   mean Pearson = 0.0375
plus time-step mean  mean Pearson = 0.0909
g alone -0.0084   g + 5 * mean -0.0084
```

The last line is the constant-shift argument, confirmed to four digits. The first two lines are the interaction argument: the same model, given one extra constant-per-step column, scores more than twice as high. The raw model is not at zero because one noisy per-row view of the state still helps a little. The toy is built so that the effect is large, so read it as a mechanism, not as an estimate of the size on Ubiquant's data.

**Assessment.** This is, as far as the published evidence goes, the single largest identified gain in the competition. It is cheap to compute, causal, and it works for any model that can form interactions. It is also very transferable: market-wide averages, sector averages and dispersion are ordinary conditioning variables on a real desk. The weakness is that the selection of *which* 100 features used target correlation over data that includes validation periods, a mild selection leak that would inflate the CV gain somewhat. The public leaderboard delta of +0.008 is the cleaner number.

### Rows against columns

The 100 columns did not come free. The writeup says RAM was stable up to about 2.5 million rows on a 13 GB machine, and they dropped another 100,000 for safety. So the choice was more history or more features. They tested it on purged and time-series splits and judged that extra features had the better probability of improving the score.

One wrinkle: the writeup writes the sampling as `(train.csv + supplemental_train.csv)[2400000:]`, which in Python would *drop* the first 2.4 million rows, while the prose says they used the last 2,400,000 rows. I follow the prose, which matches their memory arithmetic.

![Memory budget: rows kept against columns added, with the reported cross-validation and leaderboard gains](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-5.webp)

**Assessment.** Dropping the oldest rows is doubly convenient: it saves memory and it weights the model toward the recent regime. The writeup does not separate the two effects, so we cannot say how much of the choice was about recency.

### Models and the ensemble

LightGBM was chosen for the most consistent agreement between cross-validation and leaderboard. TabNet, a neural network that picks features with a learned attention mask at each decision step, was added because it ensembled best while staying reasonably stable. Some custom MLPs improved the leaderboard score of the ensemble, and the team **left them out** because their cross-validation was unstable. The final blend is the plain mean of five LightGBM fold models and five TabNet fold models.

**Why it worked here.** The two learners fit the same columns with different inductive biases, so their errors are partly independent, and Pearson rewards the reduction in noise directly. **Assessment:** the discipline matters more than the choice of TabNet. Rejecting a model that helps the public board but not your own validation is the habit that survives a shake-up.

### Validation and training used different splits

Feature engineering and hyperparameters were judged with PurgedGroupTimeSeries and TimeSeriesSplit. The final fit used plain KFold or GroupKFold, which lets folds train on data later than their validation block. They checked this with a self-test: train on `time_id` 0 to 1000, test on 1001 to 1202. The winner was "limited training KFold", meaning early stopping plus a cap on boosting rounds and epochs.

**Assessment.** This is sensible when the test set lies entirely in the future: every historical row is then past data, and the only risk is using a stopping point tuned on leaked folds. The cap is the guard. It would be wrong to copy the KFold without the cap, or to quote its fold scores as honest forecasts.

### The control submission

Their second notebook went the other way: no supplemental data, LightGBM plus MLP plus CatBoost, about 150 extra features and "unlimited" training apart from early stopping. It scored **0.115796**, silver range, against 0.126987 for the first. The gap is 0.0112.

![The two selected submissions side by side, with everything that differed between them](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-7.webp)

The team suspects the missing supplemental data or overfitting. **Assessment:** both are plausible, but the two notebooks differ in data, model set, feature count and training length at once, so this is not an ablation. It tells you the package mattered, not which part.

### What the winner tried that failed

- Pruning features by importance and correlation: no meaningful numerical evidence for removing any.
- Custom MLPs: leaderboard gains, unstable cross-validation, excluded.
- The control package above: a full medal tier lower.

A commenter under the writeup noted that their entry led at every update the commenter had seen. That is a stronger sign than one final number, though it is a commenter's observation and not a published log.

## Rank 2: Davide Stenner, robust validation and five LightGBMs

Stenner scored 0.123175 and describes the model as simple, with the effort spent on making code robust to bugs and overfitting ([writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg)). The reported path across updates was 34th (0.0828), 12th (0.1159), 4th (0.1331), 2nd (0.1282) and 2nd (0.123175).

The features come in three blocks:

- **300 raw columns.**
- **100 time-step means** of the features most correlated with the target, with the correlation measured on the latest 1,000 `time_id`s that had more than 31 observations.
- **5 row-wise statistics** per investment and time: the mean, standard deviation, 10th, 50th and 90th percentiles taken *across* the 300 features. In a comment they call this a summary of everything known about one asset at that moment.

![The three feature blocks for one row: raw values, column averages down the time step, and statistics across the row](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-8.webp)

Note the two directions. A time-step mean runs **down** the table (one feature, all investments). A row statistic runs **across** it (one investment, all features).

**Why it worked here.** The first block gives the same conditioning information the winner had. Selecting features on the latest 1,000 time steps tilts the choice toward signals that still work, which matters when alphas decay. The row statistics give a tree something it cannot easily build itself: a mean over 300 columns would take hundreds of splits to approximate.

Validation was purged K-fold with an embargo. Five LightGBMs used RMSE and correlation, with the number of trees chosen from the cross-validation correlation as a whole rather than stopping each fold on its own. In the comments Stenner adds that they used a plain pooled correlation, not the per-time-id mean, because the two tracked closely.

**What did not work:** the [denoising autoencoder plus MLP from Jane Street](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/224348) that had won an earlier competition, feature neutralisation, and PCA.

**Assessment.** A very strong baseline design, and the one I would copy first. Choosing one common tree count from the whole CV curve is the quiet good idea: per-fold early stopping on noisy financial folds picks a different, flattering number each time. No ablation is reported, so the value of the row statistics is unknown.

## Rank 3: hyd, a transformer over the whole cross-section

hyd scored 0.120538 with a model unlike anything above it ([writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/hyd-3rd-place-solution-5-seeds-ensemble-transforme)):

- A 6-layer transformer whose sequence is **the investments at one time step**, with `max_seq_length` 3,500. hyd confirmed in a comment that each sample is one set of up to 3,500 investments.
- Input: the 300 raw features only.
- Loss: the Pearson correlation itself, computed per sample, which here means per time step.
- Augmentation: random zeroing of feature values, plus random masking of investments in the sequence.
- Training: 10 epochs on the training data and 3 on the supplemental data, 5 seeds averaged.

A sequence model normally reads words in order. Here there is no order. Each token is a stock, and self-attention lets every stock compare itself with every other stock at that moment.

![Attention across the stocks of one time step, with one stock masked and the loss computed over the same group](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-9.webp)

The loss for one time step is simply the negative of the metric:

$$
L_t = -\frac{\sum_i (\hat y_{it} - \bar{\hat y}_t)(y_{it} - \bar y_t)}{\sqrt{\sum_i (\hat y_{it} - \bar{\hat y}_t)^2} \, \sqrt{\sum_i (y_{it} - \bar y_t)^2}}
$$

**Why it worked here.** Attention can compute market averages, and much richer comparisons, inside the network. That explains the most interesting line in the writeup: hyd tried per-`time_id` mean features and they did **not** help ("Maybe I'm wrong"). Ranks 1 and 2 handed the cross-section to a model that sees one row at a time. Rank 3 used a model that sees all rows together, so the handed-over summary was redundant. Both are routes to the same information.

The loss matters too. Mean squared error spends effort on getting levels right, which the metric ignores. A correlation loss over the same group the metric uses spends nothing on it.

**What did not work:** feature clipping, per-time-step means, correlation-based feature selection, sample selection or weighting, target normalisation or clipping. LightGBM, an MLP and a 1D CNN all scored below the transformer, so hyd did not ensemble them.

**Assessment.** The most architecturally interesting solution and the one that scales best to richer data, since it needs no hand-made cross-sectional features. It costs GPU training and is harder to debug. Five seeds is doing real work: with a signal this weak, a single seed's score is a lottery ticket. The writeup gives no ablation for the loss or the augmentation, so their separate contributions are unknown.

## Rank 5: ricopue, one small network

Ricardo Colomer scored 0.119853 with a goal of making the notebook "as simple and stable as possible" ([writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/ricopue-5th-place-solution-single-nn-model)):

- Training data: `train.csv` with `time_id` above 599, plus the supplemental data.
- Target: log transformed, with 127 outlier rows removed.
- Features: no engineering, only sklearn's `QuantileTransformer`.
- Model: four dense layers, Adam, MSE loss, watching RMSE and a weighted correlation.
- Validation: custom cross-validation with 20 folds and a 10 `time_id` purge.

In the comments the author gives the exact target treatment: `np.log1p(target * 0.1)`, after removing rows beyond 8 standard deviations.

![The target transform: a near-linear curve in the middle that compresses the upper tail and stretches the lower one, with a note on the 127 removed rows](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-10.webp)

**Why it worked here.** The quantile transform maps each feature to a fixed distribution, so a feature whose scale drifts or spikes cannot blow up the network. Trimming 127 rows stops a few extreme targets from dominating a squared loss. The log transform is gentle: a target of +3 maps to 0.262 and -3 maps to -0.357, against ±0.3 for a straight line, so it compresses large gains and stretches large losses a little. Dropping the first 600 time steps removes the oldest regime.

**Assessment.** A reminder that a small, well-regularised network with honest preprocessing can sit 0.0071 from first place. The part I would question is the asymmetry of `log1p`: nothing in the writeup says it was intended, and a symmetric transform would be the more natural default. No comparison is reported either way. The writeup also does not say whether the 20 folds produced 20 models in the final submission.

## Rank 7: Wenrui Kong, one LightGBM and a large private feature pool

Kong, who says they work at a small Beijing hedge fund, scored 0.119420 with a single LightGBM, no ensemble and **no supplemental data** ([writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/wenrui-kong-7th-place-solution-single-model-no-sup)).

The published facts are these. Parameters were tuned by hand, with no tuning package. `extra_trees` was set to `True`, which gave "steady improvement when the number of trees goes large". The model takes **900+ features** selected from an even larger pool, and what they are is deliberately undisclosed. Validation was a standard `TimeSeriesSplit`. As a control, the second submission was a similar model on the 300 raw features only, and it scored **0.112**, outside the medals.

![Two bars: the same kind of single LightGBM on 300 raw features and on more than 900 engineered ones](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-11.webp)

**Why it worked here.** `extra_trees` makes LightGBM choose split thresholds at random instead of searching for the best one. Each tree is weaker and less tied to the noise of the training window, so adding many of them keeps helping where an ordinary booster starts to overfit. The feature pool is the other half: the difference to the control is about 0.0074.

**Assessment.** The control makes this the cleanest feature-engineering evidence in the competition, although "similar model" is not "identical model" and 0.112 is rounded. It cannot be reproduced, since the features are secret. `extra_trees` is the portable part, and it costs one line. Kong attributes the win partly to other people overfitting the public leaderboard.

## Rank 8: kaggle doer, two big model groups, a hand-made rule and a regime bet

This team scored 0.119292 ([writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution)) with three ingredients: 10 copies of one LightGBM, 30 copies of one neural network, and a model built by hand. The copies differ only in initial randomness, and are there to average it away.

**Features.** The raw 300, the per-`time_id` mean of **every** feature, and, for 20 hand-picked features, the investment's own rolling mean minus its current value. The 16 GB limit forced a split of the dataset in two, which they say made no difference distinguishable from chance.

**The hand-made rule model.** For each feature they asked: when the value sits further above or below its own running average, does the probability that the target is positive move steadily in one direction? Features with a jumpy pattern in any of many random baskets of investments were thrown out. Summing the survivors predicted the sign with about 70% accuracy, but in fewer than 1% of cases, and scored only about 0.08 on Pearson.

The final blend was `((10 x LGBM)/2 + (30 x NN)/2) x 0.92 + handbuilt x 0.08`, with the rule added only when its probability passed about 60%.

**Why the rule scored low and still earned a place.** A sharp signal on 1% of rows cannot move a correlation computed over all rows much. It can sharpen the sign on those rows, which is why it sits in the blend with a small weight.

### The bull and bear pair

With two final submissions, they bet on both regimes. One multiplied negative predictions by 1.4 and divided positive ones by 1.4. The other did the reverse.

This looks like it should do nothing, since Pearson ignores scale. It does something because the scale differs by sign: the transform is a bent line, and bending changes the correlation. It stretches one tail and squeezes the other.

![Two bent transfer lines for the bear and bull versions, and the reported cross-validation gain against the factor](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-12.webp)

Their scan on cross-validation gave roughly +0.001 at 1.1, +0.002 at 1.2, +0.003 at 1.3, +0.0035 at 1.4, +0.003 at 1.5 and +0.001 at 1.6, from memory as they note. In the final run it was worth +0.001 to +0.002. The reported split used the last 25% of the data for validation (CV about 0.17), then a refit on everything (public about 0.15), and the rank went from about 900th to 100th, 20th, 30th, 20th and finally 8th.

On independent Gaussian noise, the same transform moves a correlation of 0.1256 to 0.1217 (bear) or 0.1248 (bull), so there is no free gain in the bend itself. Whatever helped on Ubiquant's data came from the shape of that data's tails.

**Assessment.** The regime pair is a legitimate use of two submission slots, in the same family as the threshold trick in [the 2020 Jane Street competition](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions). Its reported value is smaller than the gap between several adjacent top ten places, and the factor was picked on the same CV that measured it. The rolling-difference features are the more interesting idea: they add the time dimension that almost every other top solution ignored.

## Rank 17: Kyle Peters, a suspension flag

Peters scored 0.117721 with a two-layer network and one feature I find instructive ([writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kyle-peters-17th-place-solution-1000-on-public-lb), [code](https://www.kaggle.com/code/petersk20/17th-place-solution/notebook)):

- Dropped 24 of the 300 features by permutation importance.
- Added `missing`: was this investment present one time step earlier? The reasoning is that Chinese stocks are often suspended from trading, so a reappearance is news.
- Used only `time_id` above 850, weighting newer steps more.
- Standardised the target within each time step.
- Batch norm on all inputs except the flag, hidden layers of 1,000 and 512.
- Each of 21 epochs made two passes: an L2 loss at batch 128 with a decaying learning rate from 0.00002, then L1 loss plus a variance term at batch 1,000 with a fixed rate of 0.0000006. Predictions from epochs 11, 16 and 21 were averaged.

With the flag the score was 0.117721. Without it, 0.115486, which the author says would have dropped them to 84th.

![Presence grid of stocks over time with gaps for suspensions, and the score with and without the missing flag](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-13.webp)

**Why it worked here.** The flag carries information that exists nowhere in the 300 features of the current row: what was *not* there before. Standardising the target per step removes level and scale, exactly the parts the metric ignores. The second pass uses a large batch because correlation is a property of a group, and Peters explained in the comments that a small group would make the variance term too noisy.

**Assessment.** The best example here of domain knowledge buying places: one bit, 67 ranks by the author's count. The evidence is a single pair of submissions, so seed noise could be part of the 0.0022. Peters also notes that the notebook scored 0.1487 on the public board while most people were above 0.150, and that they learned from the G-Research competition not to tune heavily at low signal-to-noise.

## Method threads posted before the results

These authors are not in the published top 20. Their scores are pre-final, so read them as ideas, not as validated results.

**KNN features, public 0.1580** ([thread](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320725)). Neighbours among past `time_id`s and among investments within a step, borrowed from the [Optiver volatility competition](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions), plus per-feature transforms (clipping, logs, roots) chosen by correlation, and per-step statistics. A reply pointed out that Optiver used neighbours to recover a shuffled time order, which was unnecessary here. Others predicted overfitting, and this score is not in the final top 20.

**Denoising autoencoder ensemble** ([thread](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/321694)). A wide block (five layers of 1,024) and a 256-unit bottleneck block reconstruct the features *and* the target, joined with a 64-dimensional investment embedding and an MLP with MSE plus cosine loss. Reported CV 0.1586, leaderboard 0.1502. The author ignored the supplemental data.

**Per-investment models** ([thread](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320399)). About 7,000 XGBoost and LightGBM models, one set per investment on random subsets of 5 to 30 features, next to a pooled stack of 100 boosted models, with a guard that stops inference at 8.5 hours.

**Other threads.** An [online training recipe](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320513) for appending the supplemental data inside the memory limit; an [AutoML pipeline over 30 seeds](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/321673); a [correlation-stacking idea](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320317) that predicts each step's correlations from its mean features; a [comparison of XGBoost, TabNet and LightGBM](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320290) that found XGBoost weakest on correlation and TabNet prone to crashes; a note that [1D CNNs reached 23rd at update 2](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327968) with supplemental data called essential; an argument for [dropping the investment id](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/304958); and a [calendar-feature solution](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327389) that mapped `time_id` to dates and errored on the final data.

That last one is a lesson of its own. The host replied in its FAQ that `time_id` only encodes order, and that a hard-coded date mapping raised an out-of-bounds key error.

## The technique matrix

![Matrix of techniques against the seven teams with writeups, filled where a team used one](/imgs/blogs/kaggle-ubiquant-market-prediction-solutions-14.webp)

| Technique | 1 | 2 | 3 | 5 | 7 | 8 | 17 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Time-step means | yes | yes | tried, no gain | no | unknown | yes | no |
| Gradient boosting | yes | yes | tried, weaker | no | yes | yes | no |
| Neural network | yes | no | yes | yes | no | yes | yes |
| Model sees the cross-section | no | no | yes | no | no | no | no |
| Correlation-aware training | eval only | tree count | loss | metric watched | unknown | unknown | variance term |
| Supplemental data | yes | yes | yes | yes | no | likely | unknown |
| Purged or embargoed CV | yes | yes | no | yes | no | no | unknown |
| Recency cut or weighting | yes | feature selection | no | yes | unknown | no | yes |

"Unknown" means the writeup does not say. "Likely" for rank 8 rests on their statement that the final fit used the entire dataset.

Reading down the columns, no single recipe is required. Boosting, a small network and a transformer all reach the top five. What the top three share is a view of the whole time step, given as features or built into the model.

## What did not work

Collected across the writeups:

- **Feature neutralisation and PCA** (rank 2). Neutralisation removes exposure to chosen features, which helps when you fear a regime flip in them, at the price of signal.
- **The Jane Street autoencoder** (rank 2). A winner from one anonymised dataset did not carry to the next.
- **Time-step means inside a cross-sectional transformer** (rank 3). Redundant, not harmful in principle.
- **Clipping, sample weighting, target normalisation** (rank 3), although rank 5 trimmed outliers and rank 17 standardised the target. These are interactions with the model and loss, not universal rules.
- **Pruning features** (rank 1 found no evidence; rank 17 did drop 24).
- **Ensembling by public score** (rank 1 rejected MLPs that helped there).
- **Hard-coded calendar mappings**, which crashed.

## Lessons

1. **Match the model's view to the metric's groups.** The metric compares investments inside a step, so give the model the step: averages (ranks 1, 2, 8) or attention (rank 3).
2. **Average away the noise you can.** Folds, seeds and copies appear in ranks 1, 2, 3 and 8. With correlations near 0.1, variance between runs is as large as the gaps between places.
3. **Decide rows against features on purpose.** Under a memory ceiling, rank 1 measured the trade-off instead of guessing.
4. **Cap training length when the test is the future.**
5. **Use your second submission as a different bet**, not as a second-best copy. Ranks 1 and 7 ran controls; rank 8 ran opposite regimes.
6. **Keep the notebook alive.** A model that crashes on the rerun scores nothing.

### A note on luck

Ranks 3 to 8 are separated by 0.0012. Ranks 9 to 20 all sit between 0.1185 and 0.1175. Differences that small on a few months of a single market are not evidence that one method beats another. The winner's lead of 0.0038 over second place is more meaningful, but it is still one period. Competitors complained bitterly about failures and a change in data frequency in a [post-mortem thread](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/325695), and another warned before the deadline that the host's features themselves might be [overfit alphas](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/319763) that decay out of sample.

## What does not transfer to a real trading desk

- **Correlation is not profit.** A score of 0.127 says nothing about turnover, trading costs, shorting limits, capacity or price impact. Many A-shares are hard to short, and a ranking that is right only in the names you cannot trade earns nothing.
- **You do not know the features or the target.** A desk must know what a signal is before sizing it, and must know whether it was available at the decision time.
- **The data frequency changed.** On a desk, a model trained on one horizon is not redeployed on another without revalidation.
- **Two lottery tickets.** Submitting a bull and a bear version and keeping the better one is not available when real capital is at risk.
- **Frozen code.** Nobody could touch a model for three months. A desk monitors decay and intervenes.

What does transfer: cross-sectional conditioning features, purged time splits, losses shaped like the objective, suspicion of any score you were able to iterate against, and engineering that fails safely.

For the neighbouring problems, compare [Optiver's Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions), where the cross-section and online retraining both mattered, and [the JPX Tokyo competition](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions), a ranking metric on real listed stocks.

## References

Ranks and final scores come from the competition's final private leaderboard. All other numbers are as each team reported them.

**Competition**

- [Overview](https://www.kaggle.com/competitions/ubiquant-market-prediction)
- [Data description](https://www.kaggle.com/competitions/ubiquant-market-prediction/data)
- [Evaluation](https://www.kaggle.com/competitions/ubiquant-market-prediction/overview/evaluation)
- [Host FAQ on the private leaderboard](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/328221)
- [First score update](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/324898)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | K I Y | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy) |
| 2nd | Davide Stenner | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg) |
| 3rd | hyd | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/hyd-3rd-place-solution-5-seeds-ensemble-transforme) |
| 4th | cmanning | no writeup |
| 5th | ricopue | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/ricopue-5th-place-solution-single-nn-model) |
| 6th | Vladimir Artus | no writeup |
| 7th | Wenrui Kong | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/wenrui-kong-7th-place-solution-single-model-no-sup) |
| 8th | kaggle doer | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution) |
| 9th | yrtchn | no writeup |
| 10th | Jacoby Jaeger | no writeup |
| 17th | Kyle Peters | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kyle-peters-17th-place-solution-1000-on-public-lb) |

**Code and earlier work**

- [17th place notebook](https://www.kaggle.com/code/petersk20/17th-place-solution/notebook)
- [Jane Street autoencoder MLP](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/224348)

**Discussion threads**

- [KNN features](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320725)
- [Denoising autoencoder summary](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/321694)
- [Per-investment models](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320399)
- [Online training tricks](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320513)
- [AutoML approach](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/321673)
- [Correlation stacking summary](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320317)
- [XGBoost, TabNet and LightGBM](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320290)
- [1D CNN after update two](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327968)
- [Ignoring investment id](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/304958)
- [Calendar features](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327389)
- [GroupTimeSeriesSplit code](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/304036)
- [CV against leaderboard](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/303627)
- [Shake-up after reruns](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/327574)
- [What we learnt](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/325695)
- [Overfitted alphas](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/319763)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Jane Street Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
