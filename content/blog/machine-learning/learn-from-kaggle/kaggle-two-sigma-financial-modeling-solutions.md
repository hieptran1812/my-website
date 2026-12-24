---
title: "Two Sigma Financial Modeling on Kaggle: 23 published solutions, a hidden lagged target, and a public leader who fell to 925th"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A synthesis of every published solution to Kaggle's first code competition: how competitors rebuilt yesterday's target from two anonymous columns, why second place judged models by their whole validation curve, how fifth, seventh, ninth and twelfth place handled volatile markets, and why the public leaderboard pointed the wrong way."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "time-series", "ridge-regression", "extra-trees", "xgboost", "cross-validation", "regime-switching", "feature-engineering"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 40
---

> **TL;DR.** The Two Sigma Financial Modeling Challenge (December 1, 2016 to March 1, 2017, 2,063 teams) asked for the next value of an anonymous, return-like number `y` for hundreds of instruments at a time. The winning score was R = 0.03822, which means **0.146% of the variance explained**. The winner, Dr. Knope, never published a method, so nobody outside knows how first place was won. The best documented solution is second place: two Extra Trees and two Ridge models, seven simple feature types, and a rule that a model joins the ensemble only if it improves the score at every point in time on four time-ordered splits. The best shared discovery was that `technical_20` minus `technical_30` is a moving average of past `y`, so **yesterday's hidden target could be computed from today's features**. The public leaderboard was close to useless: its top three finished 925th, 948th and 912th. **The lesson:** when the signal is this faint, simple models survive, and most of the skill lies in deciding which improvements to refuse.

![A grid of 684 cells with a single cell lit, showing how little variance the winning score explained](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-1.webp)

One competitor summed up the problem on the forum after the close: ["99% noise and 1% predictable"](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29465). He was being generous. The figure above is drawn to scale. If the variation in `y` is the whole grid, the winning model explained the one lit cell.

That single fact shapes everything below. It explains why Ridge regression reached the prize zone, why changing a random seed could move a team by dozens of places, and why a kernel ranked 525th in public ended up 15th.

This post covers every published solution I could find: **23 writeups found, all covered**. "Writeup" here includes two winner interviews, two Kaggle solution posts, public code, forum descriptions, a blog series and one GitHub repository. Seven of them come from the final top 20. If market competitions are new to you, [how Kaggle market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) explains the shared machinery first.

## The game in plain language

Imagine a spreadsheet of stocks with every label removed. Each row is one instrument on one date. The columns have names like `technical_20`, `fundamental_11` and `derived_1`. The final column, `y`, is described only as a "time-varying value for a financial instrument". You get a training period with `y` filled in. Then dates arrive one at a time, and you must fill in `y` before seeing the next one.

Two Sigma, a quantitative hedge fund, hosted it with USD 100,000 in prizes for the top seven. It [declined to say](https://www.kaggle.com/competitions/two-sigma-financial-modeling/data) what the features meant, how they were transformed, how long a timestamp was, or what the instruments were. External data was banned.

It was also Kaggle's first code competition. You did not upload predictions. You uploaded a Python script that ran on Kaggle's machines for at most 60 minutes with 16 GB of memory. A small library called `kagglegym` fed it the test data one timestamp at a time:

```python
import kagglegym

env = kagglegym.make()
obs = env.reset()                 # obs.train: the training table, including y
model = fit(obs.train)            # your code

while True:
    pred = obs.target             # the ids that need a prediction right now
    pred["y"] = model.predict(obs.features)
    obs, reward, done, info = env.step(pred)   # reward: R on the step just scored
    if done:
        break
```

Two details in that loop mattered a great deal.

First, **the true `y` was never returned**, only a single `reward` number summarising the step. A Kaggle admin [explained](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26144) that this was a precaution against cheating and de-anonymisation. Quants on the forum hated it. On a real desk you always know yesterday's return. Here you supposedly did not.

Second, the script could keep learning while the test streamed past. That door was open, but with `y` withheld, few found a way through it.

### The data

The training file ran from timestamp 0 to 1812. Pressing "Run" trained on the first half and streamed the second half as a rehearsal. One [offline benchmark](https://github.com/paulperry/kaggle/tree/master/two-sigma-financial-modeling) shows 806,298 rows for that first half, or about 890 instruments per timestamp. Instruments came and went, and many cells were missing.

What was a timestamp? Competitors argued about it for weeks. Guesses ranged from [ten minutes to a week](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26076). Most of the strong teams behaved as if it were a trading day. Team Rocket's code annualises volatility with the square root of 255, which is what you do with daily data. Two Sigma never confirmed it, so treat it as a well-supported guess.

![Timeline of the training file with its midpoint split, followed by the hidden test divided into a public third and a private two thirds](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-2.webp)

The hidden test was split into a public part of about one third and a private part of about two thirds. Competitors [inferred](https://smist08.wordpress.com/2017/03/13/playing-the-kaggle-two-sigma-challenge-part-5/) that the split was by time, with public first. If so, your public score described a different market from the one that decided the prizes.

### The metric

The score was called R. It starts from the ordinary R squared:

$$R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \mu)^2}, \qquad R = \mathrm{sign}(R^2)\sqrt{|R^2|}$$

Here $y_i$ is the true value, $\hat{y}_i$ your prediction and $\mu$ the mean of the true values. Scores below -1 were clipped to -1.

A worked number helps. The winner scored 0.03822. Square it and you get 0.00146, or 0.146% of the variance. Tenth place scored 0.02878, which is 0.083%. The square root makes these gaps look comfortable, but the entire distance from first to tenth was 0.063% of the variance of `y`.

The metric also punishes confidence. Suppose your predictions have a correlation of 0.038 with the truth. Scaled perfectly, they score R = 0.038. Make them twice as large and the score falls to zero. Make them three times as large and it is about -0.066, because the score depends on $k(2-k)$ when predictions are $k$ times too big. So **the size of a prediction matters as much as its direction**. Nearly every trick in this post is either a way to find direction or a way to set size.

## The leaderboard, and what we can verify

| Final rank | Team | Private R | Source |
| --- | --- | --- | --- |
| 1 | Dr. Knope | 0.03822 | no writeup |
| 2 | NimaShahbazi & mchahhou | 0.03693 | interview |
| 3 | rnrq | 0.03432 | no writeup |
| 4 | Data Finance | 0.03238 | no writeup |
| 5 | best fitting | 0.03207 | interview |
| 6 | NIWATORI | 0.03016 | no writeup |
| 7 | E2 | 0.02915 | writeup |
| 8 | John Ma | 0.02895 | no writeup |
| 9 | Pradeep and Arthur | 0.02879 | public code |
| 10 | William Hau | 0.02878 | no writeup |
| 12 | The "Team Rocket" | 0.02756 | writeup and code |
| 15 | tks | 0.02637 | public code |
| 18 | Willie Liao | 0.02548 | public code |

**How it was won (verified):** unknown. I found no interview, post or code from Dr. Knope. **Best public solution:** second place, described in a [detailed interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/25/two-sigma-financial-modeling-challenge-winners-interview-2nd-place-nima-shahbazi-chahhou-mohamed/) but without code. For complete runnable code, the best is ninth place.

One oddity to clear up. Several solution titles disagree with the table: E2's says 8th, Team Rocket's 13th, and Pradeep and Arthur's 10th. All are off by one. The board [at the close](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing) had a team called The Wolf of Wall Street in third. The forum later noticed that [a team near the top had been removed](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/30629) and everyone below moved up. That team is missing from the final board. I found no official reason. The move was worth money to E2: seventh was the last prize place.

## The shared discovery: yesterday's target was hiding in the features

Before the individual solutions, you need the one idea that connects them.

Early on, everybody noticed that `technical_20` and `technical_30` were the most useful columns. Nobody knew why. Then a competitor called cc05 published [a kernel on their physical meaning](https://www.kaggle.com/code/chenjx1005/physical-meanings-of-technical-20-30). It is a lovely piece of detective work, and you can follow it without any finance.

He plotted `technical_20` against `y` and saw nothing. He then plotted it against the running total of `y`, and saw it rise whenever the total rose. Odd, because the direct correlation with `y` was negative. So he guessed that the column described the past rather than the present. He used today's `technical_20` to "predict" yesterday's `y`, and the score jumped to **0.26**, against a typical 0.02.

Next he subtracted `technical_30` from `technical_20` and regressed the result on the previous 20 values of `y`. The weights shrank by a constant factor of about 0.92 per step. That is the fingerprint of an exponential moving average. Writing $F$ for the difference:

$$F_t = 0.92\,F_{t-1} + 0.07\,y_{t-1}$$

Now turn it around. If you know $F$ today and $F$ yesterday, the only unknown is $y_{t-1}$:

$$y_{t-1} = \frac{F_t - 0.92\,F_{t-1}}{0.07}$$

![Worked example with bars: today's average minus the carried-over part of yesterday's average leaves a remainder that gives back yesterday's target](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-3.webp)

The host had withheld the previous target, and the features gave it back. Think of a bathroom scale that only shows your average weight over the past month. Compare two consecutive days and you can work out what yesterday's reading must have been.

The recovery is imperfect. Both columns are clipped at zero, some values are missing, and other columns were involved: many teams added `technical_13` for a better fit. Teams reported how well the recovered value matched the real one: [about 0.82](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29464) from happycube, and 0.84 from CPMP, on the same R scale where 0.038 won the competition.

### Why it helps, in runnable code

If `y` depends weakly on its own previous value, a smoothed average is a blurry view of the thing you need. This simulation gives `y` a tiny tendency to reverse, hides it behind a moving average with some measurement noise, and compares the inputs:

```python
import numpy as np

def R(y, p):
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return np.sign(r2) * abs(r2) ** 0.5

def one_run(seed, T=600, N=400, a=0.08):
    rng = np.random.default_rng(seed)
    y = rng.normal(0, 0.02, (T, N))
    for t in range(1, T):
        y[t] -= 0.04 * y[t - 1]                 # the only signal: weak reversal
    F = np.zeros((T, N))                        # stands in for technical_20 - technical_30
    for t in range(1, T):
        F[t] = (1 - a) * F[t - 1] + a * y[t - 1]
    F += rng.normal(0, 0.0008, F.shape)         # rounding, clipping, gaps
    rec = (F[1:] - (1 - a) * F[:-1]) / a        # recovered y[t-1], known at time t
    lag, target, cut = y[:-1], y[1:], T // 2
    def score(x):                               # one-coefficient fit, first half -> second half
        w = (x[:cut] * target[:cut]).sum() / (x[:cut] ** 2).sum()
        return R(target[cut:], w * x[cut:])
    shrink = (rec * lag).sum() / (rec ** 2).sum()
    return R(lag, shrink * rec), score(F[1:]), score(rec), score(lag)

m = np.mean([one_run(s) for s in range(20)], axis=0)
for name, v in zip(["recovered lag vs true lag", "predict y from raw average F",
                    "predict y from recovered lag", "predict y from true lag"], m):
    print(f"{name:30s} R = {v:.4f}")
```

```console
recovered lag vs true lag      R = 0.8276
predict y from raw average F   R = 0.0149
predict y from recovered lag   R = 0.0330
predict y from true lag        R = 0.0398
```

![Bars comparing R from the raw average, the recovered lag and the true lag in the simulation](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-4.webp)

The market here is invented. I picked the noise so that recovery quality matches the 0.82 to 0.84 that competitors reported, and the strength of the reversal is my choice. The relative result is what matters: undoing the smoothing more than doubles R, and gets most of the way to knowing the true lag.

**Assessment.** This was the most valuable public insight of the competition, and it is reverse engineering, not finance. It gave teams three things: a sharper short-term signal, a live estimate of market volatility, and a stand-in target for online learning. It was not enough to win with. The teams that published the cleanest use of it finished 12th, 18th and far lower, while second place describes plain lags and differences of the same columns. A linear model that sees both $F_t$ and $F_{t-1}$ can learn the subtraction by itself. The later [Optiver volatility competition](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions) repeated the pattern, with competitors recovering hidden prices from rounding.

## Rank 2: Nima Shahbazi and Chahhou Mohamed, the best documented solution

This team is the closest we have to an explanation of how to win. Nima was a PhD student who had built algorithmic trading strategies for the currency market. Chahhou was a computer science professor with, in his words, no finance background. They merged two weeks before the deadline, scored 0.03693, and were one of the few teams near the top of both boards. Everything in this section comes from [their interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/25/two-sigma-financial-modeling-challenge-winners-interview-2nd-place-nima-shahbazi-chahhou-mohamed/). They did not publish code.

### Seven feature types, all of them simple

For each original column, they could build seven versions:

1. the raw value;
2. **lag1**, the value at the previous timestamp;
3. **diff**, today minus yesterday;
4. **absdiff**, the absolute size of that change;
5. **sumlag**, today plus yesterday;
6. **AMean**, the average of the column over all instruments at this timestamp;
7. **deMean**, the instrument's value minus that average.

![A small table of four instruments with the seven feature types computed cell by cell](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-5.webp)

The first five look along time. The last two look across the market. The distinction is worth pausing on. In the figure, AMean is identical for all four instruments, so it cannot say which one will do better. It can only say something about the whole market today. deMean does the reverse: it removes the market and keeps each instrument's relative position.

*Why it worked.* The lagged pair plus the raw value gives a linear model what it needs to undo the smoothing described above. Absdiff supplies a measure of turbulence, which a linear model cannot derive from diff. The two cross-market features separate "everything is falling" from "this one is falling".

A reader asked under the interview whether deMean leaks the future. It does not, because it uses only the current timestamp, and all of those rows arrive together.

**Assessment.** None of this is clever by itself, and that is the point. The team says more than 80% of its time went into features, feature selection and understanding the data, against 20% on tuning and ensembling. The real work was choosing among hundreds of candidates, which needs a trustworthy judge.

### Four splits instead of one

Kaggle's built-in "Run" gave everyone one split at timestamp 906. The team built its own framework with four:

- CV1: train on 0 to 658, validate on 659 to 1248;
- CV2: train on 658 to 1248, validate on 1249 to 1812;
- CV3: train on 0 to 658, validate on 1249 to 1812;
- CV4: train on 0 to 905, validate on 906 to 1812.

![Four horizontal lanes showing which timestamps each of the four folds trains and validates on](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-6.webp)

Every fold trains on the past and validates on the future. CV3 is the interesting one: it skips a third of the data between training and validation. My reading is that it imitates the actual exam, where the private period lay far beyond the last training row. A feature that decays quickly will look fine in CV1 and poor in CV3.

They also removed outliers from the validation sets before scoring. That sounds like cheating yourself, since the real test had outliers. But R is built on squared errors, and a handful of huge moves can decide which of two nearly identical models looks better. Removing them makes the comparison less random. The built-in tool could not do this, which is why they wrote their own.

### The rule that refuses most improvements

Here is the key trick. Most people compare two models by their final score. This team plotted R as it accumulates through the validation period, and accepted a new model only if **the new ensemble's curve was above the old one at every timestamp, in all four folds**.

![Two panels of cumulative score curves: one candidate stays above the old ensemble throughout, the other ends higher but dips below on the way](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-7.webp)

The right-hand panel is the case a normal comparison gets wrong. The final number is better, but the gain comes from one stretch at the end. In this competition, the end of your validation period had nothing special in common with the test.

How strict is that? The simulation below offers an existing one-feature model two kinds of new feature. The "stable" one has a small effect that never changes. The "unstable" one has a larger effect that switches on, off and into reverse every 280 steps.

```python
import numpy as np

FOLDS = [((0, 658), (659, 1248)), ((658, 1248), (1249, 1812)),
         ((0, 658), (1249, 1812)), ((0, 905), (906, 1812))]
BURN = 60                                       # ignore the first jumpy steps of each curve

def curves(X, y, fold):
    (a, b), (c, d) = fold
    A, t = X[a:b + 1].reshape(-1, X.shape[2]), y[a:b + 1].ravel()
    w = np.linalg.lstsq(A, t, rcond=None)[0]
    err = ((y[c:d + 1] - X[c:d + 1] @ w) ** 2).sum(1).cumsum()
    base = (y[c:d + 1] ** 2).sum(1).cumsum()
    return (1 - err / base)[BURN:]              # cumulative R^2 through time

def trial(rng, kind, T=1813, N=150):
    x = rng.normal(size=(T, N, 2))
    beta = np.full(T, 0.03)                     # stable: same sign for ever
    if kind == "unstable":                      # works, then stops, then flips
        beta = np.repeat(rng.choice([-0.05, 0.0, 0.05], 7), 280)[:T]
    y = 0.03 * x[..., 0] + beta[:, None] * x[..., 1] + rng.normal(size=(T, N))
    old = [curves(x[..., :1], y, f) for f in FOLDS]
    new = [curves(x, y, f) for f in FOLDS]
    one_split = new[3][-1] > old[3][-1]         # final score on the 906 split only
    strict = all((n > o).all() for n, o in zip(new, old))
    return one_split, strict

rng = np.random.default_rng(0)
for kind in ("stable", "unstable"):
    r = np.mean([trial(rng, kind) for _ in range(200)], axis=0)
    print(f"{kind:9s} accepted by one split: {r[0]:4.0%}   by the rank-2 rule: {r[1]:4.0%}")
```

```console
stable    accepted by one split: 100%   by the rank-2 rule:  63%
unstable  accepted by one split:  44%   by the rank-2 rule:   2%
```

The single split lets in 44% of the features that will betray you. The strict rule lets in 2%, and pays by throwing away 37% of the good ones. I skip the first 60 steps of each curve, since a cumulative score is nearly random at the start. The team does not say how it handled that.

**Assessment.** I think this rule carries more of their result than any feature. It is cheap, needs no new data, and is exactly suited to a problem where the common failure is a feature that worked for one period. Its cost is real: it rejects good ideas, and it still involves choosing on the validation data, so running thousands of candidates through it would eventually overfit it as well. Compare fifth place, which used the same curves but judged them by eye. The strict version is easier to follow at two in the morning.

### The models and what they found

The final ensemble had **two Extra Trees and two Ridge models**, each on its own feature set. Extra Trees is a random forest with extra randomness: split points are drawn at random instead of optimised, which makes single trees worse and their average steadier. Ridge is linear regression with a penalty on large weights. Their reason for both was blunt: for "super noisy datasets", a "solid basic model" captures "super weak signal" better.

Features were chosen in two steps. First they kept columns, including engineered ones, that correlated strongly with `y`. Then they ran forward selection, adding one feature at a time per model, judged by the four folds.

Three findings from the interview:

- **AMean features were "highly unreliable".** Some were excellent on one fold and very bad on others. It makes statistical sense. With one value per timestamp, you have around 1,800 examples of a market-wide feature, not over a million.
- **One of them survived anyway.** The market average of `fundamental_62` correlated strongly with `y` and helped the Ridge models on both the folds and the leaderboard. Team Rocket's code independently uses the same column in a market-level helper.
- **Pairs mattered to the trees.** `technical_29` and `technical_34` together boosted Extra Trees when used with `technical_20`, `technical_30` and their deMean versions.

They also built a hash-based lookup to add lagged features quickly inside the time limit. The full script took about 45 of the 60 minutes.

**What they did not report.** There is no ablation table: no score per feature type or per model. Nor do they list failures beyond the unreliable averages. So nobody can say exactly how many points each piece was worth.

**Why they beat fifth place.** This is judgement, not evidence. The model families are the same. Fifth place spent its effort on deciding which model to trust today, using a hand-written rule. Second place spent it on refusing anything that was not good all the time. The gap was 0.0049 in R. Given how noisy the private score was, I would not claim it proves one approach better.

## Rank 5: Team best fitting, a model that knows the weather

[Bestfitting, Zero and CircleCircle](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/11/two-sigma-financial-modeling-code-competition-5th-place-winners-interview-team-best-fitting-bestfitting-zero-circlecircle/) say they were the only team in the top five on both the public and private boards. Two of them worked as data analysts for banks, and they brought a bank's attitude: "a profitable yet stable model is the best". They scored 0.03207.

**What they built.** They used four kinds of features: the originals; simple transforms and lags (absolute value, log, standard deviation); predictions from weak first-level models, fed to a second level; and **whole-market features** describing whether the market was rising or falling, calm or volatile.

The key step came from a plot. Bestfitting drew the average of `y` at each timestamp and saw two volatile periods. His model had no way to know it was inside one. So he added the per-timestamp averages of `technical_20` and `technical_30` to his Extra Trees model. Then Zero added whole-market features to his own model.

The effect is the clearest ablation anyone published in this competition. A callout on Zero's progress chart gives the numbers: public went from 0.0175 to 0.0190, and **private from 0.0122 to 0.0311**. On Bestfitting's chart, reading off the curve, private moved from about 0.020 to about 0.028 at the same step while public barely changed.

![Public and private scores before and after adding whole-market features: the public bars hardly move while the private bars more than double](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-16.webp)

Look at the public bars. During the competition, the team could see only those. The change that made their result looked, at the time, like a minor gain.

**The regime switch.** Next, they compared their two model families over time. Extra Trees did better in volatile periods, especially rising ones. Ridge did better in calm ones. Ridge also predicted the sign of `y` more often, but its predictions were small, so in a violent market it earned little even when it was right.

![Market averages over time with a blend band underneath that moves from mostly Ridge in calm periods to mostly Extra Trees in volatile rising periods](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-8.webp)

So they blended the two with weights that changed over time. Bestfitting counted the signs of the market average over the last five timestamps. Zero compared the standard deviation of that average over the last five timestamps with its value in training, and his rule is published as a diagram: 0.35 of the linear model plus 0.65 of Extra Trees normally, with the Extra Trees part **multiplied by 1.5 in volatile periods**. So this is a size adjustment as well as a blend. It moved his private score from 0.0311 to 0.0330. Since the true `y` was withheld, a live version of this needs some estimate of it. They do not say which, but the recovered lag is the natural candidate.

They tried reinforcement learning on the `reward` first and could not find a stable signal. The hand-written rule replaced it.

**How they judged models.** Two curves. One is cumulative R, as in second place. The other is their own **y-sign-R**: add 1 when the predicted sign is right, subtract 1 when wrong, and plot the running total. Below zero, a model is worse than a coin. This is a smart complement to R, because outliers cannot dominate it: each row counts once. By this measure both their model types looked unimpressive, Extra Trees especially, which suggests Extra Trees earned its R on a few large moves.

**The ensemble.** The final blend was 0.6 of Bestfitting's model and 0.4 of Zero's, with less weight on Zero's because it was weak in calm markets. They say either could have reached the private top ten alone. CircleCircle's model was dropped because it would not fit in the hour, though some of her features stayed.

**Assessment.** The market-average features are the part to copy: very few columns, a large measured effect, and a clear reason. They carry most of this team's private score. It also contradicts second place's warning that such averages are unreliable, and both can be right. An average used as *context* for a tree ("behave differently when this is high") is safer than one used as a direct *predictor* of `y`. The switching rule is less convincing. It added about 0.002 for Zero. For Bestfitting, the text says it reached the public top seven while his private score "dropped a little", although his chart appears to show a small rise. Either way the gain is minor, and a five-timestamp window is a very short memory for deciding what kind of market you are in. Notice also that the blend's 0.0320 was below Zero's best 0.0330 alone. They paid a little for stability and could not have known it.

## Rank 7: E2, an overfitted booster and an option bought cheap

[Erk Subasi and Emrah Kostem](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/e2-e2-public-lb-15-private-lb-8) were in their first Kaggle competition. One of them had spent most of a decade developing and trading quantitative strategies. They rose from 15th in public to 7th on the final board, with 0.02915, and combined three very different models.

They began by trying to reverse-engineer the target. They concluded that `y` had been normalised by some mixture of rolling volatility and cross-sectional scaling, and that it could not be cleanly undone. So they gave up on classical finance methods and used a general learner.

**Model 1: XGBoost, deliberately too strong.** They let it overfit "to some degree", on the theory that a strong learner would not miss any real feature, including possible leaks from imperfect normalisation. The inputs were first and second differences, a few squared terms of those differences, and cross-sectionally normalised versions of the columns. Broader feature interactions were tested and dropped, because they expanded the feature space too much. In the comments, Erk added that they recomputed R at every timestamp and looked for a steady curve instead of the best final number. That is the third top-ten team to describe the same habit.

**Model 2: a simple heuristic.** It switched between weak trend-following and weak mean reversion depending on the *dispersion* of returns, meaning how spread out the instruments were at that timestamp. They did not publish the threshold or the direction.

**Model 3: a bet that is usually silent.** After an extreme, risk-adjusted move of the whole market, it forecast a reversal. Otherwise it did nothing. They call it "an option bought for the cheap": small losses most of the time, occasional large gains.

![Three lanes on one time axis: a booster that is always on, a heuristic that alternates between trend and mean reversion, and a reversal bet that fires twice](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-9.webp)

**What each bought.** The reversal model helped a lot in training and on the public board, but contributed "only marginally" in the final private set. The three together ran in about 30 minutes, most of it XGBoost.

They also shared a useful negative. They tried what several other teams did, training separate models for calm and volatile periods. Public scores were "significantly worse", so they dropped it. After the close they saw that it had done quite well in private.

**Assessment.** The ensemble logic is the best in the field. The other teams averaged models that differ by algorithm. E2 averaged models that differ by *reason*: a data-driven one, a market-structure one and a crash-recovery one. Their errors are less likely to coincide. The rare-event model is also the most fragile piece, since a bet that fires a few times has almost no sample to validate on, and its private result shows it. "Overfit on purpose" is advice I would not repeat without the second half of their method, the steadiness check that kept it under control.

## Rank 9: Pradeep and Arthur, let a classifier pick the expert

This is the highest-ranked solution with [complete public code](https://www.kaggle.com/code/phegde/team-pradeep-arthur-private-lb-10-solution). It scored 0.02879 in private from 34th place in public, at 0.01774. The team did not write a separate explanation, so what follows is my reading of the script. It grew out of a popular public kernel, [two-sigma-playground by Trottefox](https://www.kaggle.com/code/trottefox/two-sigma-playground), which introduced the core idea.

**The inputs.** Missing-value flags for nine technical columns, a count of missing values per row, and one-step changes for five columns. Then comes an unusual step: 20 small linear regressions, each on at most two columns, whose predictions are added as new features. Missing values are filled with medians.

**The experts.** The script trains a crowd of small models:

- 21 Huber regressions, one for every pair among seven columns (`technical_22`, `technical_20`, `technical_30`, `technical_13`, `technical_34` and two of their changes). Huber loss is squared error for small misses and linear for large ones, so outliers pull less;
- 2 LightGBM models with 70 leaves, using 20% and 60% of features per tree;
- 100 Extra Trees of depth 4, where **each tree counts as its own expert**.

That makes 123 candidates.

**The router.** For each training row, the script asks which candidate had the smallest absolute error. The seven that win most often are kept. Then an Extra Trees classifier with 120 trees learns to predict, from the row's features, which of the seven will be best. At test time its probabilities become the blending weights. A Gaussian naive Bayes classifier gets a second vote with weight 0.05. Predictions are clipped at plus or minus 0.075.

![Heatmap of absolute errors for five rows and seven experts with the smallest error outlined in each row, plus the router's probability bars for one new row](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-10.webp)

**Why it could work.** It is the learned version of fifth place's switch. Instead of one weight for the whole market, each instrument gets its own blend on each date. With such weak labels the classifier cannot pick winners with confidence, so its probabilities stay close to the average frequency of each class. In practice that gives a gentle, data-dependent average, which is what a noisy problem wants.

**The version they did not select.** The team later published [a second kernel](https://www.kaggle.com/code/phegde/reinforcement-learning-private-lb-0-0333) titled "Reinforcement Learning Private LB 0.0333". It picks experts by past per-timestamp reward instead of by row error, and feeds the previous reward into the router. A [comparison by Paul Perry](https://github.com/paulperry/kaggle/tree/master/two-sigma-financial-modeling) lists its public score as 0.011. On the final board 0.0333 would have been fourth. With a public score that poor, choosing it would have taken unusual nerve.

**Assessment.** Interesting, but structurally shaky. The labels are errors on rows the experts were trained on, so an overfitted expert looks better than it is. The heavy restrictions (depth 4, two-column regressions) are what keep that in check. A cleaner design would compute the labels on later data. I would also want to see it against a plain average of the same seven experts, a comparison the script does not include. I suspect the gap is small.

## Rank 12: Team Rocket, seven models and a volume knob

[Giba and xpeuler](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/the-team-rocket-4-public-13-private-solution) fell from 4th in public to 12th on the final board, with 0.02756. They left the top ten, but they shared [everything](https://www.kaggle.com/code/titericz/team-rocket-13), and their code is the best single place to see the whole toolbox at work. The writeup calls it "a basic blend of 7 models" and warns of "black magic" in the script. Here is the magic.

**The recovered lag, used everywhere.** The code computes `(F_t - 0.92 * F_{t-1}) / 0.08` on `technical_20 - technical_30` and calls the shifted version `proxy_y`. It then builds its own lags, 5, 10 and 20-step averages, the market mean, and each instrument's deviation from that mean. This is the most complete exploitation of cc05's discovery in any published solution.

**Three Ridge models with a strange twist.** Ridge A uses four features, B ten and C 34. All three train only on rows where `y` is moderate, for example between -0.077 and 0.077 for A. Before fitting, the script overwrites random entries of each feature column with zero. It draws row positions with replacement, 75% as many as there are rows for A and B, and 50% for C, which blanks about 53% and 39% of each column. No comment explains it. I read it as dropout for linear regression: extra shrinkage, plus protection against leaning on any one column. Ridge A also trains on `exp(y + 1)` and inverts it afterwards. Asked why, Giba said it lowers the correlation with the other models and so improves the blend.

**Extra Trees and XGBoost.** 222 trees at depth 4 with at least 100 rows per leaf, and a depth-3 booster with learning rate 0.01. The booster would not fit in the time limit, so they **trained it offline and pasted the compressed model into the script as hexadecimal text**. That is why the source is over half a million characters long.

**The online model.** A small Ridge on the 5, 10 and 20-step averages is refitted every 100 steps during the test. Because the true target is hidden, it learns from the recovered one, shrunk by a factor of 0.3. It keeps a memory of 480,000 rows. Its weight in the blend is 5%. In the comments Giba said it "helps generalize well" but "it's not that much".

**The volume knob.** The final step multiplies every prediction by

$$\left(\frac{v_t}{\bar v}\right)^{1.6}$$

where $v_t$ is the current spread of recovered lags across instruments and $\bar v$ its training average. Predictions are then clipped to between -0.086 and 0.093.

![A stacked bar of the seven blend weights to scale, above bars showing the volatility multiplier at half, normal and double volatility](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-11.webp)

When volatility is half the average, predictions shrink to 33% of their size. When it doubles, they grow about threefold.

*Why this worked.* Remember that the metric cares about size. If the true `y` swings twice as widely today, the ideal prediction is larger too. An exponent of 1 would simply keep pace. By choosing 1.6, they bet that volatile days were also more *predictable*. That agrees with fifth place's finding that Extra Trees earned its keep in turbulent stretches.

**Validation.** Two folds split at timestamp 906, ordinary five-fold, and a rolling fit after 906. The public script's own "Run" score is inflated, as they warn, because the booster had seen all the training data.

**The one that got away.** Giba wrote that they had other solutions, without the online model, that would have placed first if selected. That is unverifiable, but consistent with what others reported.

**Assessment.** The volume knob is the most transferable trick in this post. It is one line, it has a clear reason, and four of the seven published top-20 solutions adjusted for volatility at prediction time or something close to it. The online model is more interesting as an idea than as a contributor. The exponent of 1.6 is the kind of tuned constant I would distrust in production. As for the drop from 4th to 12th, someone asked if training the booster on all data had caused it. "Absolutely no", said Giba. With a private score well above their public one, they were not overfitted in any obvious way. Others simply gained more.

## Rank 15: tks, no feature engineering at all

[This kernel](https://www.kaggle.com/code/tks0123456789/xgb-500-600-001) is about 50 lines long. It was 525th in public with 0.0061, and finished with a private 0.0264.

**What it does.** The features are the original columns, untouched. The model is eight XGBoost regressors that differ only by random seed, averaged. The one idea is in the choice of training rows:

```python
roll_std = o.train.groupby('timestamp').y.mean().rolling(window=10).std().fillna(0)
train_idx = o.train.timestamp.isin(roll_std[roll_std < 0.009].index)
```

Take the market average of `y` at each timestamp. Compute its standard deviation over ten timestamps. Drop every date where that exceeds 0.009. The model is trained on calm markets only.

![Rolling volatility of the market average over time with a threshold line; stormy stretches above it are greyed out and dropped from training](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-12.webp)

**The settings matter.** Trees may grow to depth 10, but each leaf must hold at least 1/2000 of all rows, there are only 16 rounds, and the learning rate is 0.05. After 16 rounds such a model has covered at most 56% of the distance to its target. That built-in timidity keeps the predictions small, which the metric rewards.

**Why it worked.** In stormy periods, all instruments move together, so a thousand rows from one date behave more like one observation. Squared error then forces the model to spend its effort on those dates. Remove them and it can study the faint, repeated patterns of normal days. According to [happycube's analysis](https://github.com/happycube/kaggle2017/tree/master/twosigma), tks also excluded the most volatile stretch from validation by scoring on timestamps 905 to about 1,405 or 1,505.

An [earlier variant](https://www.kaggle.com/code/tks0123456789/xgb-905-001) uses eight different lists of 40 columns, 34 rounds and all the training dates. A forum post cites it among kernels that had a good private score of around 0.023 to 0.024 with a negative public one.

**Assessment.** It is easy to call this luck, and some of it was. But tks made a deliberate choice, had a validation scheme that supported it, and accepted a dreadful public rank. It is also the direct opposite of the advice from fifth and twelfth place: ignore volatility in training instead of modelling it. Both approaches address the same problem, that a few wild dates dominate the loss. If I had one hour for this competition, I would start here.

## Rank 18: Willie Liao, set the size from today's market

[Willie Liao's kernel](https://www.kaggle.com/code/willieliao/et1-ridge3-med-adj) scored 0.02548, and moved only from 16th to 18th.

**What it does.** The recovered lag is `15 * ma - 14 * ma_yesterday`, with `ma = technical_20 + technical_13 - technical_30`. That is cc05's formula with a decay of 14/15, about 0.933. On top of it sit one Extra Trees model (75 trees of depth 8, weight 0.60) and three small Ridge models with weights 0.22, 0.03 and 0.15. Features include missing-value flags, one-step changes, how often an instrument's return changes sign, and a counter of six thresholds that flag likely extreme rows.

**The key step is after the model.** At each timestamp the code takes the median absolute recovered lag, divides it by the median absolute prediction, and multiplies by 0.022. All predictions for that timestamp are scaled by the result, limited to between 0.01 and 3.

![Two timestamps before and after rescaling: the same raw prediction size is shrunk on a quiet date and enlarged on a stormy one](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-13.webp)

In plain words: the typical prediction is always forced to be 2.2% of yesterday's typical move. The model decides direction and relative strength. The market decides the overall volume. The final prediction then mixes in 15% of each instrument's running median lag, a slow estimate of its own drift.

**Assessment.** This is a second route to Team Rocket's volume knob, and I prefer it. It uses medians, which outliers cannot shift, and has one interpretable constant instead of an exponent. Its weakness is that it assumes predictability is proportional to volatility, no more and no less.

Reading the code also turns up a small trap. During training, `sign_change` is true when the sign of the lag *differs* from the previous one. In the prediction loop, the same feature is true when the two lags are exactly *equal*. The feature means different things in training and testing. It scored well regardless, which says a good deal about how little any one feature mattered here. In a streaming setup, compute each feature with one shared function.

Willie was candid about method. He [gave up on cross-validation](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing), because every idea improved it, and used the public board with caution. He also questioned whether anyone's rank reflected skill or being "lucky twice".

## The other sixteen published solutions

These rank lower or were never final submissions, but several contain the clearest ideas of all. Ranks below are private ranks at the close, before the removal, unless noted.

**Splitting by volatility.**

- **sdfoley (41st, private 0.0199).** Two features, three linear models. It averages the standard deviations of `technical_20` and `technical_30` across instruments, smooths over three timestamps, and cuts history into calm, middle and stormy thirds. Each third gets a different loss: epsilon-insensitive, Huber, and Ridge with a heavy penalty of 200. He deleted his account, and the code survives because [another user had it open in a tab](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29592). His last act was to strip out "every other clever idea", which "helped a lot". A shortened fork runs in about a minute. For the effort involved, it may be the best solution here.
- **CTTC (about 0.02 on both boards).** They [estimated the variance of `y`](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing) from `technical_20` and `technical_30`, trained separate models for low and high variance, and ensembled small variations of linear regression. Training score was 0.04, so half of it evaporated.
- **A. Elsheikh, "linear-bag-1" (163rd, 0.0190).** The same goal by division instead of splitting: subtract part of the market mean, divide `y` by the cross-sectional spread, fit, then multiply back. [The code](https://www.kaggle.com/code/ggrizzly/linear-bag-1-py) stacks 11 tiny linear models and bags 3,000 regressions on top. As written, its filter for "top performing models" sorts by out-of-bag *error* and keeps the largest half. Nobody seems to have noticed.
- **Min (not submitted).** A Gaussian mixture model to detect regimes, with mixed regression on top. It estimated volatility very well, yet scored 0.009 in public, so he left it out. He wondered afterwards whether it had been his best.

**Blends built around the recovered lag.**

- **ouranos, "ModelC" (27th, 0.0229).** [XGBoost plus Extra Trees](https://www.kaggle.com/code/ouranos/modelc) on the original columns, the difference of the two key columns, one-step changes and products of those changes. It was 398th in public.
- **cescfangs (42nd listed, 0.0252).** [Ridge, Extra Trees and XGBoost](https://www.kaggle.com/code/cescfangs/mixed-ridge-etr-xgb-private0-0252120), each with its own feature list, including changes, missing-value flags and an estimated past `y`. The score in the title is higher than that of teams ranked above it, so it was probably not the version that counted.
- **happycube (51st, 0.0197).** [XGBoost and a linear model](https://www.kaggle.com/code/happycube/lightly-annotated-final-submission-13-51), with features built from a regression estimate of the previous `y`. For selection, he refreshed the booster's statistics on held-out data, multiplied training importance by held-out importance, and kept what stayed above zero. Fancier multi-pass versions added nothing. His [talk notes](https://github.com/happycube/kaggle2017/tree/master/twosigma) are the best retrospective on the competition, and name his biggest mistake: assuming private would be "an extrapolation" of public.
- **den3b81, simple autoregression (never scored).** [Two recovered lags into a cross-validated Ridge](https://www.kaggle.com/code/den3b81/simple-autoregressive-pub-score-0-025-submit-fail). It reached 0.025 on the training holdout, then failed on submission.

**Public-board specialists.**

- **utility (2nd public, 948th private).** A Grandmaster who [described his model](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing) plainly: conservative depth-3 XGBoost on per-timestamp means and standard deviations of `technical_20 - technical_30` and `technical_27`, plus shifts and deltas. Validation reached 0.070 and public 0.025. "I regret nothing."
- **Trottefox, "two-sigma-playground" (around 314th, 0.0181).** The public kernel that ninth place evolved. It introduced the per-row expert router.
- **Stephen Smith (1,086th).** A [five-part blog series](https://smist08.wordpress.com/2017/03/13/playing-the-kaggle-two-sigma-challenge-part-5/) on falling from 71st. After private scores were released, he traced the damage to Orthogonal Matching Pursuit: every ensemble that included it collapsed. Both his final picks did.

**Learning from the reward.**

- **BenCopeland, "xgb-lags-v2".** Used [previous rewards to choose how many trees](https://www.kaggle.com/code/bencopeland/xgb-lags-v2) of an XGBoost model to use. The author himself calls it clearly overfitted.
- **O. Colegro, online learning.** [Fits the smoothing constants of the recovery formula during the test](https://www.kaggle.com/code/ocolegro/online-learning-027-offline-result), by searching for the values that best reproduce the observed reward. Clever, and 0.027 offline, with no private score that I could find.
- **pranavj, "RL with laws of physics".** [Adds a small drift to all predictions](https://www.kaggle.com/code/pranavj/rl-with-laws-of-physics), nudged toward values that were followed by higher rewards, treating rewards as masses and finding their centre of gravity. Paul Perry filed its private result under luck.
- **pravinbs, policy gradient.** A neural network trained by reinforcement learning. It scored [-0.463 in Paul Perry's rerun](https://github.com/paulperry/kaggle/tree/master/two-sigma-financial-modeling), far worse than predicting zero.

**Deep learning.**

- **anlthms.** A [neural network in Neon](https://github.com/anlthms/fmc-2017), reported at -0.0024 on validation, with the comment that the results "do not look promising". It is the only plain neural network solution I found.

## The technique matrix

![Matrix of nine techniques against the seven published top-20 solutions, with full, half and empty markers](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-15.webp)

A full marker means the team documents it. A half marker means a related form. Empty means the interview does not mention it or the code does not contain it, so for interview-only teams it is weaker evidence.

| Technique | Teams | My assessment |
| --- | --- | --- |
| Lags and differences | 2, 5, 7, 9, 12, 18 | The common base. Cheap, and it contains the recovered lag implicitly |
| Explicit recovered lag | 12, 18 (related: 2, 5, 7, 9) | Valuable, mainly because it also yields live volatility |
| Per-timestamp aggregates | 2, 5, 7, 12 | Strong as context, dangerous as a direct predictor |
| Linear models | 2, 5, 9, 12, 18 | Hard to beat at this signal level |
| Extra Trees | 2, 5, 9, 12, 18 | The favourite nonlinear model, always blended |
| Boosting | 7, 9, 12, 15 | Competitive only when heavily restrained, or balanced by others |
| Volatility step | 5, 7, 12, 18 (related: 9, 15) | The most transferable idea |
| Outlier rows removed or clipped | 2, 9, 12, 18 | Nearly free, and helps squared-error models |
| Refit during the test | 12 | Worked, but with 5% weight |

Two patterns stand out. First, **nobody in the documented top 20 used a neural network**. With 60 minutes, two CPU cores and an R of 0.03, there was no reason to. By the time of [Jane Street](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) four years later, that had changed.

Second, blends of linear models and Extra Trees appear in five of the seven. The two make different errors. A linear model extrapolates smoothly and gets the sign right in quiet markets. Trees react to conditions and are bounded by the values they have seen.

## Validation and the shake-up

![Slope chart on a log rank axis connecting public to private ranks: the public top three collapse below 900 while others hold or rise](/imgs/blogs/kaggle-two-sigma-financial-modeling-solutions-14.webp)

The public top three [fell to 925th, 948th and 912th](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29524). Meanwhile, someone who had [submitted once, two months earlier](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29380), sat in 25th.

How misleading was the public score? Paul Perry reran ten public models on the training holdout and listed their scores next to the public and private ones. I computed the rank correlations from [his table](https://github.com/paulperry/kaggle/tree/master/two-sigma-financial-modeling):

| Judge | Rank correlation with private score |
| --- | --- |
| Holdout, second half of training | +0.27 |
| Public leaderboard | -0.42 |

Ten hand-picked models prove nothing, and these were chosen partly *because* their ranks were interesting. Still, the direction matches what people reported: the public board was no better than a weak local holdout, and for this group it pointed the wrong way.

Three causes, in rough order of importance:

1. **Different periods.** If the split was by time, public and private were different markets. No amount of care in tuning to the first tells you about the second.
2. **R needs a lot of data to settle.** One competitor's analysis of [cumulative R](https://www.kaggle.com/code/sudalairajkumar/am-i-over-fitting) shows a simple Ridge model still below zero after 400 timestamps, before ending at +0.0175. The public portion was thought to be only about that long.
3. **Selection.** Two submissions a day for three months, by 2,063 teams, all watching the same noisy number.

The best evidence of difficulty is what people left behind. After the close, competitors [posted their unselected submissions](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29546). John Ma, 8th with 0.02895, had one at 0.0336. Oussama Errabia had one at 0.0261. Another person's best had a public score of 0.013 and private of 0.027, and he had thought it "too crazy" to pick. With only two final choices, some of the leaderboard measures which submissions people trusted.

What did a good process look like? [One top competitor](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26373) cut the second half into consecutive 100-step chunks and preferred models with fewer negative chunks and a higher median. Second place used four folds and full curves. Seventh watched R through time. The shared principle is to ask how *often* a model works, not how well it does in total.

## What did not work

- **Reinforcement learning from the reward.** Fifth place, Min and several others tried and gave up. Two problems were identified. The reward is one number for about a thousand predictions, so credit cannot be assigned. And it is [not additive](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26532): each step's R uses that step's own mean, so raising the average reward can lower the final score. The exception, ninth place's unselected 0.0333, used the reward only to help pick among sound models.
- **Neural networks and policy gradients.** Results from -0.0024 down to -0.46 in the public attempts.
- **Recurrent or classical time-series models.** Hard to use when `y` is hidden and features are already smoothed. As one competitor put it, averaging an average only lags what is already lagged.
- **Big feature packs.** utility saw large groups of features "significantly drop" his leaderboard score, but kept going because validation looked stable.
- **Separate models per volatility regime, for E2.** Worse in public, better in private, therefore dropped. Not a failure of the idea, but of the evidence available.
- **Orthogonal Matching Pursuit.** It appeared in every one of Stephen Smith's collapsed ensembles.
- **Unrestricted random forests.** One user [plotted predictions against truth](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29526) and found the direction was a coin flip. He moved to linear regression.

## Lessons to carry away

**1. Ask what an anonymous feature is a function of.** cc05 needed a lag, a running total and one regression to work out the best columns in the dataset. Try predicting *past* targets from *present* features. If the score is absurdly high, you have found how the feature was made.

**2. Judge the curve, not the endpoint.** Three of the top ten did this independently. My simulation suggests the strict version cuts unstable features from 44% to 2%.

**3. Separate direction from size.** Let the model decide which way. Set the size from current volatility. One line of code, two different implementations in the top 20.

**4. Treat the public score as one more fold.** It covers one period, and you have looked at it a hundred times. Weigh it accordingly.

**5. Make your two final picks disagree.** Stephen Smith's two shared a flaw and fell together. One choice from validation and one from a different idea is cheap insurance.

**6. Try removing things.** sdfoley's best submission came from deleting his clever ideas. tks deleted the difficult dates. In a problem that is 99.85% noise, each addition needs a strong case.

## What does not transfer to a real trading desk

An R of 0.038 is a plausible number for real daily prediction, and the host said as much on the evaluation page: "even a small R can deliver meaningful value". But the exercise omitted most of what makes trading hard.

- **No costs.** A signal based on yesterday's return changes its mind daily. Trading on it means paying the spread and moving the price each time. Short-term reversal is known for looking excellent before costs and poor after them.
- **No portfolio.** All rows count equally in R. A desk cares about position sizes, limits, and risk across correlated instruments. Being right on 500 tiny stocks at once may be a single bet.
- **The hidden lag was artificial.** The celebrated discovery recovers a number that any real trader has for free. The skill transfers. The feature does not.
- **Refitting is normal, not exotic.** Here a model had to survive an unknown stretch of time without fresh targets. A real desk would retrain. The [Jane Street 2024 competition](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) later fixed this by supplying lagged targets.
- **Anonymous data blocks common sense.** You cannot ask if a feature is still produced the same way, or why a relationship should exist. On a desk, that is the first question.

What does transfer is the discipline: time-ordered folds, gaps between training and validation, performance curves instead of single numbers, volatility-aware sizing, and suspicion of any improvement that arrives in one short burst.

Two Sigma returned to Kaggle in 2018 with [news data and real tickers](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions). For what came before this one, see the [early market competitions of 2011 to 2016](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016).

## References

Final ranks and scores come from Kaggle's private leaderboard; other scores are those reported by the authors or in Paul Perry's comparison.

**Competition**

- [Data and overview](https://www.kaggle.com/competitions/two-sigma-financial-modeling/data)
- [Solution sharing thread](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/wallstreetwolves-solution-sharing)
- [Request for top-100 kernels](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29465)
- [Why the true y is not returned](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26144)
- [Hypotheses about the data](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26076)
- [Using the reward](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26532)
- [CV strategies](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/26373)
- [Potential for shake-ups](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29380)
- [What happened to the public top teams](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29524)
- [How good was your choice of final models](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29546)
- [Linear vs non-linear models](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29526)
- [Congratulations thread](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29464)
- [The final result](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/30629)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 2nd | NimaShahbazi & mchahhou | [interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/25/two-sigma-financial-modeling-challenge-winners-interview-2nd-place-nima-shahbazi-chahhou-mohamed/) |
| 5th | best fitting | [interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/11/two-sigma-financial-modeling-code-competition-5th-place-winners-interview-team-best-fitting-bestfitting-zero-circlecircle/) |
| 7th | E2 | [writeup](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/e2-e2-public-lb-15-private-lb-8) |
| 9th | Pradeep and Arthur | [code](https://www.kaggle.com/code/phegde/team-pradeep-arthur-private-lb-10-solution) · [unselected RL version](https://www.kaggle.com/code/phegde/reinforcement-learning-private-lb-0-0333) |
| 12th | The "Team Rocket" | [writeup](https://www.kaggle.com/competitions/two-sigma-financial-modeling/writeups/the-team-rocket-4-public-13-private-solution) · [code](https://www.kaggle.com/code/titericz/team-rocket-13) |
| 15th | tks | [code](https://www.kaggle.com/code/tks0123456789/xgb-500-600-001) · [earlier variant](https://www.kaggle.com/code/tks0123456789/xgb-905-001) |
| 18th | Willie Liao | [code](https://www.kaggle.com/code/willieliao/et1-ridge3-med-adj) |

**Code and earlier work**

- [Physical meanings of technical_20 and 30, cc05](https://www.kaggle.com/code/chenjx1005/physical-meanings-of-technical-20-30)
- [Am I over-fitting, SRK](https://www.kaggle.com/code/sudalairajkumar/am-i-over-fitting)
- [Model comparison, Paul Perry](https://github.com/paulperry/kaggle/tree/master/two-sigma-financial-modeling)
- [Talk notes, happycube](https://github.com/happycube/kaggle2017/tree/master/twosigma)
- [Final submission, happycube](https://www.kaggle.com/code/happycube/lightly-annotated-final-submission-13-51)
- [two-sigma-03 code, sdfoley](https://www.kaggle.com/competitions/two-sigma-financial-modeling/discussion/29592)
- [linear-bag-1, A. Elsheikh](https://www.kaggle.com/code/ggrizzly/linear-bag-1-py)
- [ModelC, ouranos](https://www.kaggle.com/code/ouranos/modelc)
- [Mixed Ridge, ETR and XGB, cescfangs](https://www.kaggle.com/code/cescfangs/mixed-ridge-etr-xgb-private0-0252120)
- [Simple autoregression, den3b81](https://www.kaggle.com/code/den3b81/simple-autoregressive-pub-score-0-025-submit-fail)
- [two-sigma-playground, Trottefox](https://www.kaggle.com/code/trottefox/two-sigma-playground)
- [Blog series, Stephen Smith](https://smist08.wordpress.com/2017/03/13/playing-the-kaggle-two-sigma-challenge-part-5/)
- [xgb-lags-v2, BenCopeland](https://www.kaggle.com/code/bencopeland/xgb-lags-v2)
- [Online learning, O. Colegro](https://www.kaggle.com/code/ocolegro/online-learning-027-offline-result)
- [RL with laws of physics, pranavj](https://www.kaggle.com/code/pranavj/rl-with-laws-of-physics)
- [Neural network attempt, anlthms](https://github.com/anlthms/fmc-2017)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Early market competitions, 2011 to 2016](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016)
- [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions)
- [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
