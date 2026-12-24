---
title: "Kaggle Hull Tactical Market Prediction: One Number a Day, Six Live Months, and a 4th Place With No Model"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Every public solution we could find for the Hull Tactical S&P 500 allocation contest: what the penalised Sharpe metric rewards, how a rule-based reversal signal finished 4th, what the 7th-place repository says about its own luck, and why the position rule mattered more than the forecast."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "time-series", "portfolio-construction", "volatility-targeting", "sharpe-ratio", "gradient-boosting", "backtesting"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 36
---

> **TL;DR.** Hull Tactical (September 16, 2025 to June 25, 2026) asked for one number per trading day: how much of your money to hold in the S&P 500, from 0 (all cash) to 2 (double). Notebooks were locked on December 15, 2025 and then run on about six months of real market days. The score was a Sharpe ratio with two penalties. **How it was won is unknown:** ranks 1 to 3 (3.845, 3.842, 3.533) have published nothing. **The best documented solution is rank 4 (3.347), which used no machine learning:** a buy-after-a-dip signal, scaled up by a volatility target. Rank 7 (3.263) published its code and then a study showing that its own model did not beat buy-and-hold in six historical years. **The lesson:** with one asset and about 130 scored days, the rule that turns a forecast into a position moves the score more than the forecast does, and luck moves it more than either.

![Histogram of final private scores with medal lines, most teams bunched around 1.25 to 1.75 and a thin tail up to 3.845](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-1.webp)

The chart shows all 3,293 teams on the final private leaderboard. More than half the field sits between 0.75 and 1.75. The gold line is at 3.044, and only 19 teams scored 3 or more. Keep the shape in mind, because it is roughly what you would expect if most teams held something close to the index and a few got a good six months.

This post belongs to a series on Kaggle's market contests. The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) explains forecasting phases and metrics in general.

**Coverage.** We found 18 public solution descriptions whose author we could match to a final rank: five Kaggle writeups, five forum posts or comments, and eight GitHub repositories. All 18 are covered below, along with six descriptions that have no matching rank. Ranks and scores come from the final private leaderboard. Everything a team says about its own backtests is marked "(writeup)" or attributed to its repository.

## The game in plain language

You have $100. Each trading day, before the next day's market move, you choose a position:

- **0** puts all of it in cash, which earns the risk-free rate.
- **1** puts all of it in the S&P 500.
- **2** borrows another $100 and puts $200 in the S&P 500.

Anything in between is allowed. Betting on a fall is not: the lowest position is 0.

![Three positions on 100 dollars, and what each one gains or loses on a day of plus or minus one percent](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-2.webp)

If the index rises 1%, the three positions make about $0, $1 and $2. If it falls 1%, they lose $0, $1 and $2. So the whole competition is a dial. You turn it up before good days and down before bad ones, if you can tell them apart.

The host, Hull Tactical, runs a fund that adjusts its market exposure at the close of each trading day, so this is a simplified version of its own job. It framed the contest as a test of the efficient market hypothesis, the claim that prices already contain everything knowable. Prizes totalled $105,000, with $50,000 for first place.

## The metric, with worked numbers

The score starts as a Sharpe ratio: average return above cash, divided by the volatility of returns, scaled to a year. It is then divided by two penalties. The formulas below come from a copy of the [host's scoring notebook](https://www.kaggle.com/code/metric/hull-competition-sharpe) kept in the [rank 7 repository](https://github.com/QuasarHeart/Hull_Tactical_solution).

$$
\text{score} = \frac{\text{Sharpe}}{\left(1 + \max(0,\ \tfrac{\sigma_{\text{you}}}{\sigma_{\text{mkt}}} - 1.2)\right)\left(1 + \tfrac{g^2}{100}\right)}
$$

Here $\sigma$ is annual volatility, and $g$ is how many percentage points per year you earned **less** than the market. If you earned more, $g$ is zero.

![Two penalty curves: the volatility divisor is flat until 1.2 times the market and then rises in a line, the return divisor grows with the square of the shortfall](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-3.webp)

Take a market that returned 10% above cash with 16% volatility. Three ways to play it:

| Strategy | Return over cash | Volatility | Sharpe | Volatility divisor | Return divisor | Score |
| --- | --- | --- | --- | --- | --- | --- |
| Hold the index | 10% | 16% | 0.625 | 1.0 | 1.0 | **0.625** |
| Lean in hard | 12% | 22.4% | 0.536 | 1.2 | 1.0 | **0.446** |
| Mostly cash, good timing | 4% | 5% | 0.800 | 1.0 | 1.36 | **0.588** |

The third row has the best Sharpe and still loses to the index. It fell 6 points short of the market, so its divisor is $1 + 36/100 = 1.36$. That is the message of the metric: be better per unit of risk, but keep up with the market too.

Three consequences are worth stating, because the best solutions are built on them.

**A constant position barely matters below 1.2.** If you hold the same position every day, both return and volatility scale together, and the Sharpe ratio hardly changes. The score only moves when a penalty starts.

**The return penalty depends on the market's mood.** A cautious strategy that earns 40% of the market's return is 2 points short when the market makes 3.3% a year, and 12 points short when it makes 20%. The divisors are 1.04 and 2.44.

**In a falling market the metric turns upside down.** Dividing a negative number by a penalty makes it *less* negative. Robert Hatch [pointed this out](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/611256) in October 2025. We reran the idea on two simulated half-years of 126 days with 16% volatility, one drifting up and one down by the same amount:

![Score of a constant position in a rising and a falling simulated market, showing that double exposure scores least badly when the market falls](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-4.webp)

In the falling half-year, holding 1 scores -0.714 and holding 2 scores -0.151. The strategy that lost twice as much ranks higher. The live window ended up, so this flaw did not decide the final table, but it did shape the interim ones: on the March 23 rerun, buy-and-hold was deeply negative.

## The data

The training file has 9,048 rows, one per trading day, going back to 1990 by the rank 7 author's date mapping. There are 94 anonymised features in named families: market dynamics (`M`), macro (`E`), interest rates (`I`), price and valuation (`P`), volatility (`V`), sentiment (`S`) and binary flags (`D`). Many columns are empty in the early decades.

Three columns are labels. `forward_returns` is the S&P 500's next-day return. `risk_free_rate` is the fed funds rate, according to the data page. `market_forward_excess_returns` is the next-day return minus its five-year rolling mean, with extremes trimmed. Most model-based solutions trained on the third.

Two solvers looked behind the anonymisation. Albert Wang (rank 366) rebuilt `forward_returns` from SPY's dividend-adjusted closing price, matching 98% of the last 500 training rows to one part in a million. He also found that `risk_free_rate` matches the 13-week Treasury bill yield, not the fed funds rate. The rank 7 study found that `D1` and `D2` are the same column and that 14 pairs of features have a rank correlation of at least 0.90. That is far less than 94 independent clues. This is much milder than the detective work in [our post on reverse-engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data), because here the target was a public index from the start.

## Validation and the shake-up

### A public leaderboard that meant nothing

The public test set was a copy of the last 180 days of the training file, and the host said on the data page that public scores were not meaningful. AmbrosM [showed how to score above 17](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/608349) by optimising the 180 positions directly against known returns.

One detail in that thread teaches the metric well. If you know the future, betting 2 on every up day and 0 on every down day scores only about 10. The 17.4 solution does something odd: it bets *less* on big up days, so that every winning day earns the same small amount. A Sharpe ratio likes sameness more than it likes profit.

Even honest public scores misled. Andrey Chankin's leak-free 2.6 on those 180 days became 0.925 live. Cory Pleasance spent December watching his public score creep from 0.40 to 0.65 and later wrote that this was "the model being graded on data it had seen".

### Six months of reruns

![Timeline of the contest with the December 15 lock, five monthly reruns and the June 25 end](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-5.webp)

After the lock, Kaggle reran every notebook on new market days, with leaderboard updates on January 21, February 19, March 23, April 20 and May 21, 2026, and a final one on June 25. Two teams, ranked 366 and 479, recorded their scores at each step:

![Two frozen notebooks and buy-and-hold scored at six dates: all three swing together, from above 3.5 in January for the notebooks to below zero in March](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-6.webp)

Nothing in these notebooks changed between January and June. The same frozen code scored 3.589, then -0.403, then 1.699. The swings follow the market, which fell hard in March and recovered in April.

Vadim Nareyko [compared the January and February tables](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663201): only 2 of January's top 10 were still in the top 10 a month later, 37 of the top 100, and 260 of the top 500. Those two teams, ranked 1 and 2 in February with the same score, finished 232nd and 233rd.

### How much of this is luck?

One asset, about 130 days, and more than 3,000 teams with two submissions each. James Day measured the problem before the live phase began. On sliding 180-day windows, always holding the index scored above 2 in 4.9% of windows, with a mean of 0.600 and a standard deviation of 1.063 (writeup). A strategy's true edge would have to be enormous to stand out from that spread. We cover the general version of this problem in [market CV and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up).

### An open question: what did buy-and-hold score?

The host never released the live returns, so nobody knows exactly. Three competitors rebuilt it from public data and got 0.94 (rank 366), 0.86 (rank 7) and 0.80 (rank 479, price only). Rank 366 also showed that moving the last scored day by a week or two shifts his figure between 0.94 and 1.40.

The leaderboard hints at something higher. 596 teams finished between 1.50 and 1.55, and 234 of them at exactly 1.534. Constant positions below 1.2 produce nearly equal scores, so a cluster like this is what index-hugging entries would look like. One team in it, weke, had written that its strategy could barely be told apart from the market in backtests. This is our inference and nothing confirms it. If it is right, holding the index earned about 1.53, and the bronze line at 1.699 was barely above doing nothing.

## How it was won: unknown

Rank 1, lunalu (3.845), rank 2, FastScramblers (3.842) and rank 3, wynzaro (3.533) have no writeup, no forum description and no repository that we could find. A [thread asking for the top solutions](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/717746) got no answer. We will not guess at their methods. The deepest section below is therefore about rank 4, the best **documented** solution.

## Rank 4: YannFb, a dip-buying rule with a leverage dial

[YannFb's writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te) scored 3.347 with no learned model, no grid search and no ensemble. The organising idea is one line: portfolio equals alpha plus risk management. Most entrants asked how to predict tomorrow better. YannFb asked what the best portfolio is, given a signal he already trusted.

### Step 1: a signal from before the contest

The signal is short-term mean reversion: after a sharp fall, the market tends to bounce. It came from his own earlier research, was validated elsewhere, and was deliberately not tuned on the competition data. He withholds the construction, but the plot he published gives the outline. An indicator swings around zero as a z-score, with bands at +1.3 and -1.3. The plot title reads "long when cross lower bands, short when cross upper bands". Since the contest forbids shorting, only the buying half can appear as a position above zero.

**Why it could work here.** Two properties of the setting help. YannFb expects this kind of rule to do better in volatile or sideways markets, and the live window had a sharp fall in March and a strong recovery in April 2026. And a rule with one or two parameters cannot memorise 9,048 noisy rows the way a boosted tree with 94 inputs can.

**Assessment.** This is the step that is hardest to copy. The value is in having a tested idea *before* seeing the data. Someone who tried fifty reversal rules on this training set and kept the best would have the same formula and much weaker evidence.

### Step 2: inverse-volatility weighting

The signal is sparse. He told a commenter that it makes about 16 trades a year. During long quiet stretches it does nothing, which causes a technical problem: you cannot estimate the volatility of a strategy that has been in cash for three months.

So he blended in a few extra signals with little predictive power, chosen to keep the exposure profile smooth. Each signal gets a weight proportional to one over its own volatility:

$$
w_i = \frac{1/\sigma_i}{\sum_j 1/\sigma_j}
$$

![Three signals with volatility 5, 10 and 15 percent receive weights of 54.5, 27.3 and 18.2 percent](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-9.webp)

With volatilities of 5%, 10% and 15%, the inverses are 20, 10 and 6.67, and the weights come out at 54.5%, 27.3% and 18.2%. Every signal then contributes the same amount of risk: 5% times 54.5% equals 15% times 18.2%.

He considered the textbook alternative, solving for the weights with the best Sharpe ratio, and rejected it. That needs a covariance matrix estimated from short history, and the estimation error tends to be larger than the gain. With a handful of signals this is sound advice.

The line from this section that deserves to travel is: "A feature does not need to predict returns to improve a trading strategy." The extra signals are ballast.

**Assessment.** Small contribution, very low risk. It makes the next step possible.

### Step 3: volatility targeting

Now scale the whole portfolio so that its volatility matches a chosen target:

$$
L_t = \frac{\sigma_{\text{target}}}{\hat\sigma_t}, \qquad \text{position}_t = \text{clip}(L_t\, w_t,\ 0,\ 2)
$$

The volatility estimate uses a long window and is updated only now and then, so that one wild week does not swing the leverage. He says this overlay contributed more to the final score than almost any change to the signal.

![Three lanes on one time axis: an oscillator dipping below its lower band, the short blocks of exposure this creates, and the same blocks scaled up and clipped at 2](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-7.webp)

The drawing is an illustration, but it follows his published exposure plot for the main signal. That plot surprised us. The exposure sits at **zero on most days** and jumps to near 2 for short bursts. His scale factor usually runs between 1.5 and 4, with spikes to about 17 when the signal had been quiet for so long that its measured volatility collapsed. Those spikes show exactly why the ballast signals and the clip at 2 are needed.

His backtest numbers (writeup), covering about 26 years:

![Backtest bars for the plain signal, the volatility-targeted version and buy-and-hold: return, volatility, drawdown and Sharpe](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-8.webp)

| Version | Annual return | Volatility | Sharpe | Worst drawdown |
| --- | --- | --- | --- | --- |
| Plain signal | 5.2% | 7.7% | 0.68 | -13.6% |
| With volatility targeting | 9.4% | 14.3% | 0.66 | -25.8% |
| Buy and hold | 6.3% | 19.2% | 0.33 | -63.8% |

Look at the Sharpe column. Volatility targeting did **not** improve it: 0.68 became 0.66. What it did was raise the return from 5.2% to 9.4%, from below the market to above it. Under a plain Sharpe metric the overlay would be worthless. Under this metric it removes the return penalty while keeping volatility at 14.3 / 19.2 = 0.74 of the market's, far under the 1.2 limit.

The averages understate the benefit. A shortfall of 1.1 points costs almost nothing, since $1 + 1.21/100 = 1.012$. The overlay earns its place in strong half-years, when a strategy that sits mostly in cash can trail by 10 points and have its score halved.

### A toy version

The script below builds a fake market with slow volatility cycles and a small rebound after sharp falls, then adds the pieces one at a time. The rebound is planted by us, so this shows how the *portfolio steps* behave and says nothing about whether the effect exists in reality.

```python
import numpy as np
rng = np.random.default_rng(4)
Y, YEARS, RUNS = 252, 20, 200
N = Y * YEARS

def score(pos, r):
    s = pos * r
    sm, mm = np.expm1(np.log1p(s).mean()), np.expm1(np.log1p(r).mean())
    sharpe = sm / s.std(ddof=1) * Y**0.5
    vol = 1 + max(0, s.std(ddof=1) / r.std(ddof=1) - 1.2)
    gap = max(0, (mm - sm) * 100 * Y)
    return sharpe / (vol * (1 + gap**2 / 100)), sharpe, sm * Y * 100, s.std(ddof=1) * Y**0.5 * 100

def market():
    logv = np.zeros(N)
    for t in range(1, N):                       # slow volatility cycles
        logv[t] = 0.985 * logv[t-1] + 0.07 * rng.standard_normal()
    v = 0.009 * np.exp(logv - 0.08)
    r, lag = np.zeros(N), 0.0
    for t in range(N):                          # small reversal after big drops
        r[t] = 0.0002 + 0.0022 * (lag < -1.0) + v[t] * rng.standard_normal()
        lag = r[t] / v[t]
    return r

def trailing_std(x, w=60, every=20):
    out = np.full(len(x), np.nan)
    for t in range(w, len(x)):
        out[t] = x[t-w:t].std(ddof=1) if (t - w) % every == 0 else out[t-1]
    return out

rows = {k: [] for k in ("hold the index", "sparse signal", "sparse, targeted", "blend", "blend, targeted")}
for _ in range(RUNS):
    r = market()
    z = np.r_[0, r[:-1]] / np.nan_to_num(trailing_std(r), nan=r.std())
    alpha = (z < -1.0).astype(float)            # buy only after a sharp drop
    calm = np.ones(N)                           # low-alpha, always-on exposure
    sa, sc = trailing_std(alpha * r, 250), trailing_std(calm * r, 250)
    wa = (1 / sa) / (1 / sa + 1 / sc)           # inverse-volatility weights
    blend = wa * alpha + (1 - wa) * calm
    goal = trailing_std(r, 250)                 # aim at the market's own volatility
    a2 = np.clip(alpha * goal / sa, 0, 2)       # scale up, then clip at the 2x limit
    b2 = np.clip(blend * goal / trailing_std(blend * r, 250), 0, 2)
    k = slice(520, N)
    for name, p in zip(rows, (calm, alpha, a2, blend, b2)):
        rows[name].append(score(p[k], r[k]))
print(f"{'':16s}{'score':>7s}{'sharpe':>8s}{'ret %':>7s}{'vol %':>7s}")
for k, v in rows.items():
    m = np.mean(v, 0); print(f"{k:16s}{m[0]:7.2f}{m[1]:8.2f}{m[2]:7.1f}{m[3]:7.1f}")
```

```console
                  score  sharpe  ret %  vol %
hold the index     0.76    0.76   11.7   15.5
sparse signal      0.83    1.06    6.9    6.5
sparse, targeted   1.01    1.03   13.4   13.0
blend              0.96    1.11    8.5    7.7
blend, targeted    1.07    1.07   16.1   15.1
```

The pattern matches his table. Targeting slightly lowers the Sharpe ratio (1.06 to 1.03) and roughly doubles the return (6.9% to 13.4%). The score rises from 0.83 to 1.01 because the return penalty disappears.

### What it does not prove

YannFb is open about the weak spot: the strategy lags in calm rising markets. We would add a second one. At 16 trades a year, the live window contained about eight trades. The volatility figures agree. If exposure is either 0 or 2 and the market is equally wild on all days, a ratio of 0.74 implies being invested on about 14% of days, since $0.74^2 / 4 \approx 0.14$. That is roughly 18 of 130 days, and probably fewer, because the days after a sharp fall are wilder than average. A few good bounces in spring 2026 can account for a large part of the difference between 3.3 and 1.5.

He also names a regret: he did not average slight variations of the signal. With so few trades, spreading the entry rule over several thresholds would have been cheap insurance.

**Assessment.** The best-reasoned solution in the contest. The alpha is private and its live evidence is thin, but the portfolio layer is fully described, cheap to build, and matched to the metric. It is also the only documented top-10 entry whose author could say in advance when it would fail.

## Rank 7: QuasarHeart, a strong score and an honest autopsy

QuasarHeart finished 7th with 3.263. The [repository](https://github.com/QuasarHeart/Hull_Tactical_solution) contains the submitted notebook and a long follow-up study, written in Chinese. The study is the most useful document this contest produced, because it sets out to disprove its own result.

### The submitted notebook

1. Take only the last 800 training days, about three years.
2. Build five extra features: `I2 - I1` (a spread between two rate columns), `M11` divided by the mean of three rate columns, and the products `V1*S1`, `M11*V1` and `I9*S1`.
3. Fit ElasticNet, XGBoost (350 trees) and LightGBM (200 trees) to the excess return, and add them with weights 0.45, 0.55 and 0.45. These sum to 1.45, so the forecast is inflated by 45%.
4. Multiply by 600 when `V1` is below its median and by 400 otherwise, then clip to 0 to 2.
5. Divide by 1.2 times a volatility estimate that mixes the last 20 days of returns with `V1`, and clip again.
6. Average with yesterday's position: 75% new, 25% old.

**A bug that did no harm.** The code intends to retrain every day on fresh data. It never does. After feature building, the saved row no longer contains the lagged target column, so the retraining branch cannot run. We checked this in the notebook. If the branch *had* run, it would have set the new target to null and then raised an error on nulls, so the bug may have saved the entry. A 7th-place "online learning" system was a frozen model.

### Did the model work?

The author replayed the pipeline on six calendar years with strict time order, 1,488 days in all, and on the live window using rebuilt returns.

![The model scores below buy-and-hold on the six historical years and well above it in the live window](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-10.webp)

Averaged over the six years, buy-and-hold scored 1.498, the frozen model 0.833 and a daily-retrained version 0.871. In the 131-day live window the order reversed: 0.860 for buy-and-hold against 2.090 and 2.148. Even then, the local rebuild gives 2.09 to 2.25 while Kaggle awarded 3.263, a gap the author reports and cannot fully explain.

He then took the live result apart on a slightly longer 137-day window:

![Score is flat for multipliers from 100 to 800 and collapses when the forecast sign is flipped](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-11.webp)

- **Flip the sign of every forecast** and the score falls from 2.192 to 0.055. The direction carried something.
- **Change the multiplier** anywhere from 100 to 800 and the score stays between 2.16 and 2.50. The 600/400 switch adds nothing over a constant.
- **Remove the smoothing** and it falls to 2.014.
- **Delete one five-day block in April** and it falls by 0.653. Three days supplied 53% of April's gains.
- **Correct for running six tests** and the best p-value, 0.014, becomes 0.085.

His verdict is "inconclusive but auditable", and he froze the model instead of tuning it further.

**Assessment.** The recipe is ordinary, and the next sections show other teams with nearly the same one at ranks 39 and 100. The contribution is the audit: baselines of hold, fixed 1.25 and volatility-only; a flipped-signal test; a leave-a-block-out test; and a multiple-testing correction. If you copy one thing from this post into your own work, copy that list.

## Ranks 5, 6 and 8 to 10

wen chong yu (3.288), Daniel Ferreira NIAS-IA (3.281), Ling Yue (3.231), pingpang (3.204) and Prx (3.201) have no public description that we could find.

## Rank 27: Schoolarr, 13,207 candidates and a baseline of 1.11

The team's [repository](https://github.com/surrround/Kaggle-Hull-Tactical-Market-Prediction) and notebook describe a 2.891 entry in three moves.

![9,048 days cut to the last 2,079 complete rows, and 94 columns expanded to 13,207 candidates and reduced to 150](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-12.webp)

**Keep only complete rows.** Features here switch on at different dates and then stay on. Filling a gap backwards copies the future into the past. So the team dropped everything before day 6969, the first day on which all 94 features exist. That discards 77% of the rows and leaves 2,079.

**Search pairs of features.** Every pair is added, subtracted and multiplied: 4,371 pairs times 3 is 13,113, plus the 94 originals makes 13,207. A first XGBoost ranks them and the top 150 go to a second one with 500 trees of depth 5.

**Start from the market.** The position is `clip(1.11 + 400 * forecast, 0, 2)`. With a forecast of zero you hold 1.11, slightly more than the index.

**Assessment.** The third move is the strongest. Because the metric punishes lagging the market, "own the index and tilt" is a safer default than "own nothing until convinced". The second is the riskiest: choosing 150 winners from 13,207 candidates on 2,079 noisy rows will select a lot of noise, and a learning rate of 0.83 is very high for 500 trees. The repository reports no ablation, so we cannot say what the search added. Its candour about backward filling is worth copying.

![Four published rules that turn a forecast into a position, from a steep line starting at zero to a gentle line centred on one](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-13.webp)

The chart puts four published position rules on one axis. For a forecast of zero they hold 1.11, 0, 1 and 1. For a forecast of +0.3% they hold 2.0, 1.5, 1.9 and 1.45. Same forecast, very different portfolios.

## Rank 39: Eabo Xu's team, the same skeleton with fewer parts

[This silver-medal repository](https://github.com/Eabo-X/Hull-Tactical-Market-Prediction-Silver-Medal) (2.798) is close kin to rank 7: the last 800 days, the same five derived features, and the same 75/25 smoothing. It drops ElasticNet and the volatility division, averages XGBoost (300 trees, depth 6) and LightGBM (200 trees) equally, and maps with `clip(500 * forecast, 0, 2)`.

The repository gives a useful trace. With forecasts of 0.002, 0.004 and -0.001, targets are 1, 2 and 0, and the smoothed positions are 0.750, 1.688 and 0.422. Smoothing means a single bad forecast cannot take you fully out of the market.

**Assessment.** Fitted once, frozen for six months, simpler than rank 7 and only half a point lower. That is further evidence that the extra machinery at rank 7 was decoration. The interest-rate columns are filled backwards inside the training window, a small leak in training but not at prediction time.

| Rank | Score | Window | Models | Position rule |
| --- | --- | --- | --- | --- |
| 7 | 3.263 | last 800 days | ElasticNet, XGBoost, LightGBM | 600/400 multiplier, divide by volatility, smooth |
| 39 | 2.798 | last 800 days | XGBoost, LightGBM | 500 multiplier, smooth |
| 100 | 2.407 | last 800 days, sliding | ElasticNet, XGBoost, LightGBM | 600/400 multiplier, divide by volatility, smooth |

The three share so many constants that a common public ancestor is likely, though none of them names one. Their scores still differ by 0.86, which gives a feel for how much small choices and chance contribute.

## Rank 47: Dan Harris, a network that outputs the position

Dan Harris (2.724) described his entry in a [forum reply](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/690084) while the live phase was running. It is a custom Keras network with three heads: a price forecast and a confidence interval, both trained with squared error, and an allocation trained with a Sharpe-based loss. Each head has its own forward pass and optimiser. Training alternated 300 epochs on the full data with 300 epochs on quarter-size batches for about 48 hours of CPU time, and he finally refitted on 100% of the data.

He reported a Sharpe near 12 in-sample and 8 on the held-out 30%. Live, it was 2.724.

**Assessment.** The idea is appealing, since it trains directly on the thing being scored. We discuss that family in [metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses). The drop from 8 to 2.7 is the caution. An out-of-sample Sharpe of 8 on a daily index strategy is not credible, and usually means that something leaked or that the test block was consulted while choosing the design. It was still the best-placed neural entry with a description.

## Rank 61: Nikitas Rafael Nikitas, all in or all out

[This writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/single-model-simple-decision-61st-place-silver) (2.565) is a single LightGBM with the plainest position rule in the silver zone.

- **Features.** Fourteen chosen columns get lags of 1, 3, 5, 7, 14 and 20 days plus rolling means and standard deviations over 2, 5, 10, 20 and 60 days. That is 16 new columns each, 224 in total.
- **Tuning.** Optuna maximises the average Spearman rank correlation over four time-ordered folds. The model only has to order days from worse to better, not predict their size.
- **Position.** 0 or 1. Never leverage, never a fraction.

He tried positions between 0 and 2 and they scored lower. So did blends with CatBoost and XGBoost.

**Why it worked.** A forecast this weak might be right about the sign and useless about the size. Rounding it to two states throws away the useless part. It also caps volatility at the market's, so the volatility penalty can never apply.

**Assessment.** A strong default for a low-signal problem, and easy to explain. The cost is that you can never earn more than the market on a good day, so in a long rally every exit is a possible return penalty. His evidence for "dynamic scored lower" is leaderboard-based, and here that leaderboard was the last 180 training days, so treat the comparison with care.

## Rank 100: Tingkai Kung, retraining every day

[Tingkai Kung's writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/100th-place-ensemble-prediction-naive-allocation) (2.407) has the rank 7 skeleton with more moving parts, and it is the most detailed account of an online system.

- **Models.** ElasticNet 0.30, XGBoost 0.35, LightGBM 0.35, on the top 50 of about 85 features. Fixed weights beat a Ridge stacker, which overfitted folds of about 135 rows.
- **Online loop.** Each day adds yesterday's row with its now-known target, trims to 800 rows and refits all three models.
- **Two-tier tuning.** A heavy search at startup (30 trials over 5 folds), then every 50 days a 15-second search in a narrow band around the current settings.
- **Position.** Signal multiplier of 600 in calm markets and 400 in wild ones, divided by 1.2 times a volatility estimate, then 75/25 smoothing.

He calls predicting the de-meaned target, not the raw return, the single biggest gain in stability. What failed: per-day full tuning (too slow), extra models (no diversity), and rolling features, for a reason covered next.

**Assessment.** The daily refit is what everyone wanted to build, and it finished behind two frozen cousins. The rank 7 study also found no significant benefit from retraining. We would keep the refit for a multi-year deployment and not expect it to pay in six months. Our [post on online learning](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase) looks at contests where it did.

One claim needs a correction. The writeup says dividing by 1.2 aims the strategy just under the metric's volatility limit. The limit is on your volatility *relative to the market's*. Holding a constant 1.2 reaches it in calm and wild markets alike. Dividing the signal by an absolute volatility estimate just makes positions smaller when volatility is high. That may be sensible, but it is a different thing.

## Rank 163: five members, one tanh and a leak worth 0.6

[This team](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/163th-place-solution-sharpe-ratio-2-16) (2.156) wrote the best short list of traps:

1. **Backward filling leaks.** Correcting it cost their own score about 0.6 (writeup).
2. **The public test set is inside the training set.** Exclude the last 180 days before you believe any local number.
3. **The API serves one day at a time.** Position rules based on quantiles of a batch of forecasts stop meaning anything when the batch is one row.

The position is `tanh(3 * x / 0.006) + 1`, with the forecast first clipped to plus or minus 0.6%. A forecast of zero holds 1, and +0.3% holds 1.9. The S-shape saturates, so an extreme forecast cannot dominate.

They report 2.19 on training data and 2.16 six months later, and call this robust. We read it as mostly a coincidence. They also say that the model tracked the index, doing better when it rose, and the reruns above show how far any single entry travelled in between. They name the lack of time-series cross-validation as a limitation.

**Assessment.** The trap list is worth more than the model. The curve is a good compromise: centred on the market like rank 27, bounded like rank 61.

## Rank 225: Shih Hua Chou, leaning in when it is calm

[Shih Hua Chou](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/225th-bronze-1st-try-simple-single-lgbm-and-vola) (1.958) also used a single LightGBM on the excess-return target, with rolling statistics from a few days up to a quarter, lagged differences and lagged targets. The position is a scaled tanh times a multiplier driven by the trailing volatility of **the model's own predictions**: higher when they are calm, cut when they are erratic.

**Assessment.** Using the volatility of forecasts as a cheap measure of confidence is an interesting twist on volatility targeting, though a model can be calmly wrong. No parameter values or ablations are given. He adds that an aggressive and a consistently conservative version both did well privately, which suggests the multiplier was not decisive.

## Rank 364: Qamar Usman, tilt gently around the market

[This repository](https://github.com/Qamar-usman-ai/hull-tactical-asset-allocation-lgbm) (1.704) trains one shallow LightGBM (depth 5, learning rate 0.01, early stopping) on the two best-known derived features, a lagged return and a 100-day smoothed average. The position is `clip(1 + 150 * forecast, 0, 2)`.

Training $R^2$ is 0.31 and validation $R^2$ is 0.0226, on 248 days. The README treats 0.0226 as excellent. It would be, if it held up, but a figure of that size on 248 rows is easily produced by chance, and early stopping used the same rows.

**Assessment.** The gentle slope is the right instinct. A forecast of +0.3% moves the position only from 1 to 1.45, so when the model is wrong you still own roughly the index.

## Rank 366: Albert Wang, the last bronze but one, and a second audit

[Albert Wang's repository](https://github.com/datahubber/hull-tactical-market-timing) (1.699) averages three neural classifiers (a BiGRU, a BiGRU with attention and an MLP) that look at 20-day windows and predict up or down. The rule: if the probability of a rise is at least 0.49, hold 1.2, otherwise hold 0.

He later rebuilt it with a purged walk-forward test on 3,024 days, in six blocks:

| Rule | Mean score over 6 blocks |
| --- | --- |
| Buy and hold | 0.77 |
| Always 1.2 | 0.75 |
| Ensemble with percentile tiers | 0.60 |
| Ensemble with the 0.49 rule | 0.84 |

The 0.49 rule's edge comes from about 6% of days spent flat, and is not statistically significant. The most instructive number is about tuning. A position rule tuned on a block beat buy-and-hold by 0.53 *on that block* and lost to it by 0.05 on the next one.

**Assessment.** A classifier with an AUC of 0.505 to 0.517 is close to a coin toss, and the author says so. The rule amounts to "own 1.2 unless something looks wrong", which is a reasonable portfolio even with a weak model.

## Rank 435: GEB, forecasting a distribution

[Sherlock Banks and Zhu Junlin](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/664108) (1.620) came from power-system forecasting and brought its toolkit. LightGBM, CatBoost and XGBoost predict the mean, the variance and several left-tail quantiles of tomorrow's return. A small optimisation then picks the position, with penalties for variance, for CVaR (the average loss on the worst days), for turnover, and for approximations of the two competition penalties. That policy is blended with a simple signal rule.

They tuned only the penalty weights and left the tree models at fixed settings, reasoning that the forecast had little left to give. Selection rewarded a high average and a low spread across walk-forward folds of 125 days.

**Assessment.** The most principled design in the set, and the right framework for a real desk with many assets. With a single asset and almost no signal, the optimiser has little to work on, and its answer is close to "own about the index". A mid-table finish is no verdict on the method.

## Rank 479: Cory Pleasance, and the features that were not there

[Cory Pleasance](https://github.com/Cpleasance/hull-tactical-market-prediction) (1.588) also wrote a [plain-English retrospective](https://corypleasance.com/posts/hull-tactical-market-prediction/). The model is a small XGBoost (depth 3, heavy regularisation) on 94 features plus lags and 20-day volatility, tilting around 1. Cross-validation gave 0.93 with a standard deviation of 0.95 across five folds.

His post-mortem found a bug that several teams shared:

![During training a lag column is filled from the previous row, but at prediction time a single row arrives and the lag is empty, so a constant is used](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-14.webp)

The lag is computed by looking one row up. In training there is always a row above. In the live API a single row arrives, so the lag is empty and gets filled with the training median. Most of the engineered features were constants for six months. Tingkai Kung hit the same wall and dropped those features. The fix is to keep a history of past rows inside the predict function, plus one test: compute the features for a past date both ways and compare.

He also picked the bet size using predictions on the training data, where $R^2$ was 0.68, while validation $R^2$ was -0.08. The search chose the largest value in its grid, which he now calls a red flag.

**Assessment.** An ordinary model with an unusually valuable post-mortem. Checking that training and serving agree is the cheapest improvement available to almost any deployed model.

## Below the medals

**Rank 1,808: James Day (1.259).** After failing to find signal that survived from the first 70% of the data to the last 30%, he [optimised the guessing instead](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663022). Kaggle keeps the better of two submissions, so submit two random strategies that mirror each other around 1. When one does badly, the other tends to do well.

![Chance that the better of two submissions scores above 2: 4.9 percent for holding the index, 13 to 15 percent for mirrored random pairs](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-15.webp)

In his backtest this lifts the chance of scoring above 2 from 4.9% to about 14%. A quick simulation of ours shows where the lift comes from:

```python
import numpy as np
rng = np.random.default_rng(7)
Y, DAYS, WORLDS = 252, 131, 20000
r = rng.normal(0.08 / Y, 0.16 / Y**0.5, (WORLDS, DAYS))   # one six-month market per row

def score(p):
    s = p * r
    sm, mm = np.expm1(np.log1p(s).mean(1)), np.expm1(np.log1p(r).mean(1))
    sd = s.std(1, ddof=1)
    vol = 1 + np.maximum(0, sd / r.std(1, ddof=1) - 1.2)
    ret = 1 + np.maximum(0, (mm - sm) * 100 * Y)**2 / 100
    return sm / sd * Y**0.5 / (vol * ret)

u = rng.uniform(0, 2, r.shape)
v = rng.uniform(0, 2, r.shape)
arms = {"always 1.0": score(np.ones_like(r)), "one random": score(u),
        "best of two, unrelated": np.maximum(score(u), score(v)),
        "best of two, mirrored": np.maximum(score(u), score(2 - u))}
print("correlation, unrelated pair", np.corrcoef(score(u), score(v))[0, 1].round(2),
      "| mirrored pair", np.corrcoef(score(u), score(2 - u))[0, 1].round(2))
for k, a in arms.items():
    print(f"{k:24s} mean {a.mean():5.2f}   P(score > 2) {100*(a > 2).mean():4.1f}%")
```

```console
correlation, unrelated pair 0.67 | mirrored pair 0.44
always 1.0               mean  0.42   P(score > 2) 13.1%
one random               mean  0.43   P(score > 2) 10.0%
best of two, unrelated   mean  0.78   P(score > 2) 16.1%
best of two, mirrored    mean  0.90   P(score > 2) 18.9%
```

In our made-up market, one random strategy is no better than the index. The gain comes from having two tickets, and mirroring makes them more different. Lennart Haupts used a softer version around a weak model and finished 290th with 1.829.

**Assessment.** Correct arithmetic, zero investment value, and in this case no reward either. The host said in the forum that it would not count a plain random submission as a winner. What it demonstrates is how much "best of two" inflates a leaderboard.

**Rank 2,071: Andrey Chankin (0.925).** [His December writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043) was the most popular of the training phase. He computed about 6,800 relative features and kept about 130 by averaging three CatBoost importance ranks. The target was the *ideal position*, not the return: 0 for days below the cash rate and 2 for days above, with the best 10% of positive days pushed to 4 and the worst 10% to -2 so that predictions would spread out. Setting weak predictions to zero lifted one backtest from 1.07 to 1.67.

**Assessment.** Position-as-target is a neat idea, since it lets the model learn the decision. The threshold was chosen on the same folds that reported the gain, which is the pattern Wang measured: large in-sample, nothing afterwards.

**Rank 2,318: Blair Cheng's team (0.588).** [This repository](https://github.com/blair-cheng/hull-tactical-market-prediction) finds the single most similar five-day window among 1,265 historical ones, using five features and cosine similarity. If the 20 days after that window were good, hold 2, otherwise 0. The README reports a validation Sharpe of 1.36 and rank 240, which does not match the final table and may be an interim position.

**Assessment.** One nearest neighbour is the noisiest possible vote, and the 0-or-2 rule doubles the price of every mistake. Averaging the 50 closest windows and tilting around 1 would be a fairer test of a reasonable idea.

**Rank 2,379: Denis Serbin (0.483).** [This repository](https://github.com/DenisSerbin/Hull-Tactical-Market-Prediction) uses one XGBoost and a base position of 0.25, plus or minus the forecast times 80 (or 40 for forecasts above a threshold). A forecast of +0.3% gives a position of only 0.49. He notes that the version with cleaner data handling scored lower, 0.387.

**Assessment.** A direct illustration of the return penalty. A strategy that owns a quarter of the market falls behind whenever the market rises. Compare rank 27, with a baseline of 1.11.

**Rank 2,859: Chirag (0.158).** [This early post](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/610375) describes a logistic regression for down days: hold 0.5 if the probability is at least 0.60, otherwise 1. It trained on three years and validated on six months, but filled gaps backwards. The author may have submitted something else later.

**Assessment.** A sensible first baseline. It only ever reduces exposure, so its best case is modest and its worst case is a missed rebound.

### Descriptions without a final rank

- **[Shwet's project post](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/617704):** lags, RSI, MACD and Bollinger bands into LightGBM, XGBoost and a random forest, with a simulated Sharpe of 0.509. YannFb's reply there asks for a distribution of scores over many 125-day windows, which is good advice for everyone.
- **[Fred Blum's "market emotions" system](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/702403):** a proprietary mood profile with claims from 1990 to 2026 and no method. A reader noted that its 54% win rate matches the share of days on which the index rises anyway.
- **[DJHoulihan's transformer](https://github.com/DJHoulihan/Hull_Market_Prediction):** outputs the position directly with a Sharpe loss. The README reports 1.85 on validation and about 0.03 (against 0.09 for the market) over the full training set, so it lost to holding the index on the data it was fitted to.
- **[aydiny's ensemble](https://github.com/aydiny/hull-tactical-market-prediction):** two LightGBM classifiers on different time horizons, trained on a risk-adjusted ideal position, with periodic retraining. No result is reported.
- **[ytake828's k-strategy](https://github.com/ytake828/k-optimal-strategy):** the closed-form version of the 17.4 public solution. It needs the day's return in advance, so its headline score is a public-leaderboard artefact.
- **[BolinYan38's regime retrieval](https://github.com/BolinYan38/Hull-Tactical):** a later research project that picks among six strategies by comparing recent market states with optimal transport, tested on 1,609 days with 1 basis point costs. It is not described as a competition entry.

A few other repositories advertise ranks that we could not reconcile with the final table, so we left them out. Interim leaderboards were live for months, and a rank from February says little about June.

## The technique matrix

![Matrix of ten techniques against thirteen ranked solutions, with filled cells where the source describes the technique](/imgs/blogs/kaggle-hull-tactical-market-prediction-solutions-16.webp)

The columns are the 13 described solutions down to rank 479. Reading across the rows:

**Boosted trees are everywhere** (9 of 13) and explain nothing about rank, since they appear at 7 and at 479. We compare them with networks across contests in the other posts of this series, such as [Jane Street real-time](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions).

**Recent data only** shows up in ranks 7, 27, 39 and 100. *What:* train on 800 to about 2,100 days, not 9,048. *Why:* old rows are mostly empty and describe another market. *Assessment:* a sensible, cheap choice, and the most consistent habit among the top model-based entries. Four related solutions are still weak evidence.

**A baseline near 1 plus a tilt** appears at 27, 163, 364 and 479. *Why:* it switches off the return penalty by default. *Assessment:* the best risk-adjusted choice for someone with a weak model. Note that ranks 4, 7 and 39 start from zero instead, so this lifts the floor and may not produce the ceiling.

**Volatility scaling of the position** appears at 4, 7, 100 and 225. *Assessment:* valuable when it scales a low-exposure strategy up, as at rank 4. In rank 7's own multiplier test the size hardly mattered between 100 and 800.

**Two-state positions** appear at 61 and 366. *Assessment:* a cheap form of regularisation for a forecast that knows direction better than size.

**Smoothing** with yesterday's position appears at 7, 39 and 100. *Assessment:* worth about 0.18 in rank 7's window (2.192 against 2.014), and in real life it saves trading costs too.

## What did not work

- **Tuning the position rule on the period you report.** Wang's measurement is the clearest: +0.53 in-sample, -0.05 on the next block. Chankin's threshold and Pleasance's bet size are the same mistake.
- **Backward filling.** It hands the model values from the future. The rank 163 team put the damage at about 0.6. Rank 27 avoided it by dropping incomplete rows.
- **Lag features in a one-row API.** They silently turned into constants at rank 479 and were dropped at rank 100.
- **Bigger ensembles.** Reported as worse or no better at ranks 61 and 100. YannFb, who ran none, wishes he had averaged variants of his *signal*, which is a different use: it reduces dependence on one threshold.
- **Retraining more often.** Rank 7's study shows positive point estimates with intervals that all cross zero. Rank 100 retrained daily and finished behind frozen relatives.
- **Permutation importance.** Chankin found it unstable from run to run, as you would expect when no feature matters much.
- **Leaning on the public leaderboard.** It rewarded memory of 180 known days.

Several of these also appear in [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions) and [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions), so they are not quirks of this dataset.

## Lessons

1. **Write down the do-nothing score first.** Here it was "hold 1 every day". Rank 7's model lost to it over six years, and the author only knew because he checked.
2. **Design the position map as carefully as the model.** Decide where a zero forecast lands, how steep the slope is, and what limits the bet.
3. **Read a penalty for what it does in every regime.** This one pushes cautious strategies up towards the market in rallies, and rewards recklessness in crashes.
4. **Bring an idea from outside the dataset when signal is this weak.** Prior evidence is the one thing the training set cannot overfit.
5. **Report a distribution.** One number over 130 days is an anecdote. Use many windows, and look at the worst ones.
6. **Attack your own result.** Flip the signal, delete the best week, correct for the number of tests you ran.
7. **Test that serving equals training.** One comparison on one past date would have caught the lag bug.

## What does not transfer to a real trading desk

**No costs.** Trading was free in the score. Rank 7's position changed by about half the portfolio per day. Rank 4's 16 trades a year would survive real costs far better.

**Free leverage.** A position of 2 borrows at the fed funds rate with no margin calls. Real borrowing costs more, and a leveraged fund can be forced to sell at the bottom.

**One asset.** A desk spreads weak forecasts over hundreds of instruments, because many small independent bets add up. One bet a day on one index gives you about 130 chances, which is why nobody's edge here can be proven. [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) and [Optiver's closing auction](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) are closer to that breadth.

**A prize for extremes.** With gold for the top 17 of 3,293, a high-variance entry is rational. With your own money it is not.

What does transfer is the shape of rank 4's thinking: start with a small idea you have reason to believe, size it by risk, know in advance when it will fail, and refuse to tune it to the test. And if you want to try, there is now a fair way to do it. Hull Tactical [publishes the dataset daily](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/737498), so you can freeze a model today and score it on days that have not happened yet.

## References

Ranks and scores are from the final private leaderboard; backtest figures are the authors' own.

**Competition**

- [Overview](https://www.kaggle.com/competitions/hull-tactical-market-prediction)
- [Host's metric code](https://www.kaggle.com/code/metric/hull-competition-sharpe)
- [Metric issue: negative Sharpe](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/611256)
- [Public leaderboard: 17 is possible](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/608349)
- [Leaderboard EDA](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663201)
- [Where are the top solutions?](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/717746)
- [Daily dataset announcement](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/737498)

**Solution writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 4th | YannFb | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te) |
| 7th | QuasarHeart | [code and study](https://github.com/QuasarHeart/Hull_Tactical_solution) |
| 27th | Schoolarr | [code](https://github.com/surrround/Kaggle-Hull-Tactical-Market-Prediction) |
| 39th | Oscar C F Tsang (with Eabo Xu) | [code](https://github.com/Eabo-X/Hull-Tactical-Market-Prediction-Silver-Medal) |
| 47th | Dan Harris | [forum reply](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/690084) |
| 61st | Nikitas Rafael Nikitas | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/single-model-simple-decision-61st-place-silver) |
| 100th | Tingkai Kung | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/100th-place-ensemble-prediction-naive-allocation) |
| 163rd | Less submissions | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/163th-place-solution-sharpe-ratio-2-16) |
| 225th | Shih Hua Chou | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/225th-bronze-1st-try-simple-single-lgbm-and-vola) |
| 364th | Qamar math | [code](https://github.com/Qamar-usman-ai/hull-tactical-asset-allocation-lgbm) |
| 366th | Albert Wang | [code](https://github.com/datahubber/hull-tactical-market-timing) |
| 435th | GEB | [discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/664108) |
| 479th | Cpleasance | [code](https://github.com/Cpleasance/hull-tactical-market-prediction) · [retrospective](https://corypleasance.com/posts/hull-tactical-market-prediction/) |
| 1,808th | James Day | [forum reply](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663022) |
| 2,071st | Andrey Chankin | [discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043) |
| 2,318th | ss8191 (with Blair Cheng) | [code](https://github.com/blair-cheng/hull-tactical-market-prediction) |
| 2,379th | Denis Serbin | [code](https://github.com/DenisSerbin/Hull-Tactical-Market-Prediction) |
| 2,859th | Chirag | [discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/610375) |

**Descriptions without a matched rank**

- [Shwet's project discussion](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/617704)
- [Fred Blum's psychology-based approach](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/702403)
- [DJHoulihan's transformer](https://github.com/DJHoulihan/Hull_Market_Prediction)
- [aydiny's LightGBM ensemble](https://github.com/aydiny/hull-tactical-market-prediction)
- [ytake828's k-optimal strategy](https://github.com/ytake828/k-optimal-strategy)
- [BolinYan38's regime retrieval](https://github.com/BolinYan38/Hull-Tactical)

**Related posts on this blog**

- [How market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Market CV and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up)
- [Reverse-engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data)
- [Metric-shaped losses](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses)
- [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase)
- [Jane Street real-time forecasting](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions)
- [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
