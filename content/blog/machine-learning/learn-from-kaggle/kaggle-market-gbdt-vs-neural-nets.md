---
title: "Boosted trees or neural nets? What each one won in Kaggle's market competitions"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Across twelve market contests from 2017 to 2026, 54 top-ten solutions left enough evidence to say what kind of model they were. This post counts them, explains with toys and published ablations why trees or networks won where they did, and ends with a rule for which one to build first."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "gradient-boosting", "neural-networks", "lightgbm", "catboost", "transformers", "ensembling", "quantitative-finance"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** Gradient-boosted decision trees (GBDT) and neural networks both win market competitions, but they win different ones. In the twelve contests from 2017 on, I can classify **54 documented top-ten solutions: 21 used trees, 18 used networks, 9 blended both and 6 used neither**. Among the nine contests of the full sixteen whose winning method is known, **five winners blended both families, and none used a network alone**. Trees did best where rows were few, irregular, or already turned into good features. Networks took over where the data was a full grid of time and instruments, where there were many related targets, and where fresh answers arrived every day. Two contests also show a trap: **the ranking of models changed once they were allowed to keep learning**. On hyd's private scores in Optiver's closing auction, CatBoost beat the networks when frozen and lost to them after one retrain. **The lesson:** first decide what the model must see and how often it must learn. The family mostly follows from that.

Here is every top-ten solution I could classify, contest by contest.

![Dots for 54 documented top-ten solutions across twelve contests, coloured by trees, networks, both or neither](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-1.webp)

Two columns stand out. JPX is almost all green, with no network anywhere. Jane Street's 2024 contest is all blue. Same website, same kind of data, opposite answers. This post is about why.

If the contests are new to you, [how the market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) explains the rules, and each contest has its own post, linked as we go.

## What the scoreboard can and cannot tell you

A blank in that chart means nobody published, not that nobody tried. Winners are often silent, so the count describes what was *written down*. I also had to sort some mixed cases. "Trees" includes entries that added a linear model. "Neither" means a linear regression, a hand-made rule or a constant. HAO, 9th in Jane Street 2024, counts as a network because he said trees stopped helping his blend, although he kept the network itself private.

The four contests before 2017 are left out of the chart. Their documented leaders used [random forests, boosted trees, linear models and simple rules](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016). The people who tried autoencoders and recurrent networks set them aside.

Now narrow it to winners. The method is public for nine of the sixteen:

| Contest | Winning model | Family |
| --- | --- | --- |
| [Algorithmic Trading](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016) (2011) | random forests | trees |
| [BattleFin](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016) (2013) | last price times a number picked by one split | a rule |
| [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) | autoencoder network plus XGBoost | both |
| [Optiver Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions) (2021) | LightGBM, MLP and 1D-CNN | both |
| [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions) (2021) | LightGBM, according to the host | trees |
| [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) (2022) | LightGBM plus TabNet | both |
| [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) (2022) | linear regression | neither |
| [Optiver Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) (2023) | CatBoost, GRU and Transformer | both |
| [DRW Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions) (2025) | MLP, with XGBoost in a smaller role | both |

For the other seven (Bond, Winton, both Two Sigma contests, Jane Street 2024, Mitsui and Hull) the winner has not said. In [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions) one member of the winning team mentioned [giving up on boosted trees early](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544). That hints at a network. It does not prove one.

One detail tempers the "no network alone" line. In Jane Street 2020, the winners' network scored 6,022.2 by itself, and second place scored 5,914.2. It would have won without its XGBoost partner.

So "networks have taken over" is wrong, and so is "trees are king on tables". The useful question is what separates the columns.

## A one-minute introduction to both

A **decision tree** asks yes-or-no questions about one column at a time: is the spread above 0.02? Is volume below its average? Each answer sends the row left or right, until it lands in a leaf holding a number. **Gradient boosting** adds up hundreds of small trees, each fitted to the errors left by the ones before. LightGBM, XGBoost and CatBoost are three popular versions.

A **neural network** multiplies all columns by weights, bends the result, and repeats. An **MLP** (multilayer perceptron) does just that to one row. A **GRU** reads rows in order and carries a memory forward. A **transformer** uses attention: each item looks at the others and decides which ones matter.

Three differences drive everything below:

1. **How they cut the space.** Trees make straight cuts along one column. Networks make smooth slanted ones.
2. **What they can take in.** Trees take a flat row. Networks take a row, a sequence, a whole market, or all of them.
3. **How they learn more.** Networks can take one more small step. Trees mostly have to be refitted.

## Three ways to look at one table

Market data usually has three axes: time, instrument and feature. A model's input shape decides which part it can use without help.

![One block of stocks by time drawn three times, with one cell, one row of time, and one column of stocks lit up](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-2.webp)

Optiver's closing auction gives the cleanest example, because the winner used all three views on the same 300 features. In [hyd's solution](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution):

- **CatBoost** saw one stock at one moment. Anything about the past or about other stocks had to be in the columns already.
- **The GRU** read one stock's auction in order, up to 55 time steps.
- **The Transformer** saw all 200 stocks at one moment.

On validation, with post-processing, CatBoost scored 5.8240, the GRU 5.8481 and the Transformer 5.8619. Lower is better, so the tree model won. Yet the two networks together scored 5.8220, and all three 5.8117.

**Why this matters.** Each network was worse alone and still useful, because it looked at the data from a direction the tree model could not. **Assessment:** this is a better way to choose models than asking which one is best. Ask which view is missing.

## What each family finds easy

Before looking at more contests, let us give both families the same weak signal in three different shapes. In each case the signal explains only about 4% of the outcome, which is generous for markets, and there are 30 columns.

- **Jagged rule.** Something happens only if column 0 is above 0.5 *and* column 1 is below 0.
- **Wide sum.** All 30 columns matter a little, equally.
- **Product.** Column 1 decides whether column 0 is good or bad news.

```python
import numpy as np, warnings
from sklearn.ensemble import HistGradientBoostingRegressor as GBM
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
warnings.filterwarnings("ignore")

def jagged(X):   # a rule: only one corner of two columns matters
    return ((X[:, 0] > 0.5) & (X[:, 1] < 0)).astype(float)
def smooth(X):   # a wide sum: every column whispers the same amount
    return X.sum(1)
def product(X):  # a sign flip: column 1 says how to read column 0
    return X[:, 0] * X[:, 1]

N, SEEDS = 40_000, 3
for name, f in [("jagged rule", jagged), ("wide sum", smooth), ("product", product)]:
    out = {k: [] for k in ("ridge", "trees", "net", "trees+net", "rho")}
    for s in range(SEEDS):
        rng = np.random.default_rng(s)
        X = rng.normal(size=(N, 30)); sig = f(X); sig = (sig - sig.mean()) / sig.std()
        y = 0.2 * sig + rng.normal(size=N)               # signal explains about 4%
        a, b = slice(0, N // 2), slice(N // 2, None)
        models = {"ridge": Ridge(10.0),
                  "trees": GBM(max_iter=150, learning_rate=0.05, max_leaf_nodes=16,
                               min_samples_leaf=200, random_state=s),
                  "net": MLPRegressor((64, 32), alpha=3.0, batch_size=512, max_iter=30,
                                      early_stopping=True, n_iter_no_change=4, random_state=s)}
        P = {k: m.fit(X[a], y[a]).predict(X[b]) for k, m in models.items()}
        z = lambda p: (p - p.mean()) / (p.std() + 1e-12)
        P["trees+net"] = z(P["trees"]) + z(P["net"])
        for k, p in P.items(): out[k].append(np.corrcoef(p, sig[b])[0, 1])
        out["rho"].append(np.corrcoef(P["trees"], P["net"])[0, 1])
    print(f"{name:<12}", "  ".join(f"{k} {np.mean(v):.2f}" for k, v in out.items()))
```

```console
jagged rule  ridge 0.56  trees 0.95  net 0.65  trees+net 0.87  rho 0.68
wide sum     ridge 0.98  trees 0.82  net 0.93  trees+net 0.91  rho 0.83
product      ridge -0.00  trees 0.37  net 0.84  trees+net 0.71  rho 0.44
```

The numbers are correlations with the hidden signal. A perfect model would score 1.

![Grouped bars for ridge, trees and a network on three signal shapes: trees win the jagged rule, ridge the wide sum, the network the product](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-3.webp)

**Trees win the jagged rule**, 0.95 against 0.65. The rule *is* two cuts, so a tree finds it exactly, while a network has to bend a smooth surface into a corner.

**Plain linear regression wins the wide sum.** Trees come last at 0.82. They can use only a few columns in each tree, and the signal is spread over 30.

**The network wins the product**, 0.84 against 0.37. A tree needs a good first cut, and here neither column shows any effect on its own. The next picture shows a related weakness.

![The same slanted boundary approximated by a green staircase of cuts on the left and one straight blue line on the right](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-4.webp)

When the truth depends on "A minus B" or "A plus B", a tree climbs it in steps, and every step costs data. With plenty of signal that is fine. With 4% or less, it runs out.

### The teams that did the arithmetic for their trees

The good news is that this weakness is cheap to fix: compute the difference yourself.

- **GABA, 3rd in G-Research**, [subtracted the average of all 14 coins](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/gaba-3rd-place-solution) from each coin's own return. In the synthetic test in our G-Research post, that one column lifted a booster from 0.0345 to 0.0381, even though the coin and the average were already there.
- **Michael Poluektov, 7th in Optiver Volatility**, [replaced six time buckets with a mean, a slope and a leftover error](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/michael-poluektov-7th-place-main-ideas). He reported a gain of about 0.001. A tree would need many cuts to discover "rising".
- **Davide Stenner, 2nd in Ubiquant**, [added statistics computed across each row's 300 columns](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg). That is the wide sum from the toy, handed over ready-made. He gave no ablation.
- **Tony271YnoT, 1st in DRW**, [built sums, ratios and products of two and three columns](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st), then ranked them with a tree model.

**Assessment.** Feature engineering for trees is not decoration. It repairs a known blind spot. It also has a price: every invented column is another chance to find something by luck, so candidates need a test on several periods. And notice who won the wide sum. A linear model is worth ten lines of code in any market blend. [Second place in Two Sigma's 2017 contest](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/25/two-sigma-financial-modeling-challenge-winners-interview-2nd-place-nima-shahbazi-chahhou-mohamed/) was two tree models and two ridge regressions.

## Where trees won, and why

### Small, noisy or irregular data

**What.** Trees or linear models dominated the documented top ten in Two Sigma 2017, G-Research and JPX.

**Why.** Look at what those contests had in common.

*[Two Sigma 2017](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions)* allowed 60 minutes on two CPU cores, and the best score explained 0.146% of the variance. No documented team in the top 20 used a network. The one plain network I found was [reported at -0.0024](https://github.com/anlthms/fmc-2017), worse than predicting zero.

*JPX* asked for a ranking of 2,000 Japanese stocks. Fifth place [tried TabNet and dense networks](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/5th) and dropped them because LightGBM did better. Its prize-winning model used trees only two levels deep. Be careful with this evidence, though: the JPX ranking was close to a lottery, as [its own post](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) shows, so it tells us what people *chose* more than what worked.

*Optiver Volatility* had 429,000 rows but only 3,830 distinct time windows. Stocks in the same window move together, so the true number of independent examples is much closer to the second figure. Yirun Zhang, who won Jane Street 2020 with a network, reported that fancy tabular networks did not pay here.

**Assessment.** Count independent moments, not rows. A thousand stocks observed at one instant is nearer to one example than to a thousand. When that count is a few thousand, a strongly limited booster is the safe first model. Limits matter: DRW's 4th place let each XGBoost tree see [about 6.6% of the rows](https://www.kaggle.com/code/chiragmc/drw-crypto-market-prediction-chiragmc), and Two Sigma's 15th used only 16 rounds.

### When the edge is in the features

**What.** In Optiver Volatility, nyanp worked out the hidden order of the shuffled windows and averaged features over similar windows. In the winner's [own late tests](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors), one LightGBM went from 0.22492 to 0.19699 on the percentage error used for scoring. That is 1,358th place to first.

Now compare the choice of model family, with those features in place:

| Model | Private error (lower is better) |
| --- | --- |
| 1 LightGBM | 0.19699 |
| 5 LightGBM | 0.19675 |
| 3 CNN | 0.19644 |
| 3 MLP | 0.19772 |
| All together | 0.19545 |

The features were worth 0.02793. The whole ensemble was worth 0.00154 over a single LightGBM. That is 18 times less.

**Why.** Once the right information sits in a column, any decent learner can read it. Gunes Evitan [fed raw second-by-second sequences](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/stonks-no-feature-engineering-nn-only-solution) to a CNN and a GRU, with no features at all, and reached 0.2270 in cross-validation. That is in the same region as the LightGBM *without* neighbour features. Different families, same missing information, similar score.

**Assessment.** This is the strongest evidence in the series that information beats architecture. If you are stuck, changing the model family is rarely the way out. Trees are the better tool during this phase, because they train fast, need no scaling, and tell you quickly whether a new column helps. The story of how the order was recovered is in [reverse engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data).

### Agreement between validation and reality

Ubiquant's winner, K I Y, [chose LightGBM for a reason that is easy to miss](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy): its cross-validation agreed best with the leaderboard. The team also built MLPs that *improved* the public score of the blend, and left them out because their validation was unstable.

In Optiver Close, the team that sat 5th on the public board [dropped an MLP for the same reason](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462743), even though it helped their blend.

**Assessment.** A model you can measure is worth more than a slightly better one you cannot. This is an honest advantage of trees, and it shrinks once you average enough network copies, as we will see.

## Seeing the market: give it or learn it

Many market targets are relative. The question is not "will this stock rise?" but "will it beat the others?" A model that sees one row at a time has no idea what the others are doing. There are two ways to tell it.

**Give it.** Compute the average of each feature over all instruments at that moment, and add it as a column. K I Y did this for 100 features in Ubiquant. A single LightGBM went from 0.141 to 0.154 in cross-validation and from 0.141 to 0.149 on the public board.

**Learn it.** Feed all instruments to the network together and let them exchange information. hyd, 3rd in Ubiquant, [used a transformer over up to 3,500 investments at once](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/hyd-3rd-place-solution-5-seeds-ensemble-transforme). Adding the averages as columns did *not* help that model. It had them already.

A small experiment shows that these are the same thing. Fifty stocks trade each day. The market has a hidden mood, visible only as the average of column 0. When the mood is positive, column 1 is good news. When it is negative, column 1 is bad news.

```python
import numpy as np, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor as GBM

DAYS, STOCKS, F = 1500, 50, 5
def make(seed):
    rng = np.random.default_rng(seed)
    mood = rng.normal(size=(DAYS, 1, 1))                  # the market's state today
    X = rng.normal(size=(DAYS, STOCKS, F)); X[:, :, :1] += 0.7 * mood
    y = 0.2 * X[:, :, 1] * np.sign(mood[:, :, 0]) + rng.normal(size=(DAYS, STOCKS))
    return X.astype("f4"), y.astype("f4")

class Net(nn.Module):
    def __init__(self, market):
        super().__init__()
        self.market = market
        self.inp = nn.Linear(F, 32)
        self.out = nn.Sequential(nn.ReLU(), nn.Linear(64 if market else 32, 32),
                                 nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):                                 # x: days, stocks, features
        h = self.inp(x)
        if self.market:                                   # each stock also sees the room
            h = torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], -1)
        return self.out(h)[..., 0]

def score(p, y):                                          # correlation per day, averaged
    p, y = p - p.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    return float(np.mean((p * y).sum(1) / np.sqrt((p**2).sum(1) * (y**2).sum(1) + 1e-12)))

res = {}
for seed in range(5):
    X, y = make(seed); a, b = slice(0, 1000), slice(1000, None)
    M = np.concatenate([X, np.repeat(X.mean(1, keepdims=True), STOCKS, 1)], -1)
    for name, Z in [("trees, own row", X), ("trees, row + day means", M)]:
        g = GBM(max_iter=150, learning_rate=0.05, min_samples_leaf=200, random_state=0)
        g.fit(Z[a].reshape(-1, Z.shape[-1]), y[a].ravel())
        res.setdefault(name, []).append(score(g.predict(Z[b].reshape(-1, Z.shape[-1])).reshape(-1, STOCKS), y[b]))
    for name, mk in [("net, own row", False), ("net, pools the day", True)]:
        torch.manual_seed(seed); net = Net(mk)
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
        tx, ty = torch.tensor(X[a]), torch.tensor(y[a])
        for _ in range(15):
            for i in torch.randperm(1000).split(20):      # a batch is 20 whole days
                opt.zero_grad(); ((net(tx[i]) - ty[i])**2).mean().backward(); opt.step()
        res.setdefault(name, []).append(score(net(torch.tensor(X[b])).detach().numpy(), y[b]))
for k, v in res.items(): print(f"{k:<24} {np.mean(v):.3f}")
```

```console
trees, own row           0.070
trees, row + day means   0.158
net, own row             0.078
net, pools the day       0.160
```

![Two pairs of bars: trees rise from 0.070 to 0.158 with day averages, and the network rises from 0.078 to 0.160 when it pools the day](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-5.webp)

The gap between the families is 0.002 once both can see the day. The gap between seeing and not seeing is about 0.085. The only change to the network is one line that averages over the stocks. Attention does the same job with learned weights.

**Who learned it.** Patrick Yam did so twice: 7th in G-Research with [attention along time and then across coins](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/patrick-yam-7th-place-solution), and 2nd in Jane Street 2024. Daniel FG, 6th in Optiver Close, [scored 5.4285 with about 36 inputs](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486040) and no trees, against 300 features for the winner.

**Assessment.** Learned pooling can stand in for a lot of feature work, but it asks for tidy data: every instrument, at every time step, in a full grid. Its advantage grows when a simple average is the wrong summary. HAO measured this in Jane Street 2024. [Fixed averages took his public score from 0.0090 to 0.0096, and learned modules took it on to 0.0106](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701). Start with averages, because they work for both families. Move to attention when the averages have paid off.

**When it fails.** DRW had one asset, so there was no cross-section to look at. In Optiver Volatility the shuffled windows hid the time axis. A grid model needs a grid.

## How trees lost Jane Street 2024

This contest is the clearest win for networks, and several teams documented the change while it happened. The score is R², the share of movement explained. Everybody's was tiny.

The best diary comes from [AttentionIsAllWeNeed, who finished 14th](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701). One of its headings is "The Dark Days of GBDT".

![Ascending bars: three tree stages from 0.0045 to 0.0058, a first small network at 0.0064, a final network at 0.0096, and a dashed ceiling for trees at 0.008](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-7.webp)

They began with LightGBM at about 0.0045 because they believed boosted trees were the best tool for tables. Adding ridge and more models gave 0.0049. Refitting LightGBM every five days gave about 0.0058. Then a plain three-layer MLP scored about 0.0064 by their estimate, and network improvements ended at 0.0096.

HAO, 9th, invested more in trees than anyone else who wrote about it, and [put their limit at 0.008](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/553561) on the public board. A network without updates could reach about 0.009. Trees helped his blend early on. After the network passed 0.01, they "didn't bring much benefit any more". Another competitor reached 0.0079 with an online LightGBM and also found that it added nothing to the network.

Why here and not in G-Research or JPX? I see four reasons, and they stack up.

1. **A full grid.** Up to 39 instruments and, in later data, 968 steps a day. Both the time view and the market view were there to learn.
2. **A lot of data.** Tens of millions of rows. The networks had enough to learn their own features.
3. **Many related targets.** Nine responders were available and only one was scored.
4. **Daily answers.** Yesterday's truth arrived every day, for six months, with one minute per call to use it.

Reasons 3 and 4 deserve their own sections. One warning first. The contest did not reward *any* network. The 18th-place finisher [tried iTransformer, PatchTST and convolutional networks](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556548) and got weeks of negative scores. A famous design is not a substitute for one that matches the data.

### Many targets, one body

**What.** A network can predict many outputs from one shared body. Standard boosting usually fits one model per target.

**Why it helps.** Related targets are extra lessons about the same inputs. The shared layers must find something useful to all of them, which makes it harder to memorise the noise in one.

![A dense grid of 424 separate small boosters beside a single network that narrows from 677 inputs to 28 units and widens to 424 outputs](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-9.webp)

**Who used it.** Mitsui's 7th place, Tatru, [submitted both designs](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/tatru-in-mitsui-and-co-commodity-prediction). XGBoost fitted 424 separate models. The network predicted all 424 targets through a layer of just 28 units. XGBoost was better in local validation. The network was better live and earned the 0.506. In Jane Street 2020, both [the winners](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s) and [Martin BB, 3rd](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-), predicted several horizons at once. In 2024, Yam trained on all nine responders, and 8th place [invented two more targets](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) for about +0.001.

**Assessment.** The effect is real but modest where it was measured. In Mitsui it is also tangled up with luck, since the narrow network may have drifted toward each target's average, and [constant forecasts did well there](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions). Trees have a partial answer: CatBoost's multi-output loss, used by [Mitsui's 37th place](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/andnov-37th-place-solution-for-MITSUI-CO-commodity) with just 100 trees.

## The frozen test picks the wrong winner

Here is the finding I would most like you to remember. hyd published private scores for each model with no retraining, one retrain and five retrains. Lower is better.

| Model | Frozen | One retrain | Five retrains | Total gain |
| --- | --- | --- | --- | --- |
| CatBoost | 5.4523 | 5.4291 | 5.4165 | 0.0358 |
| GRU + Transformer | 5.4550 | 5.4252 | 5.4109 | 0.0441 |

![Two falling lines that cross: CatBoost starts lower without retraining, and the network pair ends lower after five retrains](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-6.webp)

Compare the models frozen and you pick CatBoost, by 0.0027. Let both learn and the networks win, by 0.0039 after one retrain and 0.0056 after five.

Evgeniia Grigoreva, 8th in Jane Street 2024, saw the same reversal in another contest. Without updates, a plain MLP beat her GRU. With daily updates, the GRU won. Her own numbers show how much was at stake: on a test 200 days after training, the frozen GRU scored 0.0011 and the updated one 0.0136.

**Why would it flip?** Neither author explains it, so this is my reading. A flexible model fits the training period more closely, including habits of that period that will not last. When the market moves on, it has more to unlearn. Give it fresh data and the same flexibility becomes useful again.

**Why networks update more easily.** One gradient step nudges every weight a little. It took Yam three small steps a day, for 17 models. A boosted model is a chain in which each tree corrects the ones before, so there is no gentle nudge. The options are:

- **Refit everything.** Safe but slow. hyd, 9th and 10th in Optiver Close all did this, from twice in total to every ten days.
- **Adjust the leaves or add trees.** Fast, with mixed results. The winning team's Ethan tried it with CatBoost in Jane Street and saw no benefit.
- **Split one fit over several calls.** HAO's trick for the one-minute limit: train 300 of 1,500 trees, save the predictions, and continue from them on the next call. He also trained on about half the rows without losing accuracy.

**Assessment.** If the contest or the desk gives you fresh labels, test the *updated* versions against each other. A frozen comparison answers a question you will never face. The cost is real, though: an update loop is one more thing that can break. Optiver's 30th place [had one that crashed](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462650) and shipped static trees instead. The methods are compared in [online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase).

## Nets need cleaner inputs and more copies

Two practical costs explain many reports of "networks did not work for me".

**Cost one: units.** A tree only asks whether a value is above a threshold, so stretching a column changes nothing. A network multiplies the value, so an extreme number hits it at full force. Market data is full of extreme numbers.

**Cost two: luck.** Networks start from random weights. With a weak signal, different starts lead to visibly different models.

The next test measures both. The same information is stored in ten columns with wild, long-tailed units. I trained 15 copies of each model, changing only the random seed.

```python
import numpy as np, warnings
from sklearn.ensemble import HistGradientBoostingRegressor as GBM
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

rng = np.random.default_rng(0)
N = 40_000
Z = rng.normal(size=(N, 10))
y = 0.08 * np.tanh(Z).sum(1) + rng.normal(size=N)
X = np.sign(Z) * (np.exp(2.5 * np.abs(Z)) - 1)            # same information, wild units
a, b = slice(0, 20_000), slice(20_000, None)
corr = lambda p: np.corrcoef(p, y[b])[0, 1]
net = lambda s: MLPRegressor((64, 32), alpha=1.0, batch_size=512, max_iter=30,
                             early_stopping=True, n_iter_no_change=4, random_state=s)
gbm = lambda s: GBM(max_iter=120, learning_rate=0.05, min_samples_leaf=200,
                    max_features=0.5, random_state=s)
for label, make in [("trees, raw columns", gbm),
                    ("net, standardised", lambda s: make_pipeline(StandardScaler(), net(s))),
                    ("net, quantile-mapped", lambda s: make_pipeline(
                        QuantileTransformer(output_distribution="normal", random_state=0), net(s)))]:
    P = [make(s).fit(X[a], y[a]).predict(X[b]) for s in range(15)]
    c = [corr(p) for p in P]
    print(f"{label:<22} mean {np.mean(c):.4f}  worst {min(c):.4f}  best {max(c):.4f}"
          f"  average of 15 {corr(np.mean(P, 0)):.4f}")
print(f"{'ceiling':<22} {corr(np.tanh(Z[b]).sum(1)):.4f}")
```

```console
trees, raw columns     mean 0.1280  worst 0.1235  best 0.1325  average of 15 0.1329
net, standardised      mean 0.0459  worst 0.0129  best 0.0622  average of 15 0.0575
net, quantile-mapped   mean 0.1298  worst 0.1201  best 0.1356  average of 15 0.1370
ceiling                0.1473
```

![Range bars of 15 seeds per model: the standardised network is low and wide, the quantile-mapped network matches the trees, and its average is best](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-8.webp)

Read it in three steps. With ordinary standardising, the network looks hopeless: 0.0459 against 0.1280 for the trees. Map each column to a bell curve by rank, and it reaches 0.1298. Nothing about the network changed. Then average the 15 copies. The trees gain 0.0049 and the network 0.0072, which puts the network clearly in front. Judged on its worst single seed, it would have lost.

**Who fixed the units.** Ricardo Colomer, 5th in Ubiquant, [applied a quantile transform and no other feature work](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/ricopue-5th-place-solution-single-nn-model) before four dense layers. Optiver Close's 89th place [ranked features inside each timestamp](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486038). Yam's G-Research model scaled each coin by its own last 90 minutes. This is not universal: Jane Street 2024's 11th place [tried several transforms and found plain standardising just as good](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556686). Check which kind of columns you were given.

**Who averaged copies.** Martin BB ran 15 seeds, Yam 17, hyd 5 in Ubiquant, and Ubiquant's 8th place [30 networks against 10 LightGBMs](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution). That three-to-one ratio says something about which family its authors found noisier. nyanp trained 10 seeds and kept the best 5.

Trees have cheap randomness of their own. `extra_trees=True`, which picks split points at random, was used by Ubiquant's 7th place, G-Research's 3rd and the 5th-place public post in Optiver Close.

**Assessment.** Before you reject a network, map the inputs and average at least five seeds. That is an afternoon of work, and in the toy it reverses the conclusion. Before you accept one, check that the gain is larger than the spread between seeds.

## Why blends win

Five of the nine known winners mixed the families. The reason fits in one formula. Take two forecasts scaled to the same size. The better one has correlation $c$ with the truth and the other has $kc$. If the forecasts correlate with *each other* at $\rho$, their plain average scores

$$
c \cdot \frac{1+k}{\sqrt{2+2\rho}}
$$

Say the better model scores 0.100, the partner 0.090, and they agree at $\rho = 0.6$. The blend scores $0.190 / \sqrt{3.2} = 0.106$. That is 6% better than the best model, with no new data.

![Two curves of blend score against forecast correlation: equal partners always help, a partner 70% as good hurts once the correlation passes about 0.45](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-10.webp)

The second curve is the warning. A partner only 70% as good hurts an equal blend once $\rho$ passes 0.445. The first toy shows this happening: on all three signals the equal blend of trees and network was *worse* than the best single model. For the product it was 0.71 against 0.84, and the formula gives the same 0.71 from the two scores and $\rho = 0.44$.

You can lower the partner's weight instead of using a plain average. The best possible weight is above zero only if $\rho \lt k$: the partner must be better, in relative terms, than its similarity to your main model.

Here is what teams measured:

| Contest and team | Best part alone | With both families | Change |
| --- | --- | --- | --- |
| Jane Street 2020, 1st (higher is better) | network 6,022.2 | 6,476.6 | +7.5% |
| Optiver Volatility, 1st (lower) | 3 CNN 0.19644 | 0.19545 | -0.5% |
| Optiver Close, 1st (lower) | GRU + Transformer 5.4109 | 5.4030 | -0.15% |
| Jane Street 2024, 85th (public, higher) | TabM 0.0075 | 0.0083 | +11% |

The units differ, so do not rank the rows. The sign is what matters. Tom Forbes, 13th in G-Research, explains the mechanism best: [adding a network to LightGBM gave about 0.005](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f), while CatBoost and XGBoost gave nothing, because their forecasts were too similar to LightGBM's.

**When it fails.** In [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions), 2nd place found that blending an XGBoost trained on news made its network worse every time. In DRW, 4th place left its MLP out as too weak. In Ubiquant, hyd kept only the transformer, because everything else scored lower. And HAO's trees stopped helping once his network had pulled ahead.

**Assessment.** Blend across families, not within one. Three boosters are nearly one model. But measure two numbers before you do it: the ratio of scores and the correlation between forecasts. If the partner fails the $\rho \lt k$ test, leave it out.

## Hybrids: networks that borrow from trees

Some teams did not choose at all.

**TabNet** is a network that picks a few features at each step through a learned mask, a bit like a tree choosing splits. It is half of Ubiquant's winning blend and appears in several Optiver Volatility entries. It was also dropped by nyanp and by Jane Street 2020's 39th place for being too slow, and by JPX's 5th for losing to LightGBM. *Assessment:* its best result came as a partner for LightGBM, where being different matters more than being best.

**TabM** is an MLP that acts like 16 slightly different copies sharing most of their weights. It gives you seed averaging at close to the price of one model. In Jane Street 2024 it was the best single model for [58th](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) (0.0077 frozen, 0.0083 updated) and [85th](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556558) (0.0075, against 0.0070 for LightGBM). *Assessment:* if your data is one flat row per example, this is the network I would try first. It still sees only one row, so the top ten needed more.

**Trees choose, networks learn.** DRW's winner used XGBoost importance scores to cut 780 columns to about 30, then trained a small MLP. Optiver Close's 89th gave a transformer LightGBM's top 200 features. *Assessment:* a sensible division of labour. Trees are quick and tolerant judges of messy columns, and small networks suffer from useless ones. Do the choosing inside each training fold, or the choice itself leaks the future.

**Networks as feature makers.** DRW's winner added eight autoencoder outputs. DRW's 12th [tried a supervised autoencoder and listed it as a failure](https://github.com/justpqa/drw-crypto-market-prediction). *Assessment:* one yes and one no in the same contest. Treat it as a late experiment.

## The technique matrix

![Matrix of twelve teams by eight techniques, with filled cells where the team reported the technique](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-12.webp)

Empty means "not reported". Two patterns stand out. The three teams that learned *live* also read the data along time and across stocks. And no team filled every row. hyd's Optiver Close entry comes closest.

## What did not work

| Attempt | Where | Result |
| --- | --- | --- |
| Tuning trees harder instead of changing the setup | Jane Street 2024, HAO | stuck below about 0.008 |
| One model per stock | Optiver Volatility | too little data for each |
| Famous forecasting networks (iTransformer, PatchTST) | Jane Street 2024, 18th | negative scores |
| Bigger transformers, extra CNN or MLP | Optiver Close, 1st | no gain |
| The 2020 autoencoder recipe, reused | Ubiquant, 2nd | no gain |
| Network trained on squared error alone | DRW, 1st | poor correlation, while XGBoost was fine |
| GRU tuned to the practice board | Two Sigma News, 210th | 0.395, against 0.519 for a mixed blend |
| Network with extra interaction columns | DRW, 12th | best validation (0.187), unstable, rejected |
| XGBoost next to LightGBM for variety | G-Research 13th, JPX 2nd | nothing new |

The squared-error row has a fix, covered in [training on the score](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses). Networks accept any smooth loss over any group of rows. Trees want one slope per row, which rules out most losses built on correlation or Sharpe. That freedom is another quiet advantage for networks when the metric is unusual.

Size was not a lever either. In Jane Street 2024, 6th place used 21 transformers of about 570,000 parameters each. Tenth place used one with 200 million. They finished 0.0004 apart.

## Which one to build first

![Map with two axes, whether the data is a full grid and whether fresh labels arrive live, with seven contests placed on it](/imgs/blogs/kaggle-market-gbdt-vs-neural-nets-11.webp)

Two questions place most problems on the map. Is the data a full grid of time and instruments? Do fresh answers arrive while the model is live?

**Always start with trees.** Not because they will win, but because they are the fastest way to learn what the data contains. Add a ridge regression beside them. Then:

1. **Grid and fresh labels.** Move to a network early. Use a GRU along time, an average or attention across instruments, all related targets as outputs, one small update a day, and as many seeds as the clock allows.
2. **Grid, no labels.** Give your trees market averages. Then build one cross-instrument network and blend it. Validate with a real gap, because neither model will be able to adapt.
3. **No grid, no labels.** Work on features. Add a small, well-scaled network as a blend partner at the end.
4. **No grid, fresh labels.** Trees refitted on a schedule. No contest here is a clean example, so this one is my extrapolation.

Then check the choice honestly:

- Compare models *after* updates if they will be updated.
- Repeat each network at least five times and compare averages.
- Add a second family only if $\rho \lt k$.
- Drop any model whose validation you do not trust, even if the public board likes it. [Validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up) covers how to build that trust.

And keep [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions) in mind. With one asset and about 130 scored days, boosted trees appeared at rank 7 and at rank 479, and the best documented entry used no machine learning. Some problems are too small for this question to matter. There, [the step from forecast to position](/blog/machine-learning/learn-from-kaggle/kaggle-market-from-forecast-to-position) counts for more.

## What carries over to a real desk

**The information argument carries over fully.** Better inputs beat a better family on a desk too, and there you can buy new data, which Kaggle never allows.

**The update argument gets stronger.** Kaggle's live phases lasted three to six months. A real model runs until somebody turns it off. The ability to learn gently matters more, and so does the monitoring to notice when learning goes wrong.

**The size of the blend does not carry over.** Seventeen networks for a gain in the third digit make sense when only the score counts. A desk pays for every model in latency, upkeep and time spent explaining losses.

**Trading costs are missing from all of this.** None of these comparisons says which family trades less. A network with a memory may give smoother forecasts, or a tree may flip its answer when a value crosses a threshold. Measure turnover yourself, because no writeup I read reports it by family.

**Explaining the model counts.** One Ubiquant competitor who works at an investment firm [called networks a "tough sell"](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320290) in finance. Trees are not truly transparent, but it is easier to show why a prediction changed.

The short version: trees tell you what is in the data, networks use its shape, and the two together usually beat either. The [playbook](/blog/machine-learning/learn-from-kaggle/kaggle-market-prediction-playbook) puts this in order with everything else in the series.

## References

Ranks are final private ranks unless the text says otherwise. Scores are the authors' own, and the toy results were computed for this post.

**Top-team writeups**

| Competition, rank | Team | Writeup |
| --- | --- | --- |
| Two Sigma 2017, 2nd | NimaShahbazi & mchahhou | [interview](https://web.archive.org/web/2017/http://blog.kaggle.com/2017/05/25/two-sigma-financial-modeling-challenge-winners-interview-2nd-place-nima-shahbazi-chahhou-mohamed/) |
| Jane Street 2020, 1st | Cats Trading | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s) |
| Jane Street 2020, 3rd | Martin BB | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) |
| Optiver Volatility, 1st | nyanp | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/nyanp-1st-place-solution-nearest-neighbors) |
| Optiver Volatility, 7th | Michael Poluektov | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/michael-poluektov-7th-place-main-ideas) |
| Optiver Volatility, networks only | Gunes Evitan | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/stonks-no-feature-engineering-nn-only-solution) |
| G-Research, 3rd | GABA (sugghi) | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/gaba-3rd-place-solution) |
| G-Research, 7th | Patrick Yam | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/patrick-yam-7th-place-solution) |
| G-Research, 13th | Tom Forbes | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f) |
| Ubiquant, 1st | K I Y | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy) |
| Ubiquant, 2nd | Davide Stenner | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg) |
| Ubiquant, 3rd | hyd | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/hyd-3rd-place-solution-5-seeds-ensemble-transforme) |
| Ubiquant, 5th | ricopue | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/ricopue-5th-place-solution-single-nn-model) |
| Ubiquant, 8th | kaggle doer | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/kaggle-doer-8th-place-solution) |
| JPX, 5th | JonnydosSantos | [host repo](https://github.com/J-Quants/JPXTokyoStockExchangePrediction/tree/main/winner-models/5th) |
| Optiver Close, 1st | hyd | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) |
| Optiver Close, 5th (public-board post) | likely Yusef's team | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462743) |
| Optiver Close, 6th | Daniel FG | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486040) |
| Optiver Close, 30th | crash report | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/462650) |
| Optiver Close, 89th | tonic | [discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486038) |
| Jane Street 2024, 8th | Evgeniia Grigoreva | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) |
| Jane Street 2024, 9th | HAO LI | [online CatBoost](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556544) |
| Jane Street 2024, 11th | Victor Shlepov | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556686) |
| Jane Street 2024, 14th | AttentionIsAllWeNeed | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556701) |
| Jane Street 2024, 18th | shiyili | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556548) |
| Jane Street 2024, 58th | Lecheng Yan and team | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) |
| Jane Street 2024, 85th | NTTDATA | [discussion](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/556558) |
| DRW, 1st | Tony271YnoT | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st) |
| DRW, 4th | Chirag Mc | [notebook](https://www.kaggle.com/code/chiragmc/drw-crypto-market-prediction-chiragmc) |
| DRW, 12th | reboot is all you need | [code](https://github.com/justpqa/drw-crypto-market-prediction) |
| Mitsui, 7th | Tatru | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/tatru-in-mitsui-and-co-commodity-prediction) |
| Mitsui, 37th | AndNov | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/andnov-37th-place-solution-for-MITSUI-CO-commodity) |

**Notebooks and threads**

- [CatBoost against LightGBM, Jane Street 2024](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/discussion/553561)
- [XGBoost, TabNet and LightGBM, Ubiquant](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/320290)
- [Neural network attempt, Two Sigma 2017](https://github.com/anlthms/fmc-2017)

**Related posts on this blog**

- [How the market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Early market competitions](/blog/machine-learning/learn-from-kaggle/kaggle-early-market-competitions-2011-2016)
- [Two Sigma Financial Modeling](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-financial-modeling-solutions)
- [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions)
- [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Optiver Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions)
- [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [DRW Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions)
- [Mitsui Commodity](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions)
- [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions)
- [Validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up)
- [Reverse engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data)
- [Training on the score](/blog/machine-learning/learn-from-kaggle/kaggle-market-metric-shaped-losses)
- [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase)
- [From forecast to position](/blog/machine-learning/learn-from-kaggle/kaggle-market-from-forecast-to-position)
- [The market-prediction playbook](/blog/machine-learning/learn-from-kaggle/kaggle-market-prediction-playbook)

