---
title: "Train on the score: Pearson, rank, Sharpe and utility losses in Kaggle's market competitions"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Market competitions rarely score you on squared error, yet most models train on it. This post works through the replacement losses that teams actually used, from L1 and weighted squares to Pearson, rank, Sharpe and utility surrogates, with the maths, runnable toys, a reading of the public code, and an honest account of how little was ever ablated."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "custom-loss", "pearson-correlation", "sharpe-ratio", "learning-to-rank", "quantitative-finance", "neural-networks"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 30
---

> **TL;DR.** A loss is what your model is trained to reduce. A metric is what you are paid for. In market competitions the two often disagree: the score is a correlation, a rank correlation, a Sharpe ratio or a trading utility, and the default loss is squared error. Teams closed the gap in five ways: L1 and weighted squares, R² per batch, Pearson, list ranking, and Sharpe or utility losses. The best-placed examples are DRW's winner (0.6 MSE + 0.4 Pearson), Ubiquant's third place (Pearson alone) and Two Sigma News' second place (a Sharpe ratio). **Almost nobody published an ablation**, so this post adds small experiments of its own. Three things came out of them. **The batch matters as much as the formula:** in my toy, a Sharpe loss fed whole days earned a yearly Sharpe of 2.98, and the same loss fed random rows earned 1.92. **Units decide whether a penalty exists:** two popular public losses contain a term that is hundreds of times too quiet to matter. **And blends are cheap insurance:** MSE plus Pearson scored as well as pure Pearson and kept the forecast on a usable scale.

Suppose five stocks return +2%, +1%, 0%, −1% and −2% tomorrow. You have three forecasts to choose from. The first has the order exactly right but is far too timid. The second has the right size but swaps two pairs. The third has the order right and is three points too high on everything.

![Three forecasts for five stocks: squared error picks the one with the muddled order, correlation picks the two with the right order](/imgs/blogs/kaggle-market-metric-shaped-losses-1.webp)

Squared error likes the second forecast best, at 0.80 against 1.62 and 9.00. Pearson correlation gives the first and third a perfect 1.00 and the second only 0.80. If the competition scores correlation and you train on squared error, you are asking your model to prefer the wrong forecast.

That is the whole subject in one picture. The rest is about how teams fixed it, what the fix costs, and when it quietly does nothing. If you are new to these contests, start with [how the market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work).

## Three questions to ask any metric

A **surrogate loss** is a stand-in: something smooth enough to train on that rises and falls with the score you care about. Before writing one, ask three things.

**What does the metric ignore?** Pearson ignores the size and the level of your forecast. Spearman, which is Pearson applied to ranks, also ignores the spacing. A Sharpe ratio ignores overall bet size. Whatever the metric ignores, a mismatched loss will spend effort on.

**Over which group is it computed?** Ubiquant computes a correlation inside each time step and averages them. DRW computes one correlation over the whole test set. Two Sigma News adds up all bets in a day, then measures how those daily totals vary. The formula is only half of the metric. The grouping is the other half.

**Can a gradient get through it?** Neural networks learn by following slopes. Ranks have no slope: nudge a forecast slightly and the order does not change, so the score does not move, until it suddenly jumps. A yes-or-no trading decision has the same problem.

| Competition | Metric | What it ignores | Group | Smooth? |
| --- | --- | --- | --- | --- |
| Winton, BattleFin, Optiver Close | mean absolute error (MAE) | nothing | each row | nearly |
| Optiver Realized Volatility | percentage error (RMSPE) | nothing, but calm rows dominate | each row | yes |
| Jane Street 2024 | weighted zero-mean R² | nothing | whole test set | yes |
| G-Research, DRW | Pearson, weighted in G-Research | level and size | whole test set | yes |
| Ubiquant | Pearson | level and size | each time step | yes |
| Mitsui | average daily rank correlation over its deviation | level, size, spacing | each day, then all days | no |
| Two Sigma News | average daily profit over its deviation | size of the book | each day, then all days | yes |
| Jane Street 2020 | capped Sharpe times profit | nothing | each day, then all days | no, trades are 0 or 1 |
| Hull | Sharpe with penalties | very little | all days | yes, with kinks |

## Level one: the right average

### L1 for absolute error

**What.** If the score is MAE, train on absolute error, also called L1.

**Why it works.** Every loss has a favourite summary of an uncertain outcome. Give a model five equally likely outcomes: −3, −1, −1, 0 and +10. Squared error wants the mean, which is +1. Absolute error wants the median, which is −1.

![Five outcomes on a line with the mean at plus one and the median at minus one, and the cost of each guess under absolute and squared error](/imgs/blogs/kaggle-market-metric-shaped-losses-2.webp)

Score those guesses by MAE. The median costs 2.8, a plain zero costs 3.0, and the mean costs 3.6. Read that again: a model that learned the mean perfectly loses to a model that always says nothing. Under squared error the order flips, with the mean at 21.2 and the median at 25.2.

**Who used it.** Winton is the clean test. Marios Michailidis (KazAnova, 49th) fitted the same linear regression twice. Trained for absolute error, it was a real entry. Trained for squared error, it scored [worse than predicting zero](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584). JacobJ gave [the same warning](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5582) at BattleFin. By [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions) it was routine: [ninth place](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/adam-9th-place-solution) simply set the XGBoost objective to MAE.

**Assessment.** This is the best-supported result in the post, because the same author ran both versions on the same data. It is one argument in any boosting library. It matters most when returns are skewed or fat-tailed. When the distribution is symmetric, mean and median agree and L1 is mostly a way to calm outliers.

### Weighted squares for percentage error

**What.** Optiver's volatility contest scored root mean square *percentage* error. A percentage error squared is an ordinary squared error divided by the true value squared:

$$
\left(\frac{y-\hat y}{y}\right)^2 = \frac{1}{y^2}\,(y-\hat y)^2
$$

So nobody needed a custom loss. Train plain squared error, give each row the weight ${1/y^2}$, and you are training on the metric. This was [noted on the forum](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/271920) and most teams did it.

**Why it works.** Take one window with true volatility 0.001 and another with 0.004. The first gets 16 times the weight. A miss of 0.0002 on it is a 20% error, and on the second it is 5%. The weight encodes that directly.

**A variation.** The team that finished [32nd on the public board](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/guardian-deity-public-32nd-place-solution-lb-0-195) let the network output a logarithm. It scored `exp(y_pred - 6)` against the truth with the same percentage loss. The output can then never be negative, and an ordinary step on the network's scale is a sensible *percentage* step in volatility. The 6 only centres the output, since $e^{-6}$ is about 0.0025, a typical value.

**Assessment.** Always check for this trick first. If your metric is a squared error in disguise, a sample weight gives you the exact metric in trees and networks alike, with none of the instability that comes later in this post. The [full Optiver story](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions) shows where the real gains came from, and the loss was the easy part.

### Build the metric's blind spot into the model

Sometimes the metric's structure belongs in the network. In the Close auction the target was a stock's move relative to an index. The winner, hyd, ended his transformer with one line that subtracts the average across the 200 stocks: `out = out - out.mean(1, keepdim=True)`. He called it [a small trick that is helpful](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution).

**Assessment.** The loss stays as plain as before, and the model simply cannot make a class of mistake. When a constraint is known and exact, or nearly so, this is cleaner than a penalty. It needs a model that sees the whole group at once.

## Level two: R² as the loss

**What.** Jane Street's 2024 contest scored a weighted R² measured against zero:

$$
R^2 = 1 - \frac{\sum_i w_i\,(y_i-\hat y_i)^2}{\sum_i w_i\,y_i^2}
$$

Zero means "no better than predicting nothing". Eighth place scored 0.010434, so this is a game played in the second decimal.

Over the whole data set the denominator is a constant, so R² and weighted MSE are the same loss. Then why did so many teams bother? Because networks train on batches, and **the denominator changes from batch to batch**.

**Why it can help.** Take two batches with equal weights. In the calm one, returns have a mean square of 1. In the wild one, 9. Under MSE, the loss starts near 1 on the calm batch and near 9 on the wild one, so a 1% improvement on the wild batch is worth nine times as much. Divide each by its own mean square and both start at 1. A 1% improvement now counts the same in either. It is a volatility adjustment that costs nothing.

**Who used it.**

- **Patrick Yam, 2nd**, trained on negative R² for all nine responders. Each was scaled by its own size and then given a hand-set weight, as shown in his [talk](https://www.youtube.com/watch?v=lfzzPZZyzjE).
- **Evgeniia Grigoreva, 8th**, [summed the metric](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) over responders. Her [code](https://github.com/evgeniavolkova/kagglejanestreet/blob/HEAD/janestreet/metrics.py) computes exactly the ratio above, and adds five of them: four helper horizons plus the final target. For daily updates she used the target's term alone.
- **Lecheng Yan and team, 58th**, are the only ones who [compared losses](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train). They tried Huber, log-cosh, MAE, MSE and R². MSE reached a higher peak in validation. R² was steadier across epochs, so they chose it.

**Assessment.** The 58th-place remark is worth more than it looks. With a signal this weak, picking the best epoch is itself a gamble, so a loss that behaves the same from epoch to epoch is worth a slightly lower peak. The adjustment only helps if a batch is one regime. A batch mixed from many days has nearly the same denominator every time, and R² turns back into MSE. Several top teams in this contest fed [one whole day as one batch](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions), where the difference is real.

## Level three: Pearson as the loss

### Why squared error struggles with a weak signal

Say your features can explain the target with a correlation of 0.12, which is a good number in this field. Scale the target to a variance of 1. A forecast with that correlation and with size $k$ has

$$
\text{MSE}(k) = 1 - 2\rho k + k^2, \qquad \text{lowest at } k=\rho, \text{ where MSE} = 1-\rho^2
$$

With $\rho = 0.12$ the best possible value is ${1 - 0.0144 = 0.9856}$.

![MSE against forecast size for a signal with correlation 0.12: the curve dips from 1.000 to only 0.9856, while Pearson is flat](/imgs/blogs/kaggle-market-metric-shaped-losses-3.webp)

Finding *everything there is to find* improves the loss by 1.4%. Being twice the ideal size wipes out all of it. From the network's point of view the lesson is loud and clear: make small predictions. The lesson about which stock beats which is a whisper. Pearson turns this around, since every forecast on that curve scores the same 0.12 and only the shape can improve it.

### The loss and its gradient

Centre the forecast and the outcome, so that $\tilde p = p - \bar p$ and $\tilde y = y - \bar y$. The loss is the negative correlation:

$$
L = -\rho = -\frac{\tilde p \cdot \tilde y}{\lVert \tilde p\rVert\,\lVert \tilde y\rVert},
\qquad
\frac{\partial \rho}{\partial p_i} = \frac{1}{\lVert \tilde p\rVert}\left(\frac{\tilde y_i}{\lVert \tilde y\rVert} - \rho\,\frac{\tilde p_i}{\lVert \tilde p\rVert}\right)
$$

Three practical facts sit in that gradient.

1. **It never corrects the size.** The pull on the forecasts is always at right angles to the forecasts themselves. The scale of your output is whatever training happens to leave behind.
2. **It explodes when forecasts are nearly constant.** The factor ${1/\lVert\tilde p\rVert}$ blows up. Add a small number such as ${10^{-8}}$ to the denominator, and avoid half precision for this step.
3. **It needs company.** One row has no correlation. A batch of ten rows has a very noisy one. The loss is only as good as the group it is computed on.

### Which group?

This is where many copies of the loss go wrong. Look at two days of three stocks each.

![Two days of three stocks: pooled correlation is plus 0.83 while the correlation inside each day is minus 1](/imgs/blogs/kaggle-market-metric-shaped-losses-4.webp)

On day A the forecasts are 1, 2, 3 and the outcomes 5, 4, 3. On day B they are −3, −2, −1 and −3, −4, −5. Pool all six and the correlation is +0.83. Inside each day it is −1. This model knows which *day* is good and is exactly wrong about which *stock* is good. Under DRW's pooled metric that is a fine model. Under Ubiquant's per-step metric it is the worst possible one.

I tested this on made-up data. There are 100 stocks a day. The stock-level signal is weak, the market-level one is strong, and some days are far wilder than others. The score is the average per-day Pearson, as at Ubiquant.

```python
# Same small network, same data, four losses. Score = mean of the per-day Pearson.
import numpy as np, torch
def make(days, n, rng):
    vol = np.exp(rng.normal(0, 0.8, (days, 1)))            # calm days and wild days
    m   = rng.standard_normal((days, 1))                   # a clue about the whole market
    z   = rng.standard_normal((days, n, 3))                # clues about each stock
    alpha = 0.05 * (z[..., 0] + z[..., 1] * np.sign(z[..., 2]))   # what the score rewards
    y = vol * (alpha + 0.5 * m + rng.standard_normal((days, 1)) + rng.standard_normal((days, n)))
    x = np.concatenate([z, np.repeat(m[:, None], n, 1)], -1)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def pearson(p, y, dim):
    p, y = p - p.mean(dim, keepdim=True), y - y.mean(dim, keepdim=True)
    return (p * y).sum(dim) / (p.norm(dim=dim) * y.norm(dim=dim) + 1e-8)

mse      = lambda p, y: ((p - y) ** 2).mean()
pooled   = lambda p, y: -pearson(p.reshape(1, -1), y.reshape(1, -1), 1).mean()
per_day  = lambda p, y: -pearson(p, y, 1).mean()
blend    = lambda p, y: 0.6 * mse(p, y) + 0.4 * per_day(p, y)

rng = np.random.default_rng(0)
Xtr, Ytr = make(600, 100, rng); Xte, Yte = make(1500, 100, rng)
for name, loss in dict(mse=mse, pooled_pearson=pooled, per_day_pearson=per_day, blend=blend).items():
    s, size = [], []
    for seed in range(8):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.SiLU(), torch.nn.Linear(32, 32),
                                  torch.nn.SiLU(), torch.nn.Linear(32, 1))
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for ep in range(15):
            for b in torch.randperm(600).split(10):        # a batch is 10 whole days
                opt.zero_grad(); loss(net(Xtr[b])[..., 0], Ytr[b]).backward(); opt.step()
        with torch.no_grad(): p = net(Xte)[..., 0]
        s.append(pearson(p, Yte, 1).mean().item()); size.append(p.std().item())
    print(f"{name:16s} per-day Pearson {np.mean(s):.4f} (sd {np.std(s):.4f})   output size {np.mean(size):.2f} (sd {np.std(size):.2f})")
best = 0.05 * (Xte[..., 0] + Xte[..., 1] * Xte[..., 2].sign())
print(f"true signal      per-day Pearson {pearson(best, Yte, 1).mean():.4f}   target size {Yte.std():.2f}")
```

```console
mse              per-day Pearson 0.0542 (sd 0.0021)   output size 0.61 (sd 0.01)
pooled_pearson   per-day Pearson 0.0566 (sd 0.0023)   output size 0.17 (sd 0.02)
per_day_pearson  per-day Pearson 0.0630 (sd 0.0003)   output size 0.10 (sd 0.01)
blend            per-day Pearson 0.0628 (sd 0.0007)   output size 0.61 (sd 0.01)
true signal      per-day Pearson 0.0702   target size 2.80
```

![Bar chart of per-day Pearson in the toy: MSE 0.0542, pooled Pearson 0.0566, blend 0.0628, per-day Pearson 0.0630, true signal 0.0702](/imgs/blogs/kaggle-market-metric-shaped-losses-5.webp)

Three readings. **Swapping MSE for Pearson over the wrong group barely helps**: 0.0542 to 0.0566 is within the noise of the seeds. **Fixing the group is the gain**, up to 0.0630 out of a possible 0.0702. **The blend gets the same score** and keeps an output size of 0.61, while pure Pearson drifts to an arbitrary 0.10. The spread across seeds also shrinks, from 0.0021 to 0.0003. I built this toy to contain the problem, with strong market moves and uneven volatility, so take the direction and ignore the size.

### Who trained on Pearson

**hyd, Ubiquant 3rd.** One word in the [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/hyd-3rd-place-solution-5-seeds-ensemble-transforme): "Optimize PCCLoss directly". It worked cleanly because of the model. Each training sample is a full time step of up to 3,500 investments, so the loss group and the metric group are the same thing. He gives no comparison with MSE. *Assessment:* the best-matched use in the record. In my view the choice of sample did as much as the formula, and [the Ubiquant post](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions) covers the rest of the design.

**Tony271YnoT, DRW 1st.** His MLP trained on [0.6 MSE plus 0.4 Pearson](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st). With MSE alone the network's correlation was poor, while XGBoost was fine on MSE, and he asked readers why. The curve above is my answer for the network half. For the tree half, boosting starts from a constant and adds small corrections, so it reaches a sensible size without having to find it. *Assessment:* this is the only winner in the series known to have trained on a correlation. The evidence for the loss is one sentence without numbers, and [his feature work](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions) was at least as distinctive.

**Lucas Morin's public notebook, and Tom Forbes, G-Research 13th.** The metric was a *weighted* Pearson, with bigger weights for bigger coins. [Lucas's notebook](https://www.kaggle.com/code/lucasmorin/online-fe-nn-loss-shap) writes it out for Keras. The core, lightly trimmed:

```python
def wcorr_loss(y_true, y_pred, w):          # from the public notebook, casts removed
    wmx = K.sum(tf.multiply(y_true, w)) / K.sum(w)
    wmy = K.sum(tf.multiply(y_pred, w)) / K.sum(w)
    xm, ym = y_true - wmx, y_pred - wmy
    covxy = K.sum(tf.multiply(tf.multiply(xm, w), ym)) / K.sum(w)
    covxx = K.sum(tf.multiply(tf.multiply(xm, w), xm)) / K.sum(w)
    covyy = K.sum(tf.multiply(tf.multiply(ym, w), ym)) / K.sum(w)
    r = covxy / K.sqrt(tf.multiply(covxx, covyy))
    return -K.maximum(K.minimum(r, 1.0), -1.0)
```

It trains on shuffled batches of 1,024 rows. Tom [built his network on it](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f) and said it "just worked really well for me out of the box". Blending it with LightGBM added about 0.005. *Assessment:* that 0.005 measures the value of a second, different model, not of the loss. Random batches are reasonable here, because [the metric](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions) also pools everything. There is one hazard in the code: the square root has no safety constant, so a batch with constant predictions divides by zero.

**A denoising autoencoder at Ubiquant.** One [thread](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/321694) reports MSE plus cosine similarity on the final head. Cosine similarity is Pearson without the centring step. If the mean of the forecasts is near zero the two are almost equal. If not, cosine still rewards getting the level right, which the metric ignores.

### Assessment of Pearson losses

Use one when the metric is a correlation, the model is a network and the signal is weak. Prefer the blend. It costs one line, protects against the exploding gradient, and leaves you with a forecast whose size means something. Tune the mixing weight only after checking units: with a target of size 0.01, an MSE term is around 0.0001 and a Pearson term around 0.1, so "0.6 and 0.4" would really mean "Pearson only". Standardise the target first.

If you did train on pure Pearson and need real units later, regress the outcomes on the out-of-fold forecasts and multiply by the single slope you get. That cannot change the correlation.

## Level four: losses for ranks

### Why it is awkward

[Mitsui](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions) ranked 424 targets every day, took the Spearman correlation, and divided its average by its deviation across days. Ranks have no gradient, so a stand-in is unavoidable. There are three families:

- **Use Pearson instead.** If the targets are first replaced by their daily ranks, Pearson against those ranks is Spearman with one side left smooth. This is the simplest option, and I would start here.
- **Soft ranks.** Replace "how many names are above me" with a sum of sigmoids, so ranks move gradually. [Fast versions](https://arxiv.org/abs/2002.08871) exist.
- **List losses.** Turn the forecasts into shares that add to one using softmax, do the same for the outcomes, and compare the two lists. This is the idea behind [ListNet](https://doi.org/10.1145/1273496.1273513).

### Who used one

**Lonnie, Mitsui 15th**, used [`0.2 * MSE + 0.8 * (1 - Spearman)`](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) in three networks, so that most of the weight sat on ranking and a little on magnitude. The writeup does not say how Spearman was made differentiable. It gives no comparison either.

**ZLF, Mitsui 5th**, used [MSE plus a ranking loss](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/zlf-solution-of-the-mitsui-commodity-predict) for an RNN and an MLP. It was adapted from a [public notebook by takeshimorimura](https://www.kaggle.com/code/takeshimorimura/mlp-baseline-cv), itself based on [one by hengck23](https://www.kaggle.com/code/hengck23/lb0-456-no-leak-no-lag-no-date-mlp-list-rank-loss). ZLF credits the averaging of two models first and the hybrid loss second.

**An unranked idea post** kept a rank loss and went further. Its ["rank adaptive optimizer"](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610904) raises the learning rate when the per-day correlation is improving and lowers it when it is falling, within 0.5 to 1.5 times. No score was reported.

### Reading the public list loss closely

The notebook's loss, for each date, is this:

```python
log_pp = F.log_softmax(p, dim=0)      # forecasts for one date
py     = F.softmax(y, dim=0)          # outcomes for the same date
l = -(py * log_pp).sum() / valid_k    # valid_k is up to 424
# total = 1.0 * mse + 1.0 * mean(l) + 0.1 * std(l)
```

It is grouped correctly, one date at a time. It even adds a small penalty on the deviation across dates, echoing the metric's denominator. But the outcomes go in as raw returns, and that changes everything.

![Softmax shares for five stocks: raw returns give a nearly flat 0.204 to 0.196, standardised returns give 0.636 down to 0.012](/imgs/blogs/kaggle-market-metric-shaped-losses-6.webp)

Softmax reacts to differences of size 1. Daily returns differ by 0.01 or so. For five stocks returning +2% to −2%, the shares run from 0.204 to 0.196. The loss is told that all five are practically tied.

You can work out what is left. For small inputs, softmax is nearly linear, so the gradient of this loss is the same as that of squared error on day-centred values, just quieter. With $K$ names and the extra division by $K$, squared error pulls about ${2K}$ times harder. For $K = 424$ that is 848. Here is the check.

```python
# How loud is a softmax rank loss next to MSE when targets are daily returns?
import torch, torch.nn.functional as F
torch.manual_seed(0)
K, B = 424, 256
def grads(scale):
    y = scale * torch.randn(B, K)
    p = (0.5 * scale * torch.randn(B, K)).requires_grad_()
    mse  = F.mse_loss(p, y)
    rank = (-(F.softmax(y, 1) * F.log_softmax(p, 1)).sum(1) / K).mean()   # divides by K, as in the notebook
    g = [torch.autograd.grad(l, p, retain_graph=True)[0] for l in (mse, rank)]
    top = F.softmax(y, 1).max(1).values.mean() * K
    return g[0].norm() / g[1].norm(), torch.corrcoef(torch.stack([(g[0]).flatten(), g[1].flatten()]))[0, 1], top
for name, s in (("raw returns, 1% a day", 0.01), ("standardised, size 1", 1.0), ("ranks scaled to size 3", 3.0)):
    r, c, top = grads(s)
    print(f"{name:24s} MSE pull / rank pull = {r:7.0f}   agreement {c:.3f}   best name gets {top:.2f}x an equal share")
```

```console
raw returns, 1% a day    MSE pull / rank pull =     849   agreement 0.999   best name gets 1.03x an equal share
standardised, size 1     MSE pull / rank pull =     671   agreement 0.789   best name gets 13.45x an equal share
ranks scaled to size 3   MSE pull / rank pull =     303   agreement 0.306   best name gets 147.38x an equal share
```

On raw returns the rank term points the same way as squared error (agreement 0.999) and is 849 times quieter. So once forecasts are on the scale of returns, the "MSE plus ranking" loss in that notebook is, to three decimals, just MSE. The caveat matters: early in training, when an untrained network outputs large numbers, the rank term does have an opinion. And ZLF *adapted* the loss, so this says nothing certain about the fifth-place version.

**The fix** is two changes. Standardise the targets within each day before the softmax. Drop the division by $K$, or raise the term's weight until its gradient is comparable to the MSE one.

There is a further catch in the last column. With wide inputs, the best name takes a large part of all the attention. List losses came from search, where the first result matters most. Spearman cares equally about the top, the middle and the bottom. A sharp softmax makes the loss *less* like the metric.

### Assessment of rank losses

The evidence is thin. Two good Mitsui finishers used one, neither ablated it, and one public recipe was nearly inert. On the other side, the second-place team at [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) found that LightGBM's ranker did not beat plain regression in cross-validation, on a task that was literally "rank the stocks". That fits the statistics: when returns are nearly noise, the true order of the middle 300 names is a coin toss, and there is little to learn from it. I would rank-transform the targets by day, train with a Pearson or squared loss, and only then try anything more elaborate.

## Level five: Sharpe as the loss

### From forecast to bet

Everything so far trains a forecast. A Sharpe loss trains a **position**: the output is how much to hold, profit is position times return, and the loss is the negative of average profit over its deviation.

$$
\pi_t = \sum_i w_{it}\, r_{it}, \qquad L = -\frac{\text{mean}(\pi)}{\text{std}(\pi) + \epsilon}
$$

**U Technology, Two Sigma News 2nd**, is the reference case. Their [public code](https://github.com/wonabru/kaggle-two-sigma-winner) replaces cross-entropy with this:

```python
def custom_objective(y_true, y_pred):
   x = y_true * (2 * y_pred - 1)
   return  100 -  (K.sum(x)/K.std(x))
```

`y_true` is the ten-day return and `2 * y_pred - 1` turns a 0-to-1 output into a bet between −1 and +1. The 100 has no effect on training. The gain is that the network learns *sizing*: a big bet on a wild stock raises the denominator, so it learns to bet less there. In the [Two Sigma News post](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions) I ran this loss against cross-entropy on synthetic data, and it scored 0.90 against 0.72 for exactly that reason. That experiment left one question open, and it is the important one.

### Deviation of what?

`K.std(x)` runs over the rows of a batch, and the rows are random stock-days. The competition measures something else: the deviation of *daily totals*.

![Two grids of the same sixteen trades: when losses clump on one day the daily ratio is 0.30, when they are spread out it is 1.00, and the per-trade ratio is 0.26 in both](/imgs/blogs/kaggle-market-metric-shaped-losses-7.webp)

Both grids hold ten winning and six losing trades. Trade by trade they are identical, with a ratio of 0.26. On the left, a whole day goes wrong at once, and the daily ratio is 0.30. On the right the losses are scattered and it is 1.00. A row-level loss cannot tell these apart. It is blind to the most common way that portfolios die, which is many bets that turn out to be one bet.

To measure the cost, I gave a network two clues per stock. One is private: a small edge with independent noise. The other is the stock's exposure to a shared shock that pays a little on average and swings a lot. Then I trained the same Sharpe loss twice, on 5,000 random rows per batch or on 50 whole days, which is also 5,000 rows.

```python
# The same Sharpe loss, fed random rows or whole days.
import numpy as np, torch
rng = np.random.default_rng(0)
def make(days, n=100):
    s = rng.standard_normal((days, n))                 # a private clue about each stock
    b = rng.standard_normal((days, n))                 # exposure to one shared shock
    f = 0.02 + 0.25 * rng.standard_normal((days, 1))   # the shock pays a little on average, and swings
    r = 0.02 * s + b * f + rng.standard_normal((days, n))
    return [torch.tensor(a, dtype=torch.float32) for a in (np.stack([s, b], -1), r)]
Xtr, Rtr = make(1500); Xte, Rte = make(5000)
def neg_sharpe(pnl): return -pnl.mean() / (pnl.std() + 1e-6)
def train(by_day, seed):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1), torch.nn.Tanh())
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for ep in range(12):
        if by_day:
            for d in torch.randperm(1500).split(50):       # 50 whole days, 5,000 rows
                pnl = (net(Xtr[d])[..., 0] * Rtr[d]).sum(1)      # one profit per day
                opt.zero_grad(); neg_sharpe(pnl).backward(); opt.step()
        else:
            X, R = Xtr.reshape(-1, 2), Rtr.reshape(-1)
            for i in torch.randperm(len(R)).split(5000):   # 5,000 random rows
                opt.zero_grad(); neg_sharpe(net(X[i])[:, 0] * R[i]).backward(); opt.step()
    with torch.no_grad(): w = net(Xte)[..., 0]
    day, row = (w * Rte).sum(1), (w * Rte).flatten()
    lean = np.polyfit(Xte[..., 1].flatten(), w.flatten(), 1)[0] / np.polyfit(Xte[..., 0].flatten(), w.flatten(), 1)[0]
    return [(row.mean() / row.std()).item(), (day.mean() / day.std()).item() * 252 ** .5, lean]
for name, by_day in (("random rows", False), ("whole days", True)):
    o = np.array([train(by_day, s) for s in range(5)]); m, sd = o.mean(0), o.std(0)
    print(f"{name:12s} per-row ratio {m[0]:.4f}   yearly Sharpe {m[1]:.2f} (sd {sd[1]:.2f})   shared-shock bet / private bet {m[2]:.2f}")
```

```console
random rows  per-row ratio 0.0218   yearly Sharpe 1.92 (sd 0.08)   shared-shock bet / private bet 0.88
whole days   per-row ratio 0.0199   yearly Sharpe 2.98 (sd 0.05)   shared-shock bet / private bet 0.15
```

![Toy results for a Sharpe loss fed random rows or whole days: random rows win per trade, whole days win on yearly Sharpe 2.98 against 1.92](/imgs/blogs/kaggle-market-metric-shaped-losses-8.webp)

The random-row network does precisely what it was asked. It wins on the per-row ratio, 0.0218 to 0.0199. To get there it bets almost as much on the shared shock as on the private edge, and its yearly Sharpe is a third lower. The whole-day network discovers that the shared bet is dangerous and cuts it to 0.15. Nobody told it about the shock. The right grouping did.

### Sharpe losses for trees

Vadim Nareyko, of the team that topped the Two Sigma News practice board, worked out the first and second derivatives of the daily Sharpe for LightGBM. It ["didn't help me for the model"](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77019), and the team used Sharpe only to decide when to stop training.

There is a structural reason to expect that. Boosting libraries ask for one slope and one curvature per row, and treat rows as independent. A Sharpe ratio ties every row in a day to every other, so the true curvature is a full table, and the per-row version throws most of it away. Curvature can also be negative, which these libraries handle badly. Pearson has the same trouble in a milder form.

For trees, then, take the practical route: a simple loss on a well-prepared target, and the real metric for early stopping. Second place at Ubiquant did this, with [RMSE for LightGBM and Pearson as the evaluation metric](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg).

### Assessment of Sharpe losses

It is the most seductive loss here and the easiest to overfit. Two facts argue for caution.

First, **it uses days as samples, not rows**. A thousand stocks over 500 days gives squared error half a million examples. A day-level Sharpe has 500. The standard error of a yearly Sharpe ratio is roughly one over the square root of the number of years, so two years of data pin it down to about ±0.7. A network with thousands of weights can easily find a "2" in there that does not exist.

Second, small batches bias it. The deviation of ten daily profits is a poor estimate, and the ratio rewards batches where it happened to be small. Use at least 50 days per batch, or carry running averages of the mean and the square.

U Technology lived within these limits: a tiny network, dropout, two years of data and very little tuning. They published no ablation, and a [six-month live window](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up) contains a lot of luck. I would still copy the loss, with whole days in each batch.

## Level six: utility losses

### Jane Street's utility, taken apart

In [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions) you chose to take or skip each trade. With $p_i$ the profit of day $i$, over $n$ days:

$$
t = \frac{\sum p_i}{\sqrt{\sum p_i^2}}\sqrt{\frac{250}{n}}, \qquad u = \min(\max(t,0),6)\cdot \sum p_i
$$

Take 250 days whose profits alternate between +4 and −2. The total is $P = 250$ and the sum of squares is $Q = 2500$. So $t = 250/50 = 5$ and $u = 5 \times 250 = 1250$.

Now ask how $u$ responds to slightly more profit on one day. Below the cap, $u$ is proportional to $P^2/\sqrt{Q}$, and its slope is

$$
\frac{\partial u}{\partial p_i} \;\propto\; 1 - \frac{P}{2Q}\,p_i
$$

A day's extra profit helps until that day earns ${2Q/P = 20}$. Beyond it, a bigger win *lowers* the score. For $t$ alone, which is close to a plain Sharpe, the same sum gives $Q/P = 10$.

![Value of one more unit of profit by the size of that day's profit: flat for plain profit, reaching zero at 20 for the utility and at 10 for a plain Sharpe](/imgs/blogs/kaggle-market-metric-shaped-losses-9.webp)

So the utility tolerates a winning day twice as large as Sharpe does before it objects. That confirms, in exact form, something [Paul Fornia (23rd)](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/paul-fornia-24th-place-solution-couple-more-tricks) argued in words: return appears twice in the formula, so risk is under-penalised. And above $t = 6$ the cap takes over, the score is six times profit, and the risk penalty vanishes completely.

### Who built it into the loss

**Martin BB, 3rd.** His networks trained on [cross-entropy with label smoothing of 0.1 mixed with a "utility-like" loss](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-). The formula was not published, nor was an ablation. Batches held 30,000 rows, so each probably covered many days. *Assessment:* the strongest result attached to a utility loss, and the least documented. The mix is the informative part. Cross-entropy gives every row a steady, bounded pull, and the utility term steers it.

**Fred Farrell, 1,174th.** His LSTM trained on profit minus a penalty on squared profit:

$$
L = -\sum_i p_i + \beta \sum_i p_i^2, \qquad p_i = resp_i \cdot action_i
$$

This is the textbook mean-variance trade-off, and he [credited it](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/fred-farrell-3217th-17th-place-simple-lstm-model-w) for a jump from 3,217th to 17th on an early rerun: perhaps it was "penalising 'risky' trades". The final board put him at 1,174th. His [notebook](https://www.kaggle.com/code/scottishkimchi/lstm-with-custom-loss) shows `beta = 0.1` and raw `resp` as the target. It is worth putting numbers into that.

A return of 0.02 contributes 0.02 of profit and ${0.1 \times 0.02^2 = 0.00004}$ of penalty. The penalty is one five-hundredth of the profit. Or solve for the best position on a trade with an expected edge of 0.0005 and a typical swing of 0.02:

$$
a^{*} = \frac{E[r]}{2\beta\,E[r^2]} = \frac{0.0005}{2 \times 0.1 \times 0.0004} = 6.25
$$

The output is capped at 1, so the answer is a full position.

![Best position against penalty strength: it stays at 1 until beta reaches 0.625, so the notebook's value of 0.1 changes nothing](/imgs/blogs/kaggle-market-metric-shaped-losses-10.webp)

Beta would have to pass 0.625 before this trade shrank at all. So the penalty was close to switched off, and what he really trained was plain profit. That is still a sensible loss. It is a yes-or-no classifier in which each row counts by the size of its return, much like [the first-place team's](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s) sample weights. But it was probably not risk control that moved him on the rerun board.

The general lesson: **beta has units of one over profit.** Matching the slopes above, the penalty that imitates the utility is $\beta = P/(4Q)$. For the 250-day example that is ${250/10000 = 0.025}$ per unit of daily profit. Change the units of profit by a factor of 100, and beta has to change by 100 too. His code comment also notes the grouping mismatch himself: the real utility punishes variance between days, and his loss punishes it trade by trade.

**Soft labels, a halfway house.** Fornia kept classification and replaced the 0-or-1 label with $\text{sigmoid}(a \cdot resp)$. A clear winner stays near 1, a clear loser near 0, and a return near zero gets about 0.5. He reported a gain in cross-validation. *Assessment:* the safest idea in this section. It feeds return size into a stable loss, and it works in any library.

**A regression warning.** [Dmitry Yudin (39th)](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) tried regression instead of classification. L1 did much better than MSE and both lost to classification. Putting the trade weight or its logarithm into the loss brought nothing.

### Hull: a differentiable metric that nobody trained on successfully

[Hull's score](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions) is a Sharpe ratio divided by two penalties: one for volatility above 1.2 times the market's, one for earning less than the market. You choose one number a day, a position from 0 to 2. It is almost smooth, so it looks ideal for direct training.

The public record says otherwise. One entrant, Vasiliy Tyutvinov, wrote that fitting the model to the Hull score through various modified losses ["only worsened my predictive ability"](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043). The author of that thread tried the cousin of the idea, optimising the ideal positions over the whole training set and using them as targets. Most came out near zero, and he moved on to a simple map: 0 for poor days and 2 for good ones. The best-placed writeup, [fourth](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te), used no learning at all.

**Assessment.** This is the sample-size problem at its worst. There is one asset, so a day is one example, and the loss reduces all of history to a single number. With hundreds of assets a day, a Sharpe loss has something to learn from. With one, forecast first and choose the position with a rule of two or three parameters.

## Who trained on what

![Matrix of eleven entries with their loss, learner, whether the loss used the metric's groups, and whether an ablation was published](/imgs/blogs/kaggle-market-metric-shaped-losses-11.webp)

Look at the last two columns. Only three of these eleven entries clearly computed the loss over the metric's own groups. None published a number comparing their loss with plain squared error. Two gave a verdict in words. So the claim "metric-shaped losses win market competitions" is not supported by this record. What it supports is weaker: several strong teams chose them, in networks far more than in trees, and usually as a blend.

The matrix also leaves out the other side. Second place at [G-Research](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution) used a single LightGBM with squared loss, on a correlation metric. Ubiquant's second place used RMSE and MSE. Both beat most people with fancier objectives.

## What did not work

| Attempt | Where | Result |
| --- | --- | --- |
| Squared error under MAE | Winton | worse than predicting zero |
| MSE alone in a network, for Pearson | DRW 1st | poor correlation, no figure given |
| MSE generalised to CVaR, which stresses the worst errors | DRW 1st | no cross-validation gain |
| Daily Sharpe derivatives in LightGBM | Two Sigma News, ReLU Systems | no help, kept for early stopping |
| Ranking objective in LightGBM | JPX 2nd | no gain over regression |
| Trade weight inside the loss | Jane Street 2020, 39th | no gain |
| Modified losses aimed at the full score | Hull, forum comment | worse forecasts |
| Huber, log-cosh and MAE losses | Jane Street 2024, 58th | behind MSE and R² |

There is a pattern. Failures cluster where the learner was a tree, where the number of independent days was small, or where the metric had several moving parts. Successes cluster where the metric had one clear blind spot and the network saw whole groups.

## A recipe

![Decision tree from the kind of metric to the loss to train on](/imgs/blogs/kaggle-market-metric-shaped-losses-12.webp)

1. **Look for a disguise.** Can a sample weight or a target transform turn the metric into a plain loss? If so, stop there.
2. **Remove what the metric ignores from the target.** For a per-day correlation, subtract the day's mean and divide by the day's deviation. Squared error on that target already behaves much like a per-day Pearson loss, and trees can use it.
3. **Batch by the metric's group.** Whole days, with dozens of days per batch for anything containing a deviation.
4. **Blend, and print the gradient sizes.** For each term, measure the norm of its gradient at the output. If one is a hundred times the other, you do not have a blend.
5. **Give every penalty a sanity check.** Put one typical example through it by hand, as we did with beta.
6. **Always select with the real metric**, whatever you train on, over [splits that respect time](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up).
7. **Run the ablation with several seeds.** In my toy, the seed spread under MSE was 0.0021 and the entire gain 0.0088. One run each could have misled us.

Step 4 is the one I would insist on. It takes a few lines, and running it on your own terms would have exposed both of the quiet terms in this post:

```python
import torch
p = torch.randn(256, 424, requires_grad=True); y = 0.01 * torch.randn(256, 424)
terms = {"mse": ((p - y) ** 2).mean(),
         "pearson": -torch.nn.functional.cosine_similarity(p - p.mean(1, True), y - y.mean(1, True), 1).mean()}
for k, v in terms.items(): print(k, torch.autograd.grad(v, p, retain_graph=True)[0].norm().item())
```

## What carries over to a real desk

**The method carries over; the metric does not.** Real objectives include trading costs, limits on position size and the effect of your own orders on the price. None of the losses above contains a cost term, and a Sharpe loss without one will happily trade its whole book every day. The natural extension is to subtract a cost for each change in position. That requires feeding the network consecutive days in order, because a trade is a difference between two days.

**Separating forecast from position is often better.** A desk usually wants to know *why* it holds something. A forecast can be inspected, combined with others and reused when risk limits change. A network that emits positions has all of it baked in. Competitions hide this cost, since nobody asks you to explain the entry.

**Smooth capped scores are a Kaggle artefact.** Jane Street's cap at 6 and Hull's quadratic penalty exist to stop gaming. Learn to read them, as above, then leave them behind.

When to reach for a metric-shaped loss: the metric is a correlation or a portfolio ratio, the learner is a network, each group holds many names, and you have hundreds of groups or more. When to skip it: the learner is a tree, the metric is a weighted error in disguise, or you have one asset and a few years of days. In those cases spend the time on [the target](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data) and on [updating the model as new data arrives](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase). In Jane Street 2024, Grigoreva measured daily updates at +0.008 in validation, which is far more than anyone here has claimed for a loss.

## References

Ranks are final private ranks unless the text says otherwise. Scores and quotes are the authors' own. Toy results, gradient ratios and the utility algebra were computed for this post.

**Competitions**

- [Jane Street Market Prediction](https://www.kaggle.com/competitions/jane-street-market-prediction)
- [Mitsui Commodity Prediction](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge)
- [Hull Tactical Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction)
- [Two Sigma News](https://www.kaggle.com/competitions/two-sigma-financial-news)

**Top-team writeups**

| Competition, rank | Team | Writeup |
| --- | --- | --- |
| JS 2020, 1st | Cats Trading | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s) |
| JS 2020, 3rd | Martin BB | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) |
| JS 2020, 23rd | Paul Fornia | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/paul-fornia-24th-place-solution-couple-more-tricks) |
| JS 2020, 39th | Dmitry Yudin | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) |
| JS 2020, 1,174th | Fred Farrell | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/fred-farrell-3217th-17th-place-simple-lstm-model-w) · [notebook](https://www.kaggle.com/code/scottishkimchi/lstm-with-custom-loss) |
| JS 2024, 2nd | Patrick Yam | [talk](https://www.youtube.com/watch?v=lfzzPZZyzjE) |
| JS 2024, 8th | Evgeniia Grigoreva | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution) · [loss code](https://github.com/evgeniavolkova/kagglejanestreet/blob/HEAD/janestreet/metrics.py) |
| JS 2024, 58th | Lecheng Yan and team | [writeup](https://www.kaggle.com/competitions/jane-street-real-time-market-data-forecasting/writeups/private-58th-tabm-autoencodermlp-with-online-train) |
| Two Sigma News, 2nd | U Technology | [code and documents](https://github.com/wonabru/kaggle-two-sigma-winner) |
| Two Sigma News, 379th | ReLU Systems | [Q&A thread](https://www.kaggle.com/competitions/two-sigma-financial-news/discussion/77019) |
| G-Research, 2nd | Nathaniel Maddux | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution) |
| G-Research, 13th | Tom Forbes | [writeup](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/tom-forbes-13th-place-final-1st-place-6-weeks-in-f) |
| Ubiquant, 2nd | Davide Stenner | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/davide-stenner-2nd-place-solution-robust-cv-and-lg) |
| Ubiquant, 3rd | hyd | [writeup](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/hyd-3rd-place-solution-5-seeds-ensemble-transforme) |
| Optiver Close, 1st | hyd | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/hyd-1st-place-solution) |
| Optiver Close, 9th | Adam | [writeup](https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/adam-9th-place-solution) |
| Optiver RV, public 32nd | Guardian Deity | [writeup](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/writeups/guardian-deity-public-32nd-place-solution-lb-0-195) |
| DRW, 1st | Tony271YnoT | [writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/drw-solution-1st) |
| Mitsui, 5th | ZLF | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/zlf-solution-of-the-mitsui-commodity-predict) |
| Mitsui, 15th | Lonnie | [writeup](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/writeups/mitsui-and-co-commodity-prediction-challenge-15th) |
| Hull, 4th | YannFb | [writeup](https://www.kaggle.com/competitions/hull-tactical-market-prediction/writeups/4th-place-technical-model-no-learning-short-te) |

**Notebooks and threads**

- [Weighted Pearson network, G-Research](https://www.kaggle.com/code/lucasmorin/online-fe-nn-loss-shap)
- [MLP with list rank loss, Mitsui](https://www.kaggle.com/code/takeshimorimura/mlp-baseline-cv)
- [Original list rank loss MLP, Mitsui](https://www.kaggle.com/code/hengck23/lb0-456-no-leak-no-lag-no-date-mlp-list-rank-loss)
- [Rank adaptive optimizer, Mitsui](https://www.kaggle.com/competitions/mitsui-commodity-prediction-challenge/discussion/610904)
- [Denoising autoencoder with cosine loss, Ubiquant](https://www.kaggle.com/competitions/ubiquant-market-prediction/discussion/321694)
- [Allocation targets and loss comments, Hull](https://www.kaggle.com/competitions/hull-tactical-market-prediction/discussion/663043)
- [RMSPE as a weighted squared error, Optiver](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/271920)
- [KazAnova on L1 against squared error, Winton](https://www.kaggle.com/competitions/the-winton-stock-market-challenge/discussion/18584)
- [Loss hint thread, BattleFin](https://www.kaggle.com/competitions/battlefin-s-big-data-combine-forecasting-challenge/discussion/5582)

**Papers**

- [Fast differentiable sorting and ranking (Blondel et al., 2020)](https://arxiv.org/abs/2002.08871)
- [Learning to rank, from pairwise to listwise (Cao et al., 2007)](https://doi.org/10.1145/1273496.1273513)

**Related posts on this blog**

- [How the market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Validation and the shake-up](/blog/machine-learning/learn-from-kaggle/kaggle-market-cv-and-the-shake-up)
- [Reverse engineering anonymised data](/blog/machine-learning/learn-from-kaggle/kaggle-market-reverse-engineering-anonymised-data)
- [Online learning in the live phase](/blog/machine-learning/learn-from-kaggle/kaggle-market-online-learning-in-the-live-phase)
- [Jane Street 2020](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-market-prediction-solutions)
- [Jane Street 2024](/blog/machine-learning/learn-from-kaggle/kaggle-jane-street-real-time-forecasting-solutions)
- [Two Sigma News](/blog/machine-learning/learn-from-kaggle/kaggle-two-sigma-news-stock-movements-solutions)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
- [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [G-Research Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-g-research-crypto-forecasting-solutions)
- [DRW Crypto](/blog/machine-learning/learn-from-kaggle/kaggle-drw-crypto-market-prediction-solutions)
- [Mitsui Commodity](/blog/machine-learning/learn-from-kaggle/kaggle-mitsui-commodity-prediction-solutions)
- [Hull Tactical](/blog/machine-learning/learn-from-kaggle/kaggle-hull-tactical-market-prediction-solutions)
