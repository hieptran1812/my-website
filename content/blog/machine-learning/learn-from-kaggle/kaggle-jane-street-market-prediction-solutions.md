---
title: "Kaggle Jane Street Market Prediction: deleting a leak won it, seeds decided the rest"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Every published solution writeup from Jane Street's 2020 to 2021 trading competition, read against the final live leaderboard: the leak-free supervised autoencoder that won, the 49-layer ensemble in third, density networks, weight triage, threshold games, and what a real desk should not copy."
tags: ["kaggle", "learn-from-kaggle", "competition", "market-prediction", "jane-street", "autoencoder", "data-leakage", "purged-cross-validation", "ensembling", "quantitative-trading"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 27
---

> **TL;DR.** Jane Street Market Prediction (November 2020 to August 2021) asked 4,245 teams to answer one yes or no question per row, "take this trade?", and then scored the answers on market data that did not exist yet when the models were frozen. The winners, Cats Trading, scored 6,476.6 with a blend of a supervised autoencoder MLP and XGBoost. The idea that carried it was a bug fix: a popular public notebook trained its autoencoder before the cross-validation split, and Yirun Zhang moved that training inside each fold. Their single neural net scored 6,022.2, which alone would still have won. Third place was 15 very deep MLPs with no feature engineering. Below the winners, the common thread is noise: the random seed moved scores so much that every strong writeup averaged it away. **The lesson:** when the signal is this faint, the edge is in not fooling yourself, then in averaging.

![Timeline of the competition: a training phase scored on historical rows, then six months of live data that decided the final ranks](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-1.webp)

The figure above is the whole structure of the contest. The top lane is what competitors could see and probe. The bottom lane is what paid: new market data arriving after the code was locked. Read every score in this post with that split in mind.

This post is part of a series on Kaggle's market competitions. The [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) explains the time-series API and forecasting phases; sibling deep-dives cover [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions), [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions), [JPX Tokyo](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions) and [Ubiquant](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions).

I found **10 solution writeups, all covered** below. Ranks and scores come from the final Kaggle leaderboard, which matters here because several authors wrote their posts mid-competition under a rank they did not keep.

## The game in plain words

Imagine a stream of trading opportunities arriving one at a time. For each one you see 130 numbers that describe it, with every name stripped off, and you must reply `action = 1` (take it) or `action = 0` (pass). You never see the price, the instrument or the side of the trade.

Each row carries two hidden or semi-hidden quantities:

- `resp`, the return the trade would have earned. Positive is good. You see it in training, never at test time.
- `weight`, how much that row counts. Rows with weight zero were included in the data "for completeness" and do not score.

The training file covers about 500 trading days. Besides `resp` it gives `resp_1` to `resp_4`, returns measured over other time horizons. They are not scored, but they turned out to be the most useful extra supervision in the whole contest. A `date` column numbers the days, `ts_id` orders the rows, and a separate `features.csv` gives anonymous tags for the features.

Submissions were code, not files. Your notebook received test rows through Jane Street's API one step at a time, so it could not look ahead, and it had a 5 hour runtime budget on about 1 million public rows. In the live phase the budget scaled with the number of new rows plus 10%. That makes inference speed a real constraint: any ensemble has to answer in time.

The host is a trading firm and the prize pool was USD 100,000, with USD 40,000 for first place.

## The metric, with a worked number

For each day $i$, add up the profit of the trades you took:

$$
p_i = \sum_j weight_{ij} \cdot resp_{ij} \cdot action_{ij}
$$

Then turn the series of daily profits into a t-like score, where $|i|$ is the number of days, clip it, and multiply by total profit:

$$
t = \frac{\sum p_i}{\sqrt{\sum p_i^2}} \cdot \sqrt{\frac{250}{|i|}}, \qquad u = \min(\max(t, 0), 6) \cdot \sum p_i
$$

Since $\sum p_i^2 / |i|$ is the mean square of daily profit, $t$ is just mean daily profit divided by its root mean square, times $\sqrt{250}$. That is an annualised Sharpe ratio (profit per unit of wobble). So the score is **Sharpe, capped to the range 0 to 6, times total profit**.

![Two policies over 100 days: the one that skips noisy trades earns less total profit and still scores higher utility](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-2.webp)

Look at the two panels. Policy A earns a mean of 1.0 a day with standard deviation 5 over 100 days. Then $\sum p = 100$ and $\sum p^2 = 100 \times (25 + 1) = 2600$, so $t = 3.10$ and $u = 310$. Policy B skips the noisiest trades: mean 0.9, standard deviation 3.5. Now $\sum p = 90$, $\sum p^2 = 1306$, $t = 3.94$ and $u = 354$. Ten percent less money, fourteen percent more score.

Three consequences follow, and they explain a lot of what competitors did later.

1. **Passing on a trade has value.** A marginal trade adds little to the numerator and a lot to the denominator.
2. **The cap saturates.** Once mean over root mean square reaches $6 / \sqrt{250} \approx 0.38$, more smoothness buys nothing and only total profit counts.
3. **Scores grow with the length of the test set.** $t$ does not depend on the number of days but $\sum p$ does. A score measured on two months is not comparable with one measured on six. When a writeup quotes a public score of 9,900 and a private score of 5,400, part of that gap is the ruler, not the model.

## Why it was hard: noise, leakage and a shake-up

Financial returns have a very low signal to noise ratio: the predictable part of a single trade's outcome is tiny next to the random part. Two things follow.

**The seed becomes a hyperparameter you cannot tune.** Train the same network twice with different random initial weights and you can get visibly different utility. Martin BB called the seed dependence "extreme". Any comparison between two ideas that uses one run of each is close to a coin flip.

**Validation is where the contest was fought.** The standard tool is time-series cross-validation: train on earlier days, validate on later ones. A **purged** version also leaves a gap of unused days between the two, so that features built from rolling windows cannot carry information across the boundary.

The public leaderboard, scored on historical rows, was widely overfit. One notebook author, Daniels, pulled a high-scoring public kernel and then [republished it](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/215709), saying the public score "means nothing to private". A thread titled [Over complication of approaches?](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/206497) argued the same from the other side: hand-written signal filters scoring 3,500 to 5,000 could not overfit, because almost nothing was fitted.

![Final private score by rank on a log axis, with the ten teams that published a writeup marked](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-3.webp)

The curve above is the final live leaderboard, 4,085 rows of it. Notice how steep it is at the very top and how flat after: rank 1 to rank 2 is 562 points, while rank 10 to rank 100 is 717. In total, 17 rows scored 5,000 or more, 543 scored 4,000 or more, and 339 finished on exactly zero. The labelled dots are the writeup authors, from first place down to 2,267th.

## Scorecard: all 10 writeups

| Final rank | Team or author | Score | Core idea | Writeup |
| --- | --- | --- | --- | --- |
| 1 | Cats Trading | 6,476.6 | Supervised autoencoder and MLP trained inside each fold, plus XGBoost | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s) |
| 3 | Martin BB | 5,865.2 | 15 seeds of a 49-layer MLP | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) |
| 10 | float | 5,230.8 | Regression with a multivariate density network | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/float-10th-place-solution-geometric-brownian-motio) |
| 15 | Andy and Andre | 5,060.1 | Journey post, no method detail | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/andy-andre-thanks-becoming-perhaps-one-of-the-youn) |
| 23 | Paul Fornia | 4,956.6 | Soft labels from `resp`, weight triage, two opposite thresholds | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/paul-fornia-24th-place-solution-couple-more-tricks) |
| 39 | Dmitry Yudin | 4,850.5 | Small MLP, rolling lags, weight-aware voting | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) |
| 44 | hedwig100 | 4,807.9 | NN, CNN and DenseNet blend with a denoising autoencoder | [post](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/227167) |
| 119 | Arun | 4,469.8 | Five XGBoost models, compiled with treelite | [post](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/237570) |
| 1,174 | Fred Farrell | 3,706.8 | Small LSTM with a variance-penalised profit loss | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/fred-farrell-3217th-17th-place-simple-lstm-model-w) |
| 2,267 | Erik (The Moomins) | 2,865.0 | LSTM over reconstructed per-stock sequences | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/the-moomins-my-perhaps-over-complicated-lstm-solut) |

Ranks 2 and 4 to 9 published nothing I could find. Their methods are unknown, and I do not guess at them.

![Matrix of which of the ten writeup teams reported using each technique](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-4.webp)

A filled cell means the author reported it; an empty cell means they did not mention it, which is weaker than "did not use it". The dense rows are the consensus: predict all five horizons, use a neural net, average many of them, validate in time order.

## Rank 1: Cats Trading, a leak fix that held for six months

The winning team was Colton Smith, Yirun Zhang, VECTOR, Mingjie Wang and yuanzhe zhou. The submission was a simple blend: Yirun's supervised autoencoder MLP and the teammates' XGBoost. Yirun published the [training notebook](https://www.kaggle.com/gogo827jz/jane-street-supervised-autoencoder-mlp?scriptVersionId=73762661), and Mingjie added a [companion post](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/229623) with a [Kaggle kernel](https://www.kaggle.com/xiaowangiiiii/current-1th-jane-street-ae-mlp-xgb), a [GitHub repository](https://github.com/MingjieWang0606/-Jane-Street-AE-MLP-xgb-TOP1) and a [Chinese write-up](https://zhuanlan.zhihu.com/p/355606168).

### The key idea: where the encoder is allowed to learn

An **autoencoder** is a network that squeezes its input into a shorter code and then tries to rebuild the input from that code. A **supervised** autoencoder also asks the code to predict the label, so the code keeps what matters for the task.

The public [bottleneck encoder notebook](https://www.kaggle.com/aimind/bottleneck-encoder-mlp-keras-tuner-8601c5) trained such an encoder once, on all the data, and only then started cross-validation. Yirun saw the problem. The encoder had already been shown the labels of every future validation row. Its code for those rows could carry a memory of the answer, which Yirun called "label-leakage features". The downstream model then learns to trust them, validation looks great, and live data, which the encoder has never seen, gets no such help.

![Two layouts on a day axis: an encoder fit before the split sees the validation labels, an encoder fit inside the fold does not](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-5.webp)

The fix is structural. Autoencoder and MLP become **one model, trained together, once per fold**, on that fold's training days only. Nothing the model uses at validation time has touched a validation label. The bars in the figure come from the toy below.

### A runnable toy: a supervised encoder can invent signal from noise

The script makes 40 features of pure noise and labels that are coin flips, so the only honest validation AUC is 0.5. (AUC is the chance that a random positive row gets a higher score than a random negative one.) It builds a small supervised encoder, joins its code to the raw features as the winners did, and fits a downstream classifier on training rows only. The single difference between the two runs is which rows the encoder saw.

```python
import numpy as np

def auc(y, s):
    r = s.argsort().argsort() + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def sig(z): return 1 / (1 + np.exp(-z))

def supervised_encoder(X, y, seed, k=48, steps=300, lr=0.5):
    """code = tanh(XW); heads: reconstruct X and predict y."""
    g = np.random.default_rng(seed); n, d = X.shape
    W = g.normal(0, 1 / d**0.5, (d, k)); D = g.normal(0, 0.1, (k, d)); v = np.zeros(k)
    for _ in range(steps):
        H = np.tanh(X @ W)
        E = (H @ D - X) / d              # reconstruction error
        r = sig(H @ v) - y               # label error
        gH = E @ D.T + np.outer(r, v)
        W -= lr * X.T @ (gH * (1 - H**2)) / n
        D -= lr * H.T @ E / n
        v -= lr * H.T @ r / n
    return lambda Z: np.tanh(Z @ W)

def logistic(A, y, steps=600, lr=0.1):
    A1 = np.c_[A, np.ones(len(A))]; w = np.zeros(A1.shape[1])
    for _ in range(steps):
        w -= lr * A1.T @ (sig(A1 @ w) - y) / len(y)
    return lambda Z: sig(np.c_[Z, np.ones(len(Z))] @ w)

res = {"before split (leaky)": [], "inside the fold": []}
for seed in range(5):
    g = np.random.default_rng(100 + seed)
    X = g.normal(size=(1500, 40))                  # 40 features, pure noise
    y = (g.random(1500) < 0.5).astype(float)       # labels independent of X
    tr, va = slice(0, 1000), slice(1000, 1500)
    for name, rows in (("before split (leaky)", slice(0, 1500)),
                       ("inside the fold", tr)):
        enc = supervised_encoder(X[rows], y[rows], seed)
        A = np.c_[X, enc(X)]                       # raw + code, as in 1st place
        clf = logistic(A[tr], y[tr])               # downstream model: train rows only
        res[name].append(auc(y[va], clf(A[va])))

for name, a in res.items():
    print(f"{name:22s} valid AUC {np.mean(a):.3f}  per seed " +
          " ".join(f"{x:.3f}" for x in a))
```

```console
before split (leaky)   valid AUC 0.823  per seed 0.865 0.771 0.781 0.859 0.837
inside the fold        valid AUC 0.496  per seed 0.506 0.474 0.482 0.518 0.501
```

An AUC of 0.82 out of nothing. The downstream classifier never saw a validation label; the encoder did, and passed it on through 48 numbers. The toy exaggerates the size of the effect on purpose, with few rows against many parameters. On millions of real rows the leak is far smaller, but so is the true signal, and a small fake gain is enough to steer every later decision wrong.

### The full model, one row at a time

![One row through the winning model: noisy input to an encoder, code concatenated with the raw features, then an MLP with five probability outputs](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-6.webp)

Follow one row from left to right. The components, as the writeup lists them:

- **Gaussian noise layer** before the encoder. Random jitter on the inputs acts as data augmentation: the network cannot memorise exact feature values.
- **Encoder plus concatenation.** The code is added to the 130 raw features, not substituted for them, so the MLP loses nothing if the code is weak.
- **Target information in the autoencoder.** A supervised head forces the code to be relevant and gives gradients a short route back into the encoder.
- **Swish** activations instead of ReLU, to avoid dead neurons, plus BatchNorm and Dropout in the MLP.
- **Five outputs.** Each `resp` horizon becomes a binary "was it positive" target, and inference averages the five probabilities.
- **Sample weight = mean of the absolute values of the five returns.** Big moves count more, so the model spends its capacity where being wrong is expensive. Rows that barely moved, whose sign is close to a coin flip, count less.
- **Early stopping on the MLP's cross-entropy only**, not the combined loss, so reconstruction quality cannot keep training alive after the thing you care about has peaked.
- **Hyperopt** for the hyperparameters. The writeup prints no layer widths; take those from the notebook.

Here is the shape of one fold as a sketch. It is my reconstruction of the description, not the team's code:

```python
# inside the fold loop: fit on this fold's training days only
x = Input(130)
h = GaussianNoise(sigma)(BatchNormalization()(x))
code = Dense(n_code, activation="swish")(h)

recon = Dense(130, name="recon")(code)                 # rebuild the input
ae_y = Dense(5, activation="sigmoid", name="ae")(code) # supervised head

z = Concatenate()([x, code])
for n_units in widths:
    z = Dropout(p)(BatchNormalization()(Dense(n_units, activation="swish")(z)))
y = Dense(5, activation="sigmoid", name="mlp")(z)
# train all heads jointly; early-stop on the "mlp" cross-entropy
```

### Validation, data choices and the ensemble

![Five-fold purged group time-series split with a 31-day gap, the first 85 days removed and only the last two folds' models kept](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-7.webp)

The split is **5-fold purged group time-series with a 31-day gap**: whole days stay together, training always precedes validation, and a month is thrown away between them. The fold boundaries in the figure are schematic. Around it:

- The **first 85 days were removed** because their feature variance looked different.
- Missing values were forward-filled.
- Each model was trained with **3 seeds**, and only the models from the **last two folds** were kept, since they had seen the most data.

The last choice is a sensible trade. Early folds train on a short history that is also the oldest. Dropping them loses some diversity and gains recency. The writeup does not report an ablation for it, nor for the 85-day cut.

XGBoost was run for 100 rounds, also over three seeds. The team's blend weights and the XGBoost features are not reported.

### What it bought, and why it beat second place

![Final private scores: the single AE-MLP, the blend with XGBoost, and the second and third placed teams](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-8.webp)

The neural net alone scores 6,022.2 on the final leaderboard, 108 points above second place. The blend scores 6,476.6, so XGBoost added 454.4 points, about 7.5%. That is a large return for a model with 100 trees, and the usual explanation is that trees and networks make different mistakes, so their average is steadier. The team did not report XGBoost alone, so I cannot separate "it was good" from "it was different".

Why did it beat rank 2? Nobody can say precisely, because all luck no skill (5,914.2) published nothing. What can be said is that the winners' validation numbers did not contain the encoder leak, so their later choices were steered by cleaner evidence.

Mingjie's post adds the team's own observations from the middle of the live phase:

- **Threshold.** Offline, trading only above a probability of **0.51 to 0.52** gave more utility than 0.5. One of the two final submissions used 0.51.
- **`resp_3` as the trade signal.** Submitting predictions for `resp_3` gave a model that was "both stable and highly profitable", more than using `resp` itself. They describe it as usually true, offline and online. This is their observation, machine translated by the author, and not independently tested.
- **Mean or mode** of the five horizon votes made little difference in most tests.
- **No feature engineering** in the final model. Some features improved offline scores and lowered online ones, so they kept only changes that helped in both.
- **Under-used weight-zero rows**, which they named as their main gap.

At that point the post reported public scores of 99xx and 97xx and private scores of 54xx and 52xx. The final 6,476.6 is higher than 54xx, which is consistent with a utility that grows as live days accumulate.

**Assessment.** The leak fix is the idea that transfers. It applies to any learned preprocessing: scalers, target encoders, embeddings, pretrained representations. The architecture itself is much more specific; a supervised autoencoder is a reasonable regulariser here, not a proven requirement, and the writeup has no comparison with the same MLP without it. The cost was modest, which matters: a small model that can be seeded several times beats a large one you can run once. The `resp_3` and 0.51 findings are the fragile part, because they were tuned on one regime and there is no reason a horizon preference should persist.

## Rank 3: Martin BB, fighting randomness with randomness

Martin BB (solo, 5,865.2) [started with complicated approaches and ended with](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) almost no feature engineering, no cross-validation, and an ensemble of 15 deep MLPs.

![A 49-layer stack with skip connections from the first block, repeated across 15 seeds into 75 votes](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-9.webp)

The drawing shows one network and then the vote. Block 0 has three dense layers of 100 units. Blocks 1 to 23 have two dense layers each. That is $3 + 23 \times 2 = 49$ layers. Skip connections run from block 0 to every later block, so each block sees the early representation directly and gradients have a short path. Every layer uses BatchNorm, dropout 0.35 and the Mish activation.

The rest of the recipe:

- **Input block:** BatchNorm plus a logarithmic feature extension, giving 130 standardised and 130 log features.
- **Missing values:** filled with the median conditioned on `feature_0`, which takes two values. Martin called this "actually my best idea throughout this competition".
- **Data:** first 85 days removed, weight-zero rows **kept**.
- **Targets:** five sigmoid outputs, one per horizon.
- **Loss:** a mix of binary cross-entropy with label smoothing 0.1 and a "utility-like" term whose formula is not given.
- **Training:** batch size 30,000, Adam at 0.001, 200 epochs.
- **Decision:** average all $15 \times 5 = 75$ outputs and trade above 0.5.
- **Speed:** models converted to TF-Lite interpreters. Without that, 15 networks this deep would not have met the time limit.

**Validation** was a single holdout: train on days 85 to 300, validate on days 350 to 500, with the 50 days between left out, and each experiment rerun up to 8 times. Martin tried grouped K-fold and was not happy with it. For the final epoch count he retrained and resubmitted, and says plainly that he used the public leaderboard for early stopping, arguing that 1 million rows made it legitimate.

**Assessment.** The rerun habit is the best thing in this writeup. Eight runs per idea turns a coin flip into a measurement, at the price of testing fewer ideas. The 15-seed ensemble attacks the same enemy at inference time. The conditional fill is cheap and clever if `feature_0` marks two different kinds of row, since one global median then suits neither. The depth is the part I would not copy without evidence: no shallow baseline is reported. Early stopping on the public board is the riskiest choice. It worked here, but it selects epochs on one historical window. Compared with rank 1, this is the same answer to noise (average everything) with a weaker answer to leakage.

## Rank 10: float, predicting a distribution instead of a sign

Neil Hazra, Amartya Ranganathan and Daniel Cheng (5,230.8) [did something no other writeup did](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/float-10th-place-solution-geometric-brownian-motio): regression. They posted while sitting second after an interim rerun and finished tenth.

**Step 1: a drift target.** They assumed prices follow a geometric Brownian motion, the textbook model where a price drifts at an average rate and jitters around it. By maximum likelihood on the four horizon returns (PyTorch, Adam, learning rate 0.001, 15,000 iterations) they fitted the time gaps, volatility and drift, following a public notebook on [time horizons and volatilities](https://www.kaggle.com/pcarta/jane-street-time-horizons-and-volatilities). The drift became an extra regression target, on the argument that it says more about an asset than any one noisy return.

**Step 2: a mixture density network.** That is a network that outputs the parameters of a probability distribution instead of one number. Theirs outputs a 6-dimensional Gaussian over `resp_1`, `resp_2`, `resp_3`, `resp`, `resp_4` and drift.

![The network outputs a six-value mean vector and a lower-triangular Cholesky factor, then trades when the average of the means is positive](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-10.webp)

A covariance matrix must be valid (positive definite), and a network's raw outputs need not be. So the model predicts a lower triangle $L$ with an exponential on the diagonal to keep it positive, and the covariance is $LL^{\top}$. The loss is the negative log likelihood of the six observed values. The writeup prints the core of it:

```python
cholesky_lower_triangular = torch.tril(
    self.cholesky_nondiag_sigmas_network(parameters)
        .view(-1, self.out_dim, self.out_dim), diagonal = -1)
cholesky_diag = torch.diag_embed(
    torch.exp(self.cholesky_diag_sigmas_network(parameters))
        .view(-1, self.out_dim))
cholesky_sigmas = cholesky_diag + cholesky_lower_triangular
```

The trunk is BatchNorm, four linear layers with SiLU and dropout 0.3, in double precision. Training was, in their words, "very very difficult", with NaNs from the matrix solves. A teammate used purged K-fold to select models and tried ensembling across folds. They also sampled paths from the fitted price process with Monte Carlo, but nothing beat the plain rule: **trade if the average of the predicted means is positive**.

**Assessment.** The attraction is that regression keeps the size of a return, which a binary label throws away, and a joint Gaussian lets correlated horizons share information. The catch is that the final decision uses only the means, so the covariance matters only through how it reweights errors during training. No ablation says whether that reweighting or the drift target earned anything. Returns also have fat tails that a Gaussian handles badly. I read this as proof that regression could be competitive with careful work, set against Dmitry Yudin's finding that plain regression lost to classification.

## The other seven writeups

### Rank 15: Andy and Andre

A [journey post](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/andy-andre-thanks-becoming-perhaps-one-of-the-youn) from a first gold medal, written by a 14 year old. It gives no method, and one piece of advice: with the right cross-validation scheme and a stable CV, "simple solutions can go a long way".

### Rank 23: Paul Fornia, soft labels, triage and a two-ticket hedge

Paul's [post](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/paul-fornia-24th-place-solution-couple-more-tricks) is titled for 24th; the final board says 23rd, at 4,956.6. The base was an ordinary ensemble of MLPs, DenseNets and ResNets, 3 to 4 layers, with swish, dropout and very few epochs. Unlike the winners, it kept the first 85 days and the weight-zero rows. Three additions are worth reading.

**Dynamic label smoothing.** Classification throws away how big a return was. So the label became $\text{sigmoid}(a \cdot resp)$ with a large tunable $a$: a clear winner stays near 1, a clear loser near 0, and a return near zero gets a label near 0.5. He reports a measurable CV gain. He also log-transformed the weights inside his internal utility, so a few huge trades could not dominate model selection.

**Weight triage at inference.** Rows with weight 30 or more were 3% of rows but about a third of total weight.

![Heavy rows are a small share of rows but a large share of weight, so they get thirty models while the rest get one](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-11.webp)

Heavy rows got 20 MLPs, 5 DenseNets and 5 ResNets; light rows got one MLP. If there were only those two tiers, the average row costs $0.03 \times 30 + 0.97 \times 1 = 1.87$ model passes instead of 30, a saving of about 16 times. He was unsure how much it helped the score.

**Heads I win, tails you lose.** Kaggle let each team pick two final submissions and counted the better one. Paul believed 0.5 was the correct single threshold, then submitted one "bearish" and one "bullish" variant: 0.49 on rows with `feature_0 == 0` and 0.51 on rows with `feature_0 == 1`, and the reverse in the other. If `feature_0` encodes long versus short, one of the two leans the right way whichever direction the market moves. He calls it "not deployable", correctly.

He also argued that the utility under-penalises risk, because total return appears both inside the Sharpe and again as the multiplier. That is his analysis, not something the host confirmed.

**Assessment.** Soft labels are the transferable trick here: cheap, general, and a middle path between sign classification and regression. Triage is good engineering whenever errors have very unequal costs. The hedge is a competition exploit: it buys variance across two tickets that a real book cannot have.

### Rank 39: Dmitry Yudin, demand more evidence for bigger trades

Dmitry's [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) has [training](https://www.kaggle.com/dmitryvyudin/jane-street-tf-lamb) and [inference](https://www.kaggle.com/dmitryvyudin/jane-street-weighted-voting-inference) code and finished exactly where it says, at 4,850.5.

**CV.** `GroupKFold` with dates as groups, in blocks of 50 consecutive days, scored by mean out-of-fold utility. He deliberately ignored the public board. This split trains on days after the validation days, so he tested for leakage by varying the block length from 1 to 100 days and saw no effect. Random splits that mixed rows within a day did leak.

**Features.** Rolling lags of `feature_0`, on the hypothesis that it comes from a separate model that selects opportunities, so its recent history hints at market state. From `feature_64`, which behaves like a clock: a before or after lunch flag, the count of opportunities so far in the session, and the gradient of the clock against the timestamp.

**Targets and model.** He dropped `resp_4`, which always lowered CV, and added the mean of `resp` and `resp_1` to `resp_3` as a target. The model was a 3-layer MLP with BatchNorm and dropout, trained with the [LAMB](https://arxiv.org/abs/1904.00962) optimiser plus Lookahead.

**Voting.** 5 folds by 10 seeds gives 50 models, each voting once per target, so 250 votes. Instead of moving the threshold, he first required a 66% supermajority, then made the required share rise with the row's weight.

![Three decision rules: a raised threshold, a pair of opposite thresholds, and a vote share that rises with weight](/imgs/blogs/kaggle-jane-street-market-prediction-solutions-12.webp)

The bottom strip is his rule: 66% of 250 means at least 165 votes, and heavier rows need more. The curve of required share against weight is schematic, since he does not give it. The top two strips are the rank 1 threshold and Paul's pair.

**Assessment.** Weight-aware voting is the most principled reading of the metric in any writeup: a heavy trade contributes more to the denominator, so it should clear a higher bar. The leakage test by block length is also a fine habit. The risk is that the test detects only leakage that depends on block length.

### Rank 44: hedwig100, many shapes blended by CV

[This post](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/227167) was written at 29th and finished 44th (4,807.9), with [training](https://www.kaggle.com/hedwig100/nn-training-notebook) and [inference](https://www.kaggle.com/hedwig100/js-inference-notebook) notebooks. Validation was a purged group time-series split, 5 folds with a 20-day gap, watching AUC and utility. Preprocessing filled missing values with zero or the mean, applied feature neutralisation at 0.25 (subtracting part of the prediction's linear exposure to the features) and used a denoising autoencoder. The models were a simple NN, a CNN and a DenseNet, plus a public PyTorch ResNet, using both last-fold weights and weights refit on all data after day 85 without weight-zero rows. Ensemble weights came from CV, and the submission with the extra model scored higher. The author notes that training the encoder may have leaked, the exact issue the winners fixed.

**Assessment.** Diverse architectures plus a refit on all recent data is a solid, unexciting plan, and it landed in the top 2%.

### Rank 119: Arun, trees and fast inference

Arun's [post](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/237570) (4,469.8) was a first competition after a month or two of learning. Drop highly collinear features, select the useful ones, tune with Optuna, train **five XGBoost models, one per `resp` target**, and compile them with treelite so that inference took 2 minutes 40 seconds. The [notebook](https://www.kaggle.com/oldwine357/janestreet-xgb-rank-80-73-362-314-317?scriptVersionId=62345420) is public, as is the [treelite speed-up](https://www.kaggle.com/code1110/janestreet-faster-inference-by-xgb-with-treelite) it borrowed.

**Assessment.** A strong baseline for very little work. The gap to the winners, about 2,000 points, is what neural nets, averaging and careful validation were worth on top, though no single writeup decomposes it.

### Rank 1,174: Fred Farrell, the loss shaped like the metric

Fred's [post](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/fred-farrell-3217th-17th-place-simple-lstm-model-w) reports a jump from about 3,217th on the public board to 17th on an early rerun. The final board has him 1,174th at 3,706.8. The model is a small LSTM (a recurrent network with a memory cell) over chunks of 7 rows, and the [notebook](https://www.kaggle.com/scottishkimchi/lstm-with-custom-loss) trains it on

$$
L = -\sum_i p_i + \beta \sum_i p_i^2, \qquad p_i = response_i \cdot action_i
$$

The first term rewards profit, the second punishes large outcomes of either sign, and $\beta$ sets the trade-off.

**Assessment.** Optimising the metric directly is a good instinct. The final rank shows the early jump did not persist, which is a warning about reading interim reruns, more than a verdict on the loss. Rank 3 used a utility-like term as one part of a mix and did far better.

### Rank 2,267: Erik, rebuilding the stocks

Erik's [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/the-moomins-my-perhaps-over-complicated-lstm-solut) ([notebook](https://www.kaggle.com/snippsy/js-over-complicated-lstm)) used features 41 to 43 to separate stocks, following a public [de-anonymisation notebook](https://www.kaggle.com/gregorycalvez/de-anonymization-price-quantity-stocks), which made per-stock sequences possible. It added a learned [time embedding](https://arxiv.org/abs/2003.09291) from `feature_64` and [denoised targets](https://www.kaggle.com/lucasmorin/target-engineering-patterns-denoising) with a linear regressor, which he says improved stability "massively". It dropped the early days and weight-zero rows and used combinatorial purged K-fold with 4 folds and 2 test periods, under 100,000 parameters. Score went from 4,900 public to 3,700 on a rerun, and the final is 2,865.

**Assessment.** The most ambitious modelling of the data's structure, and it did not pay. Identity reconstruction is inference on inference: if the stock assignment is wrong on new data, every sequence feature built on it is wrong too.

## What the techniques were worth

**Predicting all five horizons.** Ranks 1, 3, 23, 39 and 119 did it in some form, and float regressed on them jointly. It works because the horizons share the underlying signal and have partly independent noise, so five targets teach more than one. This is the most reliable technique in the contest, though nobody published a clean ablation with a number.

**Seed and fold ensembling.** Three seeds over two folds (rank 1), 15 seeds (rank 3), 50 models (rank 39). It removes variance and cannot add signal. In a game this noisy, variance is most of the problem.

**Purged or grouped time validation.** Essential for comparing ideas, yet not sufficient. Ranks 1, 10, 39 and 44 and Erik all used a variant; rank 3 did well with a single holdout repeated many times.

**Decision thresholds.** Rank 1's 0.51, Paul's pair, Dmitry's votes. All are risk dials on a metric that rewards passing. They are cheap, and they are tuned on one regime.

**Dropping the first 85 days.** Ranks 1, 3 and Erik dropped them; Paul kept them. A [public thread](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/206497) argued that removing them was overfitting to the public board. No writeup settles it with a controlled comparison.

**Fast inference.** TF-Lite, treelite and weight triage are how ensembles fit in the budget at all. A community [collection of speed tricks](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/218752) was one of the more useful threads.

**Public training advice.** Before the deadline Yirun also posted [neural network training tips](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/202081) with a [starter notebook](https://www.kaggle.com/gogo827jz/jane-street-neural-network-starter?scriptVersionId=48780755): mean filling, swish, label smoothing, Hyperopt, and grouped rather than time-series folds. The author later noted that this split could leak. It is a useful record of how the winning method matured.

## What did not work

Collected from the writeups:

| What | Who | What happened |
| --- | --- | --- |
| Extra engineered features | Rank 1 | Some gained offline and lost online, so all were left out |
| Regression instead of classification | Ranks 23, 39 | Worse than classification; L1 loss far better than MSE, still behind |
| Weight or log weight in the loss | Rank 39 | No gain (rank 1 weighted by return size instead) |
| `resp_4` as a target | Rank 39 | CV always fell |
| Noise on the targets | Rank 39 | No gain |
| Knowledge distillation | Rank 39 | Looked promising until a leak surfaced hours before the deadline |
| AdaHessian, TabNet | Rank 39 | LAMB beat the first; the second was too slow |
| Monte Carlo sampling of the price model | Rank 10 | No better than the sign of the mean |
| Using weight-zero or early rows | Erik | Worse results |
| Grouped K-fold | Rank 3 | Abandoned for a repeated holdout |

The distillation entry deserves a second look. [AdaHessian](https://arxiv.org/abs/2006.00719) failing is ordinary. A technique that "looked very promising" because it leaked is the same trap the winners climbed out of.

## Lessons

1. **Anything that learns from labels belongs inside the fold.** That includes the steps that feel like preprocessing.
2. **Measure with repeats.** One run per idea cannot resolve differences smaller than the seed noise.
3. **Average before you add complexity.** The winning model was small enough to run many times.
4. **Read the metric as a decision problem.** Passing is an action with value, and large bets deserve more evidence.
5. **Treat interim rankings as noise.** float went from 2nd to 10th, and Fred from an early 17th to 1,174th.

## What does not transfer to a real trading desk

- **No costs.** The utility counts `weight * resp` and nothing else in the published formula. Fees, market impact, inventory limits and borrowing are invisible unless the host baked them into `resp`, which was never stated.
- **Anonymous features.** You cannot ask why a signal works, when it should fail, or whether it was available at decision time. A desk must.
- **A frozen model.** Code was locked in February and ran for six months. A real system would retrain and monitor. Some later Kaggle market competitions let models update during the live phase, which the [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work) covers.
- **Two tickets.** Choosing the better of two opposite submissions is free here and impossible with real capital.
- **A capped Sharpe times profit.** Desks care about drawdowns, capacity and correlation with what they already hold. This metric sees none of that.

What does transfer is the discipline: leak-free validation, repeated measurement, ensembles against noise, and a decision rule that knows a trade can be refused.

## References

Ranks and final scores are from the Kaggle final leaderboard; method details and any interim scores are as stated by each author.

**Competition**

- [Overview](https://www.kaggle.com/competitions/jane-street-market-prediction)
- [Over complication of approaches?](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/206497)
- [Sharing high LB score code](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/215709)
- [Speed-up tips collection](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/218752)
- [Neural network training tips](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/202081)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | Cats Trading | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/cats-trading-yirun-s-solution-1st-place-training-s) · [companion](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/229623) |
| 3rd | Martin BB | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/martin-bb-3rd-place-solution-ensembles-of-deep-49-) |
| 10th | float | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/float-10th-place-solution-geometric-brownian-motio) |
| 15th | Andy and Andre | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/andy-andre-thanks-becoming-perhaps-one-of-the-youn) |
| 23rd | Paul Fornia | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/paul-fornia-24th-place-solution-couple-more-tricks) |
| 39th | Dmitry Yudin | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/dmitry-yudin-39th-place-solution-overview-code) |
| 44th | hedwig100 | [post](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/227167) |
| 119th | Arun | [post](https://www.kaggle.com/competitions/jane-street-market-prediction/discussion/237570) |
| 1,174th | Fred Farrell | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/fred-farrell-3217th-17th-place-simple-lstm-model-w) |
| 2,267th | Erik | [writeup](https://www.kaggle.com/competitions/jane-street-market-prediction/writeups/the-moomins-my-perhaps-over-complicated-lstm-solut) |

**Code and earlier work**

- [Rank 1 training notebook](https://www.kaggle.com/gogo827jz/jane-street-supervised-autoencoder-mlp?scriptVersionId=73762661)
- [Rank 1 team kernel](https://www.kaggle.com/xiaowangiiiii/current-1th-jane-street-ae-mlp-xgb)
- [Rank 1 team repository](https://github.com/MingjieWang0606/-Jane-Street-AE-MLP-xgb-TOP1)
- [Rank 1 Chinese write-up](https://zhuanlan.zhihu.com/p/355606168)
- [Public bottleneck encoder notebook](https://www.kaggle.com/aimind/bottleneck-encoder-mlp-keras-tuner-8601c5)
- [Neural network starter](https://www.kaggle.com/gogo827jz/jane-street-neural-network-starter?scriptVersionId=48780755)
- [Time horizons and volatilities](https://www.kaggle.com/pcarta/jane-street-time-horizons-and-volatilities)
- [Rank 39 training code](https://www.kaggle.com/dmitryvyudin/jane-street-tf-lamb)
- [Rank 39 inference code](https://www.kaggle.com/dmitryvyudin/jane-street-weighted-voting-inference)
- [Rank 44 training notebook](https://www.kaggle.com/hedwig100/nn-training-notebook)
- [Rank 44 inference notebook](https://www.kaggle.com/hedwig100/js-inference-notebook)
- [Rank 119 notebook](https://www.kaggle.com/oldwine357/janestreet-xgb-rank-80-73-362-314-317?scriptVersionId=62345420)
- [Treelite inference](https://www.kaggle.com/code1110/janestreet-faster-inference-by-xgb-with-treelite)
- [Fred Farrell's custom-loss notebook](https://www.kaggle.com/scottishkimchi/lstm-with-custom-loss)
- [Erik's LSTM notebook](https://www.kaggle.com/snippsy/js-over-complicated-lstm)
- [De-anonymisation: price, quantity, stocks](https://www.kaggle.com/gregorycalvez/de-anonymization-price-quantity-stocks)
- [Target denoising patterns](https://www.kaggle.com/lucasmorin/target-engineering-patterns-denoising)

**Papers**

- [Large Batch Optimization for Deep Learning, LAMB (You et al., 2019)](https://arxiv.org/abs/1904.00962)
- [Time-series time embedding paper used by Erik](https://arxiv.org/abs/2003.09291)
- [AdaHessian (Yao et al., 2020)](https://arxiv.org/abs/2006.00719)

**Related posts on this blog**

- [How Kaggle market competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-market-competitions-how-they-work)
- [Optiver Realized Volatility](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-realized-volatility-solutions)
- [Optiver Trading at the Close](/blog/machine-learning/learn-from-kaggle/kaggle-optiver-trading-at-the-close-solutions)
- [JPX Tokyo Stock Exchange](/blog/machine-learning/learn-from-kaggle/kaggle-jpx-tokyo-stock-exchange-solutions)
- [Ubiquant Market Prediction](/blog/machine-learning/learn-from-kaggle/kaggle-ubiquant-market-prediction-solutions)
