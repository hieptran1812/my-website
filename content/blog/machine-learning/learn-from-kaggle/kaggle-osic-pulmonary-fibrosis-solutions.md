---
title: "Kaggle OSIC Pulmonary Fibrosis: how the top 10 predicted lung decline, and how sure to be"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "What the published top-10 solutions to Kaggle's 2020 OSIC competition did with 176 patients, one CT scan each and a metric that scores confidence: the Percent leak, the every-visit-as-baseline trick, six solutions taken apart, and why the leaderboard turned over."
tags: ["kaggle", "learn-from-kaggle", "competition", "medical-imaging", "ct-scan", "uncertainty-estimation", "quantile-regression", "small-data", "cross-validation", "tabular"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** OSIC Pulmonary Fibrosis Progression (July to October 2020, 2,097 teams, USD 55,000) asked for a patient's last three lung-capacity readings, plus a confidence for each, from one baseline visit and one CT scan. Training data covered 176 patients. Art Kulakov won with -6.8305 by taking a popular public notebook, deleting its leaky `Percent` feature, training it for fewer epochs and blending its two halves 45/55. He had been 808th on the public board. Six of the top ten published their methods (ranks 1, 4, 5, 6, 9 and 10). I found no writeup for ranks 2, 3, 7 and 8. All six used a small tabular model; four used the CT scan. **The lesson:** with this few patients, winning meant removing ways to fool yourself, and even then the final order was partly luck.

![One known visit, then a widening band of uncertainty over the three scored visits](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-1.webp)

Pulmonary fibrosis is progressive scarring of the lungs. Some patients stay stable and some decline fast, and doctors often can't tell which at diagnosis. The competition turned that question into numbers, and the picture above is the whole task for one illustrative patient. You see the reading at week 0. You must draw the line and say how wide the band around it should be. Only the last three visits count.

The width of the band is what makes this competition worth studying six years later. Most contests reward the best guess. This one also graded how much the guess should be trusted.

## The task in 60 seconds

Lung function here means forced vital capacity (FVC): the volume of air, in millilitres, that a patient can blow out after a full breath. A device called a spirometer measures it.

For each training patient you get one chest CT scan taken around week 0, the full history of FVC readings over roughly one to two years, and four extra fields: age, sex, smoking status and `Percent`. That last one is the patient's FVC as a percentage of what is typical for a person with similar characteristics. It causes a lot of trouble later.

For each test patient you get the CT scan and the first FVC reading only. You predict every possible week, because telling competitors which weeks held real visits would leak information. The scorer then keeps the final three visits and ignores the rest.

| Item | Value |
|---|---|
| Training patients | 176 |
| Test patients | "around 200" per the data page; 188 per forum probing |
| Public / private split | about 15% / 85% |
| Format | Offline notebook, up to 4 hours with a GPU |
| Prizes | USD 30,000 / 15,000 / 10,000 |
| Entries | 2,097 teams, 44,505 submissions |

With 188 patients and a 15% split, the public leaderboard rested on about 28 patients and the private one on about 160.

## The metric: being right, and knowing how right

The score is a modified Laplace log likelihood. You submit a prediction and a confidence $\sigma$, also in millilitres. (A *larger* "confidence" value means you are *less* sure.) The scorer computes:

$$
\sigma_c = \max(\sigma, 70), \qquad \Delta = \min(|y - \hat{y}|, 1000)
$$

$$
\text{score} = -\frac{\sqrt{2}\,\Delta}{\sigma_c} - \ln(\sqrt{2}\,\sigma_c)
$$

Here $y$ is the true FVC, $\hat{y}$ is your prediction, and $\Delta$ is the size of the miss, capped at 1,000 mL. Scores are negative and higher is better.

Read it as two opposing forces. The first term punishes a miss, and a wide $\sigma$ softens that punishment. The second term charges you for a wide $\sigma$ whether you miss or not. It works like insurance: more cover costs a higher premium. The floor at 70 mL is there because the spirometer itself is noisy at about that level, so nobody earns credit for claiming to know better.

### Working one prediction by hand

Suppose you miss by 100 mL. Compare three confidence values:

| $\sigma$ | Miss term $\sqrt{2}\Delta/\sigma$ | Width term $\ln(\sqrt{2}\sigma)$ | Score |
|---:|---:|---:|---:|
| 70 | 2.020 | 4.595 | -6.615 |
| 141 | 1.000 | 5.298 | **-6.298** |
| 300 | 0.471 | 6.050 | -6.522 |

The middle row wins, and that is no accident. Differentiate the score with respect to $\sigma$, set it to zero, and the best confidence for a miss of size $\Delta$ is exactly $\sigma = \sqrt{2}\,\Delta$. Once $\sigma$ has to serve many predictions, the best value is $\sqrt{2}$ times the *average* miss.

![Penalty against confidence for three error sizes, each with its own best point](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-3.webp)

Notice how lopsided the curves are. Overconfidence sits on a cliff and underconfidence on a gentle slope. A 400 mL miss declared at the 70 mL floor costs 12.68. The same miss with an honest $\sigma$ of 566 costs 7.68. When unsure, go wide.

Now score the patient from the first figure. The prediction is a straight line losing 4.5 mL per week, with $\sigma$ starting at 80 and widening by 4.5 mL per week:

| Week | True | Predicted | Miss | $\sigma$ | Score |
|---:|---:|---:|---:|---:|---:|
| 30 | 2,250 | 2,265 | 15 | 215 | -5.816 |
| 42 | 2,190 | 2,211 | 21 | 269 | -6.052 |
| 54 | 2,110 | 2,157 | 47 | 323 | -6.330 |

The average is -6.066.

### Turning the score back into millilitres

Scores like -6.8305 mean nothing to a clinician, so convert them. If a model used one well-chosen constant $\sigma$ everywhere and the floor and cap never came into play, its average miss would be:

$$
\text{MAE} = \tfrac{1}{2}\,e^{-\text{score}-1}
$$

This conversion is my own yardstick, not a measurement. It gives about 170.3 mL for first place, 171.7 mL for tenth and 176.8 mL for the last bronze medal. So the distance from first to tenth is equivalent to 1.4 mL of average error, against a floor of 70 mL that the hosts themselves chose to reflect measurement uncertainty.

## The shake-up

![Public rank of each private top-ten team, scattered from 32 to 1,473](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-6.webp)

When the private scores appeared, the leaderboard turned over. From the final standings:

- The public leader, at -6.7465, finished 1,404th.
- Of the public top 50, one team stayed in the private top 50.
- Of the public top 100, seven teams won any medal at all.
- Eight of the 14 gold medalists had been outside the public top 1,000.

Only Risers, ninth, had a strong public rank as well, at 32nd. Alexey Petrov took eighth with a single submission made on 30 August, more than a month before the deadline.

The most deflating result came from Ning Wang, who submitted two constants. Subtract 144.998 mL from every patient's baseline, and declare a confidence of 284.107 for everyone. It scored -6.8736. Against the final table that lands around 243rd by my count (the author's post says 251st), ahead of more than 1,800 teams.

### Why it happened: 28 patients

Two causes combined. The first is plain sampling noise, and it can be measured with a toy simulation. The code below invents patients with random decline rates, then compares a model that knows the average decline with a worse one whose slope is a third too flat.

```python
import numpy as np
rng = np.random.default_rng(0)
R2 = np.sqrt(2)

def score(err, sigma):
    s = np.maximum(sigma, 70)
    d = np.minimum(np.abs(err), 1000)
    return -R2 * d / s - np.log(R2 * s)

def league(n_patients, trials=20000):
    slope = rng.normal(-3.6, 3.5, (trials, n_patients, 1))      # mL per week
    weeks = np.array([30.0, 42.0, 54.0])                        # last three visits
    noise = rng.laplace(0, 90, (trials, n_patients, 3))         # day-to-day noise
    truth = slope * weeks + noise                               # change from baseline
    good = score(truth - (-3.6) * weeks, 250).mean(axis=(1, 2)) # knows the average slope
    lazy = score(truth - (-2.4) * weeks, 250).mean(axis=(1, 2)) # a third too flat
    return good, lazy

for n in (28, 160):
    good, lazy = league(n)
    print(f"{n:3d} patients  sd of one score {good.std():.3f}  "
          f"mean gap {(good - lazy).mean():.4f}  worse model wins {(lazy > good).mean():.1%}")
```

```console
 28 patients  sd of one score 0.095  mean gap 0.0307  worse model wins 23.0%
160 patients  sd of one score 0.040  mean gap 0.0310  worse model wins 3.8%
```

The parameters are invented, so this only gives a feel for scale. On 28 patients, the worse model wins almost one time in four.

![Chance that the worse model scores higher, falling as patient count grows](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-8.webp)

The upper curve is the sobering one. It repeats the exercise with a gap of 0.008, about the distance from first to tenth place. Even with 160 patients, the worse model wins roughly one time in five. With thousands of submissions in play, the top of any such table fills up with entries that were good *and* lucky.

Competitors said so at the time. One team reported an unselected submission that beat the winning score, and Kulakov subtitled his own article with the remark that it turned out to be quite random. A related catalogue of leaderboard failures is in [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups).

### Why it happened: the Percent leak

The second cause was avoidable.

![Percent given at the target week in training, frozen at baseline in test, so the predicted decline goes flat](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-2.webp)

`Percent` is FVC divided by a typical value for that kind of person. Say typical is 3,000 mL. A baseline of 2,400 mL is 80%. By week 54 the patient is at 2,110 mL, which is 70.3%.

Now build a training row for week 54 and include that row's `Percent`. The model sees baseline 2,400, baseline 80% and "current" 70.3%. It can multiply 2,400 by 70.3/80 and recover 2,110 almost exactly.

At test time there is no week 54 `Percent`, so the popular public notebooks filled in the baseline value, 80%. The model did what it was taught: same percent, so same FVC. Its predicted decline went flat.

Iafoss, of the ninth-place team, suggested that the public test patients happened to be mostly slow decliners. If so, a bug that flattens slopes would *raise* the public score. Competitors saw the number go up, copied the notebook and tuned it further. The private set held a normal mix of patients, and the flat predictions failed.

Gunes Evitan's team saw the reverse: their best private scorer was a test submission, a quantile model using only the baseline `Percent`, trained for 25 epochs where public notebooks used 800.

The rule generalises: **a feature is safe only if its training value was available at the moment the prediction would have been made.**

## The trick most worth stealing: every visit is a baseline

With 176 patients, how you build rows matters more than which model you pick. Y. Nakama, who finished sixth, published the best construction on the first day.

![A nine by nine grid of baseline and target visits, showing 8, 36 or 72 training rows](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-4.webp)

Pretend that *each* visit was the baseline. With only the first visit as baseline, a patient with nine visits gives 8 rows. Using every earlier visit to predict every later one gives $9 \times 8 / 2 = 36$. Allowing backward pairs too, as Nakama's baseline notebook does, gives 72.

Three things improve at once:

1. **More rows from the same people.** They are not independent rows, so this isn't nine times the information, but it is a real gain.
2. **Robustness to timing.** In the test set, the known visit can fall at almost any week relative to the scan. A model that has only seen "first visit" baselines has never practised that.
3. **The right question.** The input becomes "weeks passed since the known reading", which is what a forecast needs.

The danger is in validation. All the rows from one patient must land in the same fold. If they don't, the model is tested on people it has already met.

Versions of this idea appear in the published solutions for fifth, sixth and tenth place, and in 23rd. Ulrich G. reported an unselected submission built on tabular augmentation that would have placed 12th.

## Who published, and what they had in common

| Rank | Team | Private score | Public rank | Core idea | Source |
|---:|---|---:|---:|---|---|
| 1 | Art | -6.8305 | 808 | CT slope model + quantile net, no `Percent` feature | [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189346) |
| 2 | yyykrk | -6.8311 | 387 | not published | none found |
| 3 | AIC-AI | -6.8336 | 629 | not published | none found |
| 4 | Trust CV | -6.8347 | 1,186 | Lung and tissue segmentation features | [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189214) |
| 5 | LukeReijnen | -6.8362 | 1,461 | Tiny tabular net, heavy noise, all forward pairs | [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189318) |
| 6 | Y.Nakama | -6.8363 | 1,457 | Every visit as a baseline, two-stage confidence | [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189220) |
| 7 | Helgi | -6.8363 | 1,312 | not published | none found |
| 8 | Alexey Petrov | -6.8374 | 1,473 | not published; one submission | none found |
| 9 | Risers | -6.8385 | 32 | Concatenate tile pooling on CT + tabular | [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189251) |
| 10 | Amed | -6.8388 | 1,366 | Nine tabular regressors averaged | [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189217) |

"None found" means I went through the titles and authors of all 286 forum topics the Kaggle API returned, looked for public notebooks by those teams, and searched the web. A writeup may exist elsewhere, so I won't guess at what those four did.

![Which techniques the six published top-ten teams used](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-7.webp)

All six leaned on a small tabular model, and five blended different model types. Only four used the scan in the final entry, and two of the six, fifth and tenth, reached gold without looking at a single image.

## The six solutions, one at a time

### 1st place: subtract from a public notebook

Art Kulakov started from a widely copied public notebook by Wei Hao Khoong and mostly *removed* things.

![Two weak views of one patient blended 45 to 55](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-5.webp)

**The CT branch.** For each training patient, fit a straight line through all FVC readings and keep its slope. Then train an EfficientNet-B5 to predict that slope from a single random CT slice plus age, sex and smoking status. At test time, run every slice, take the median slope, and draw the line through the one known reading.

The confidence comes from a neat hand-made rule in the notebook: baseline `Percent`, plus the predicted decline accumulated so far. For a patient at 80% losing 4.5 mL per week, that is 80 at the baseline and 323 after 54 weeks. Adding a percentage to millilitres makes no dimensional sense, but the result starts just above the 70 mL floor and widens with time, and it widens faster for patients expected to decline faster.

**The tabular branch.** A small network with two hidden layers of 100 units predicts three numbers: the 20th, 50th and 80th percentiles of FVC. The middle one is the forecast, and the distance between the outer two is the confidence.

It learns these through the pinball loss, which charges different prices for guessing too high and too low. For the 80th percentile, guessing 100 mL too low costs 80 and guessing 100 mL too high costs 20, so the cheapest place to stand is where 80% of outcomes fall below you. The training loss is 80% pinball and 20% competition metric.

His changes, by his own account:

- Drop `Percent` as an input to both models. He called this a huge boost on the private board.
- Cut the quantile net from 800 epochs to 600, and train the EfficientNet for 30.
- Use a plain median across slices instead of a slow quantile search.
- Blend 45% CT and 55% tabular, because the tabular half seemed to work better.

What failed for him: lung volume features, tree models, CT augmentation and image histograms.

Two honest footnotes. The shared notebook splits rows into two folds without grouping by patient, so its internal validation number would be optimistic. And his other selected entry was a plain linear regression with a constant confidence of 225, which landed in the bronze zone. In the shared version of that notebook, the loop pairs each target week with the reading from the visit *before* it, so the model learned a slightly delayed decline. That is my reading of the code, not something he mentions.

### 4th place: measure the lungs, then model

Abhishek Bhat's team, fittingly named Trust CV, credited its CT features. Their published notebooks show how those were made.

They took 11 slices per patient between the 30% and 60% marks of the scan, where the lungs fill most of the picture. Classical image processing separated lung from chest wall, and then tissue from air inside the lung. From those masks came a handful of plain numbers: approximate lung volume, average tissue area, tissue thickness, and the ratio of tissue to lung.

The reasoning is medical. Scar tissue is dense and shows up bright where healthy lung is dark, so more tissue inside the lung should mean more disease. The team reported that average tissue area tracked the later drop in FVC.

This suits small data. A neural network must discover from 176 examples that bright patches matter. A person can simply measure them.

The notebook trains five quantile networks, each with a different subset of these features, and blends their output 60/40 with an EfficientNet-B1 slope model trained on five folds. Its quantile networks were validated with folds grouped by patient. The team listed "a lot of courage" among the reasons it worked.

### 5th place: 32 neurons and a lot of noise

Lars Ran and Luke Reijnen used no images. The model has two hidden layers of 32 units, takes ten inputs, and outputs FVC and $\sigma$ directly. Three choices carry it.

**All forward pairs.** Every earlier visit predicts every later one, with patients split into five groups for validation.

**Matched noise.** They added random noise with a standard deviation of 500 mL to the baseline FVC, and the *same* noise to the target. Take a patient going from 2,400 to 2,110 and add 300 to both. The pair becomes 2,700 to 2,410, and the decline is still 290. `Percent` is shifted to match, from 80 to 90.

The network can no longer memorise "the patient who starts at 2,400 mL". It is forced to learn how much people *lose*, largely regardless of where they start. Amed tried noise scaled to each patient and it didn't help him, so the details matter.

**A gentler loss.** They trained on the metric plus one extra term:

$$
\frac{\sqrt{2}\Delta}{70} + \frac{\sqrt{2}\Delta}{\sigma_c} + \ln(\sqrt{2}\sigma_c)
$$

Why bother? In the raw metric, the push to fix a miss is divided by $\sigma$. A network that declares itself unsure therefore feels little pressure to improve its forecast, and it can stay vague. The added term keeps the pressure on. At $\sigma = 280$, the pull on the forecast becomes five times stronger, while the best choice of $\sigma$ for a given miss doesn't move, because the new term doesn't contain $\sigma$.

They averaged the FVC predictions across folds and combined the $\sigma$ values with a quadratic mean, which leans towards the more cautious folds.

### 6th place: predict the error as its own problem

Nakama's solo gold separates the two outputs.

**Stage one: FVC.** An EfficientNet-B0 on 320 by 320 images makes predictions for patients it hasn't seen, and those become one input column alongside the tabular data. Five simple models are then blended with weights found by an optimiser: Lasso 0.69, a neural net 0.24, a support vector machine 0.08, and nothing at all for Ridge and ElasticNet.

**Stage two: confidence.** Take the held-out FVC predictions and ask, for each row, which $\sigma$ would have scored best. That answer becomes a new target, and a second set of models learns to predict it from the same inputs. It learns *which kinds of patient the first model gets wrong*. Here the neural net dominates, at 0.81, with Lasso at 0.22.

It is essential that stage one's predictions are held out. Errors on training rows are too small, and a confidence model trained on them would learn to be overconfident, on the cliff side of the curve.

Nakama also published the most useful table of the competition:

| Model | CV | Public | Private | Medal |
|---|---:|---:|---:|---|
| LightGBM | -6.851 | -6.961 | -7.004 | none |
| Ridge | -6.737 | -6.936 | -6.856 | bronze |
| EfficientNet-B0 + Ridge | -6.587 | **-6.892** | -6.844 | silver |
| B0 + blend v1 | -6.549 | -6.892 | -6.842 | silver |
| B0 + blend v2 | **-6.538** | -6.897 | **-6.836** | gold |

Sort by CV and you get the private order exactly. Sort by the public score and the best private model drops to third. Five rows are not proof, but Nakama chose the best CV and it was the best private entry.

The CV values themselves run about 0.3 better than the private scores. Nakama validated on all visit pairs, which include many easy short-range ones, while the test scores only the last three visits. So CV ranked models well but did not forecast the final score. Keep that in mind when a later paper reports a number such as -6.51 on this dataset and compares it with the winners. Unless both were scored on the same patients and visits, the comparison doesn't hold.

A tabular-only version scored -6.8366 in private, also in the gold range. So the images improved CV clearly and the final score by 0.0003.

### 9th place: the best idea about the scans

Risers had the most original imaging work and the only strong public rank in the top ten.

![Labelling every slice versus pooling all slices into one prediction](/imgs/blogs/kaggle-osic-pulmonary-fibrosis-solutions-9.webp)

The usual shortcut trains on single slices and gives each one the patient's label. But a patient's decline isn't written on every slice. Some show scarring and some show nothing, and the network is punished for failing to see what isn't there.

Iafoss's concatenate tile pooling fixes the label instead of the model. Take 64 slices at 256 by 256 pixels, run each through the *same* 2D network, join all the feature maps, pool across the lot, and make one prediction per patient. A bright patch on any slice can now influence the answer, and a blank slice does no harm.

Why not a 3D network? The writeup gives three reasons. Spacing between slices varies from scan to scan, so a 3D model sees lungs randomly stretched along one axis. Good pretrained 2D networks already exist. And roughly 150 training patients per fold cannot train a 3D network from scratch.

Other details worth keeping:

- **Pretrain on masked lungs, then fine-tune on the raw images.** The mask teaches the network where to look. Fine-tuning removes the need to run the slow masking tool at inference.
- **Predict in relative terms.** Zoom augmentation destroys absolute size, so the model works with percent of full lung volume rather than millilitres.
- **Start near the answer.** The output formula is arranged so that an untrained network already predicts roughly the baseline FVC. The metric's loss then converges instead of wandering.

And the result? The team said this "beautiful approach" scored only about -6.85 in private by itself. It earned its place in the blend with a tabular net and Bayesian ridge regression, for a final -6.8385.

### 10th place: average nine modest models

Amed used six baseline features and no images, having found that nothing with images helped. The forecast is the plain mean of nine regressors: SVM, nearest neighbours, a neural net, median regression, random forest, linear model, Huber regression, ElasticNet and LightGBM. Equal weights leave nothing to overfit.

For confidence, the target is $\sqrt{2}$ times the absolute miss, which is the optimum we derived earlier. A 150 mL miss becomes a target of 212. The same nine model types learn it. Then a classifier flags rows whose right confidence is 100 or below, and adjusts the output.

One caution if you copy this. Train the confidence model to predict the *mean* miss, not the median. If misses follow a Laplace distribution, the median miss is only 69% of the mean. By my calculation, a $\sigma$ that is 31% too small costs about 0.076, more than the gap between first place and 500th.

Amed's validation was the most carefully matched to the scoring. He grouped patients by the trend of their last readings, split each group across folds, and measured only on the last three visits of held-out patients. He shared all this in July, eleven weeks before the deadline.

## What did not work, and for whom

| Attempt | Who reported it | Likely reason |
|---|---|---|
| Gradient-boosted trees alone | 1st; 6th (LightGBM private -7.004) | Steps can't extend a trend smoothly, and rows are few |
| CT augmentation | 1st | One label per patient, little signal to protect |
| CT model alone | 9th (about -6.85) | 176 labels for a deep network |
| Multi-layer stacking | katsu1110 | Learned the quirks of the training patients |
| Choosing by public score | Most of the public top 100 | About 28 patients |

The "likely reason" column is my interpretation.

katsu1110's case is a useful counterweight to the slogan "trust your CV". Their simple linear stack had a CV of -6.9986 and scored -6.8379 in private, enough for gold. A deeper stack improved CV to -6.9415 and scored -6.8680, which is bronze. With few patients you can overfit your validation set as well, simply by trying many things against it. When two models are close, prefer the simpler one.

The 67th-place team found the same: ElasticNet alone beat their full ensemble.

## So did the CT scans help?

The fair answer is: a little, and not provably.

In favour, first, fourth, sixth and ninth all used them. GreatGameDota reached 34th with a scan-centred ResNet50. In Nakama's table, adding the image column moved Ridge from bronze to silver.

Against, fifth and tenth took gold without them, and Nakama's own gap between the two versions was 0.0003 in private.

There is also a structural reason to expect little. A scan is a photograph, and the target is a speed. One frame can show how much scarring exists today. It says less about how fast scarring will grow. And how much already exists is partly captured by the baseline FVC. By that argument, which is mine, a second scan or a second early reading would help more than a bigger network.

## A recipe distilled from the six

If I faced this problem tomorrow, I'd do it in this order:

1. **Score two constants first.** Average decline, plus one $\sigma$ equal to $\sqrt{2}$ times the average miss. Here that beat most of the field.
2. **Freeze every time-varying column at the baseline.**
3. **Build rows with every visit as a baseline**, grouped by patient in validation.
4. **Report two CV numbers**: all pairs, for a stable ranking, and the last three visits only, for a realistic level.
5. **Fit a straight-line model** such as Ridge or Lasso on weeks passed. Then add a small neural net, with matched noise.
6. **Model confidence from held-out errors.** Make sure it widens with time.
7. **Turn images into a few measured columns** before trying to train end to end.
8. **Blend with simple weights**, and choose the simplest entry among those that tie.

If you use the gap between two predicted quantiles as $\sigma$, rescale it. For a perfectly calibrated Laplace forecast, the 20-to-80 gap is about 1.30 times the best $\sigma$, which costs about 0.03. That is ten times what separated first place from third.

For more on step 5 and on when trees do win, see [tabular data done right](/blog/machine-learning/traditional-machine-learning/tabular-data-done-right).

## What carries over to progression-risk problems

Many medical questions share this shape: a small group of patients, one rich snapshot at the start, and an outcome that unfolds later. Some general habits transfer from this competition.

- **Count patients, not rows.** Neither thousands of slices nor dozens of visit pairs change the fact that you have a couple of hundred people. Split, bootstrap and reason at the patient level.
- **Audit time.** For each feature, ask whether it existed at the moment of prediction.
- **Put error bars on comparisons.** Resample patients and look at how often model A beats model B.
- **Treat uncertainty as an output.** A forecast of 2,100 mL, give or take 300, is more useful to a doctor than 2,100 alone.

One thing does not carry over directly. Every OSIC training patient had measured outcomes at their visits. In many risk problems some patients leave the study before anything happens, which is called censoring, and you only know they were fine *up to* a certain date. Dropping them or treating them as "no event" biases the model. Those problems need survival methods and rank-based metrics, not the regression setup used here.

## When to copy these solutions, and when not to

**Copy them** when you have few subjects, a noisy outcome measured over time, and a need for honest uncertainty. **Don't copy** the exact blend weights, epoch counts or the `Percent`-plus-decline formula, which were fitted to one small dataset. And don't read the leaderboard as a verdict on methods: a straight line through the first reading, with a sensible band around it, was very hard to beat.

## References

**Top-10 writeups and code**

- 1st, Art Kulakov: [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189346), [inference notebook](https://www.kaggle.com/code/artkulak/inference-45-55-600-epochs-tuned-effnet-b5-30-ep), [simple regression notebook](https://www.kaggle.com/code/artkulak/simple-logreg), [GitHub](https://github.com/artkulak/osic-pulmonary-fibrosis-progression), [Medium article](https://medium.com/@artkulakov/how-i-achieved-the-1st-place-in-kaggle-osic-pulmonary-fibrosis-progression-competition-e410962c4edc) (only the opening was accessible to me)
- 4th, Trust CV (Abhishek Bhat): [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189214), [segmentation notebook](https://www.kaggle.com/code/abhishekgbhat/tissue-segmentation-used-in-4th-place-solution), [pipeline notebook](https://www.kaggle.com/code/abhishekgbhat/quantreg-linear-decay-efficientnet-b1-su)
- 5th, Lars Ran and Luke Reijnen: [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189318)
- 6th, Y. Nakama: [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189220), [Ridge baseline](https://www.kaggle.com/code/yasufuminakama/osic-ridge-baseline), [LightGBM baseline](https://www.kaggle.com/code/yasufuminakama/osic-lgb-baseline)
- 9th, Risers (Iafoss and team): [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189251)
- 10th, Amed: [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189217), [validation strategy](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/168610)

**Other solutions and forum threads**

- Ning Wang: [two constant values](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189301)
- Gunes Evitan: [shake-up explanation](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189355)
- lhagiimn: [unselected submission above the winning score](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189197)
- katsu1110: [how I missed the gold](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189198), [retrospective in Japanese](https://zenn.dev/katsu1110/articles/a81991e43f0bac92deaf)
- Ulrich G.: [unselected augmentation approach](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189187)
- 23rd, Gautham Kumaran: [TabNet writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189496)
- 34th, GreatGameDota: [CT writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189232)
- 67th, Jagadish Sivakumar: [writeup](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189242)
- Pascal Pfeiffer: [robust linear solution](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189397)
- currypurin: [leaderboard probing, 188 patients](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/183079)
- RNA: [on the single-submission gold](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression/discussion/189177)
- Wei Hao Khoong: [public notebook the winner built on](https://www.kaggle.com/code/khoongweihao/efficientnets-quantile-regression-inference)

**Competition pages and papers**

- [Competition overview, data and evaluation](https://www.kaggle.com/competitions/osic-pulmonary-fibrosis-progression) and [final leaderboard](https://www.kaggle.com/competitions/osic-pulmonary-fibrosis-progression/leaderboard)
- [OSIC winners announcement](https://prnewswire.com/news-releases/open-source-imaging-consortium-osic-announces-winners-of-its-55-000-kaggle-challenge-301192241.html)
- Hybrid transformer for IPF, source of the 176 count and -6.51 score: [arXiv 2503.00386](https://arxiv.org/abs/2503.00386)
- [Laplace distribution](https://en.wikipedia.org/wiki/Laplace_distribution)
