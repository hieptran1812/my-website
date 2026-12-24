---
title: "WiDS Datathon 2026: how to forecast wildfire threat from 221 fires, and why the public leaders fell"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Censoring, the C-index, the Brier score and censoring weights explained from scratch, then an analysis of every published solution to Kaggle's WiDS Global Datathon 2026, where the public top ten finished at a median private rank of 1,398."
tags: ["kaggle", "learn-from-kaggle", "competition", "survival-analysis", "censoring", "calibration", "cox-regression", "gradient-boosting", "small-data", "leaderboard-shake-up"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** The WiDS Global Datathon 2026 asked 1,754 teams for the probability that a wildfire comes within 5 km of an evacuation zone by 12, 24, 48 and 72 hours, given 221 training fires. One feature, distance, separated hits from non-hits perfectly in training, so the real contest was predicting *when* the close fires hit. The published solutions mostly combine heavily averaged survival models, separate treatment for near and far fires, and a constant at 72 hours that the metric makes free. The final test slice held only about 44 fires, and nobody in the public top ten finished in the private top 100. Four of the private top ten published a writeup (ranks 2, 3, 4 and 8). The winner did not.

![Slope chart from public rank to private rank: the ten public leaders fall to private ranks between 151 and 1623, while the ten best private finishers come from public ranks between 105 and 767](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-1.webp)

In the figure above, red lines are the public top ten and green lines the private top ten. The bundles cross without sharing a single member. The public leader, at 0.99454, finished 1,514th. The eventual winner had been sitting at public rank 746.

It would be easy to file this under luck and move on. But the task is a clean introduction to survival analysis, the metric has a corner case that is worth understanding properly, and the published solutions show what sensible modelling looks like when the training set fits on one screen.

**What is covered.** I found twelve published writeups, from private ranks 2, 3, 4, 8, 11, 19, 27, 29, 40, 43, 58 and 385, and all twelve are analysed here. Ranks 1, 5, 6, 7, 9 and 10 have no writeup linked from the leaderboard, and I found no public competition notebook from them. I name them and stop there. Ranks and scores come from Kaggle's leaderboard as it stood on 24 December 2026.

## 1. The task

A fire is detected. For five hours, satellites, aircraft and ground crews produce a few outlines of it, called perimeters. From those five hours you must output four numbers: the probability that the fire comes within 5 km of the centre of an evacuation zone within the next 12, 24, 48 and 72 hours. The probabilities may never decrease over time.

The challenge was developed with Watch Duty, a nonprofit that runs a wildfire alert app:

| Item | Value |
|---|---|
| Training fires | 221 (69 hits, 152 censored) |
| Test fires | 95, with 54% scored publicly and the rest privately |
| Features | 34, all computed from the first five hours |
| Dates | 27 January to 1 May 2026 |
| Field | 1,754 teams, 21,448 submissions |

The features describe size, growth, movement, distance to the nearest evacuation zone, closing speed, direction and time of day. They sound richer than they are, because one outline cannot show movement. One participant counted that `closing_speed_m_per_h` is exactly zero for 91.86% of training rows.

Only 316 fires had both the early perimeters needed for features and the follow-up needed for labels. Everything later in this post follows from that number.

## 2. Censoring: knowing only that it has not happened yet

![Timeline of six toy fires from 0 to 72 hours: A, B and C end in a hit at 2, 14 and 30 hours, while D, F and E end in an open circle at 20, 50 and 60 hours followed by a dashed unknown stretch](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-3.webp)

Imagine watching six fires. Fire A reaches the zone at hour 2, B at hour 14 and C at hour 30. The other three never do so while we are watching, and we stop watching at different times: D at hour 20, F at hour 50, E at hour 60.

What do we know about D at hour 48? Nothing. It had not arrived by hour 20, and after that we have no data. This is **right censoring**: the event time is hidden to the right of the last observation. It leaves two tempting mistakes:

- **Call D a negative.** You teach the model that D was safe for 48 hours, which nobody observed.
- **Delete D everywhere.** You throw away the true fact that D was safe for 20 hours.

Survival analysis exists to use exactly what is known and no more. Its two basic objects are the **survival function** and the **hazard**. The survival function $S(t)$ is the probability that the event has not happened by time $t$, so the probabilities this competition wants are $1 - S(12)$, $1 - S(24)$ and so on. The hazard is the instantaneous risk at time $t$ for a fire that has survived until then. The more hazard has accumulated, the lower the survival curve.

A censored fire fits naturally: D counts among the fires at risk until hour 20, then leaves the pool.

## 3. The metric, worked by hand

The score blends two different skills:

$$\text{score} = 0.3\,C + 0.7\,(1 - \text{WBS})$$

$$\text{WBS} = 0.3\,B_{24} + 0.4\,B_{48} + 0.3\,B_{72}$$

**The C-index ($C$) measures ranking.** Take two fires where we know which one hit first. Did the model give the earlier one the higher risk? $C$ is the fraction of such pairs ordered correctly. Random guessing gives 0.5 and perfect order gives 1. A pair counts only if the order is knowable: "B hit at 14, D was still safe at 20" is comparable, but "C hit at 30, D vanished at 20" is not. The hosts confirmed on the forum that the risk score used here is the 12-hour probability, which answers a common question about why that column exists at all.

**The Brier score ($B_H$) measures calibration.** It is the mean squared gap between the predicted probability at horizon $H$ and the 0 or 1 that happened. Saying 0.9 for a fire that hits costs 0.01. Saying 0.9 for one that does not costs 0.81. Fires censored before $H$ are left out of that horizon.

Here is a toy set of predictions for the six fires, with 1.0 for everyone at 72 hours:

| Fire | Truth | $p_{12}$ | $p_{24}$ | $p_{48}$ | $p_{72}$ |
|---|---|---|---|---|---|
| A | hit at 2 h | 0.90 | 0.95 | 0.98 | 1.0 |
| B | hit at 14 h | 0.30 | 0.60 | 0.90 | 1.0 |
| C | hit at 30 h | 0.35 | 0.40 | 0.70 | 1.0 |
| D | last seen at 20 h | 0.02 | 0.03 | 0.05 | 1.0 |
| E | last seen at 60 h | 0.01 | 0.02 | 0.04 | 1.0 |
| F | last seen at 50 h | 0.05 | 0.10 | 0.20 | 1.0 |

- **24 hours.** D is excluded. The squared errors of A, B, C, E and F are 0.0025, 0.16, 0.16, 0.0004 and 0.01. Their mean is 0.06658.
- **48 hours.** D is excluded again. The errors are 0.0004, 0.01, 0.09, 0.0016 and 0.04, with mean 0.0284.
- **72 hours.** D, E and F are all excluded. A, B and C are hits predicted at 1.0, so the error is 0.
- **Weighted Brier.** ${0.3 \times 0.06658 + 0.4 \times 0.0284 + 0.3 \times 0 = 0.03133}$.
- **C-index.** There are 11 comparable pairs. Only one is wrong: C has a slightly higher 12-hour risk than B, although B hit first. That gives ${10/11 = 0.909}$.
- **Score.** ${0.3 \times 0.909 + 0.7 \times 0.96867 = 0.9508}$.

The same calculation in code (a teaching version, not the official scorer):

```python
import numpy as np

t = np.array([2, 14, 30, 20, 60, 50])      # A B C D E F
e = np.array([1, 1, 1, 0, 0, 0])           # 1 = hit, 0 = censored
p = np.array([[.90, .95, .98, 1], [.30, .60, .90, 1], [.35, .40, .70, 1],
              [.02, .03, .05, 1], [.01, .02, .04, 1], [.05, .10, .20, 1]])

def brier(prob, h):
    known = ~((e == 0) & (t < h))          # drop fires censored before h
    y = ((e == 1) & (t <= h)).astype(float)
    return np.mean((prob[known] - y[known]) ** 2)

def c_index(risk):
    good = total = 0.0
    for i in range(len(t)):
        for j in range(len(t)):
            if e[i] == 1 and t[i] < t[j]:  # i is known to hit first
                total += 1
                good += (risk[i] > risk[j]) + 0.5 * (risk[i] == risk[j])
    return good / total

wbs = 0.3 * brier(p[:, 1], 24) + 0.4 * brier(p[:, 2], 48) + 0.3 * brier(p[:, 3], 72)
print(round(0.3 * c_index(p[:, 0]) + 0.7 * (1 - wbs), 4))   # 0.9508
```

**Where do real solutions lose points?** The 70% weight suggests calibration, but look at rank 2's cross-validation: $C$ of 0.9449 and a weighted Brier score of 0.0144. The ranking part loses ${0.3 \times 0.0551 = 0.0165}$ and the Brier part loses ${0.7 \times 0.0144 = 0.0101}$. About 62% of the remaining loss is in the 30% term. Rank 27's published numbers show the same pattern. What is left is mostly the order in which the close fires arrive.

### The 72-hour slice

![Grid of six toy fires against the 24, 48 and 72 hour horizons: the 72-hour column contains three ones and three crossed-out exclusions, so no zero remains](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-4.webp)

Look at the last column. A censored fire counts as a negative at 72 hours only if it was still being watched at that point. In this dataset almost none were, so nearly every fire left in the 72-hour calculation is a hit. The best answer is then 1.0 for every fire, including one that is 200 km away and going nowhere.

A participant asked in the first days whether predicting 1.0 was cheating. A host replied that it was a rational response to an edge case of censor-aware scoring on a small dataset, and that it did not mean every fire hits within 72 hours. That second half matters. Several writeups justify the constant by saying that essentially all fires arrive within three days. The training data says otherwise: 152 of 221 were never seen to arrive. The constant is a fact about **which rows are scored**, not about fire.

So the trick is legitimate in the competition and dangerous outside it.

## 4. The 5 km gate

![Dots for all 221 training fires along a distance axis: all 69 fires under 5 km are hits, and none of the 152 fires beyond the gate is](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-2.webp)

In early February a participant posted a table that reshaped the competition. Of the training fires whose minimum distance in the first five hours was under 5 km, 69 of 69 were hits. Beyond 5 km, 0 of 152 were. There was not one exception.

This looks like leakage. The hosts answered that the features use only the first five hours and the labels only what follows, and that a strong link is expected when the target is itself defined by distance.

One question stayed open. If a fire is already within 5 km during the first five hours, why is its time to hit later than zero? One participant speculated that the recorded time is really when the *next* perimeter arrived, since fires are photographed at irregular moments. I could not find a host confirmation, so treat it as a hypothesis. If it is right, part of the target is the schedule of observation.

Whatever the cause, the gate splits one problem into two:

- **Far fires:** the answer is close to zero at 12, 24 and 48 hours. This is nearly solved.
- **Near fires:** the answer is "yes", and the open question is *when*. Among the 69 hits the median time was 3.53 hours, the mean 9.97 and the maximum 66.92, so there is a crowd of early arrivals and a long tail.

How far does the gate alone take you? One participant submitted a notebook with no model, essentially 1 for near fires and 0.01 for most far ones, and reported about 0.928. The winner scored 0.97298. The whole modelling contest took place in the 0.045 between them, and the 28 near fires in the test set probably decided most of it.

## 5. The toolbox

Four model families appear again and again.

**Cox regression** assumes every fire shares one baseline hazard curve, and that features multiply it up or down:

$$h(t \mid x) = h_0(t)\,\exp(\beta^\top x)$$

If the multiplier is 3, the fire is three times as risky at every moment. The fitting trick is elegant. At each hit, ask: given that *one* of the fires still at risk was hit now, how likely was it to be this one? The unknown baseline cancels out, and a censored fire contributes to the at-risk pool until it leaves. With a penalty that shrinks the coefficients $\beta$ (the elastic-net version is often called Coxnet), this is a strong choice for tiny data.

**Gradient boosting survival analysis (GBSA)** keeps the Cox loss but replaces $\beta^\top x$ with a sum of small trees, so it can learn "speed matters only when close". Our [gradient-boosted trees post](/blog/machine-learning/traditional-machine-learning/gradient-boosted-trees) covers the machinery. **Random survival forests (RSF)** average many independent trees instead.

**Accelerated failure time (AFT)** models the clock directly: features stretch or squeeze the time to the event.

**Per-horizon classifiers** drop the survival curve and train one yes/no model per deadline. They target the Brier score directly, but they need an answer to the censoring problem.

### IPCW: handing over the weight of the missing

![Bars for the six toy fires at 48 hours: each starts with weight 1, then D drops to 0 and its block is split in thirds between C, E and F, which rise to 1.33 each](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-5.webp)

That answer is usually **inverse probability of censoring weighting**. Suppose we train a 48-hour classifier. D has no label, so it is dropped. But dropping it shrinks the group of fires that lasted past hour 20, so we compensate by letting the others from that group speak louder.

When D disappeared at hour 20, four fires were still under observation: C, D, E and F. Three of the four remained, so the estimated chance of staying observed past that point is ${3/4}$. Each survivor gets the inverse, ${4/3 \approx 1.33}$. A and B had already hit, so they keep weight 1. The total is ${1 + 1 + 3 \times 4/3 = 6}$, the number of fires we started with.

The method assumes that fires censored at hour 20 resemble the ones that stayed. Here that assumption is shaky. In training *every* censored fire was beyond 5 km and *every* hit was within it, so D's weight partly goes to C, a kind of fire D never was. My reading is that weights should be estimated within distance zones, or at least that the model must see the distance feature.

## 6. The scorecard

![Matrix of ten techniques against the twelve teams with writeups: boosted survival trees and per-horizon classifiers appear in 8 each, Cox models in 7, a constant at 72 hours in 6 and separate treatment by distance in 5](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-7.webp)

| Private rank | Team | Private | Public (rank) | Key idea | Writeup |
|---|---|---|---|---|---|
| 1 | Takataka777 | 0.97298 | 0.96455 (746) | Not published | None |
| 2 | btt_mapping | 0.97272 | 0.97458 (105) | Regularised Cox plus a near-fire specialist | [Link](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/703405) |
| 3 | BTT_Heatwave | 0.97250 | 0.96927 (548) | Per-horizon trees with IPCW, plus Cox and AFT | [Link](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/704743) |
| 4 | Rishabh Jain | 0.97018 | 0.96494 (721) | Three survival models, weights by distance third | [Link](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/698793) |
| 5 | YangJun@123 | 0.96999 | 0.97167 (354) | Not published | None |
| 6 | 10A2 Phạm Thế Duy | 0.96992 | 0.96543 (688) | Not published | None |
| 7 | Mohamed Radai | 0.96992 | 0.96543 (689) | Not published | None |
| 8 | trcik is all you need | 0.96976 | 0.96403 (767) | 60% GBSA, 40% TabM network | [Link](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/703229) |
| 9 | Varad Suvarnakar | 0.96810 | 0.97055 (480) | Not published | None |
| 10 | Onur Koç | 0.96795 | 0.96777 (608) | Not published | None |

Two notes on reading it.

**Place names differ from ranks.** WiDS verified eligibility before announcing winners, and its global list is btt_mapping, BTT_Heatwave, Trick is All You Need, HippoStatistics and Bob the Builder(s). That is why a writeup titled "4th Place Winner" comes from private rank 11 and one titled "5th Place" from rank 19. WiDS did not publish the reasons for individual teams. I use Kaggle's private ranks throughout.

**Identical scores.** Ranks 6 and 7 have the same public and private scores to five decimals. That is consistent with both running the same public notebook, which is normal and allowed, but neither team has said so. Across the whole board, 25 teams share one exact pair of scores.

## 7. The top-ten solutions with writeups

### Rank 2: btt_mapping

![Pipeline: all 221 fires feed a backbone blend that is 78 percent Coxnet, the 69 near fires also feed a stricter Coxnet averaged over five seeds, near fires mix 45 percent backbone with 55 percent specialist, then calibration and a monotone step](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-6.webp)

Anjali Dev, Marcello Borromeo and Swetha Upadrasta built the pipeline in stages.

**Backbone.** RSF, boosted survival trees and Coxnet train on all 221 fires with 42 features and 10-fold cross-validation. An optimiser chose the blend directly on the competition metric, and Coxnet took about 78%. The code also requires Coxnet to hold at least 60%, so its dominance is partly found and partly imposed.

**Near-fire specialist.** A second Coxnet trains only on the 69 near fires. Its penalty strength is 0.20 against 0.05 in the backbone: a smaller sample gets a *tighter* leash. Because 69 fires split into seven folds is a lottery, they repeat the split with five seeds and average. Near fires then receive 45% backbone and 55% specialist. Far fires use the backbone alone.

**Calibration.** At 12 and 24 hours they use Platt scaling, a two-parameter S-curve that cannot bend far enough to overfit. At 48 and 72 hours they use isotonic regression, a free-form staircase. The logic is that late horizons really do look like a step, with near fires at almost 1 and far fires at almost 0.

The best part of the notebook is its list of locked settings. After an experiment where a looser penalty looked better in cross-validation and scored worse, they froze that value and wrote down why: at 69 fires, validation cannot detect this kind of overfitting. Their summary is that about 80% of their gains came in the first week.

One caution if you reuse the code. Its local metric computes the C-index from the 48-hour column, while the hosts say Kaggle uses the 12-hour column. Align them first. The writeup also calls the distance target a "weather station". The data page is clear that it is an evacuation zone.

### Rank 3: BTT_Heatwave

Ayooluwa Wojuade and Rishik Yesgari reached almost the same score from the opposite direction: 87 engineered features, three boosting libraries and one model per horizon. Their repository shows how they kept that much machinery stable.

**12 and 24 hours** are ordinary classifiers in LightGBM, XGBoost and CatBoost with IPCW weights, averaged over many seeds.

**48 hours is built, not predicted from scratch.** They model only the extra chance of a hit between 24 and 48 hours, then combine:

$$p_{48} = p_{24} + (1 - p_{24})\,q$$

Here $q$ is the chance of a hit in that window for a fire that has survived the first 24 hours. If $p_{24}$ is 0.6 and $q$ is 0.5, then $p_{48}$ is ${0.6 + 0.4 \times 0.5 = 0.8}$. The answer can never fall below $p_{24}$, so the ordering rule is satisfied by construction. Late hits are rare, so in the LightGBM branch the model for $q$ is a small logistic regression on five features.

**72 hours** extends the 48-hour value using a smoothed rate of late events. They did not hard-code 1.0. That costs little, because the fires scored at 72 hours are mostly near ones that already have a high $p_{48}$.

Finally, an XGBoost Cox model and an AFT model, calibrated with isotonic regression, add a ranking signal, and the 12-hour column gets a mild power adjustment. The team made five submissions in total.

### Rank 4: Rishabh Jain

A solo entry with a compact set of eight kinds of physics-inspired features: estimated time to reach the zone, growth relative to distance, direction, log distance and so on. The models are GBSA, RSF and CoxNet in 5-fold cross-validation.

The distinctive choice is how the fires are split. Instead of a hard 5 km line, Rishabh Jain cuts the training distances into thirds and lets Optuna find blend weights for each group. Near and medium fires leaned on GBSA, far fires on CoxNet. Thirds give about 74 fires per group. With 69 near fires in training, the first third is almost exactly the near zone, so in practice this lands close to the 5 km gate.

The list of failures is as useful as the recipe: isotonic calibration, broader feature sets, cyclical time features, per-horizon LightGBM and per-horizon blend weights all failed to help. Two of those worked for rank 3. On data this small, a failed idea may only be a noisy one.

### Rank 8: trcik is all you need

Haoyang Jiang and Jiayi Ding are the only team among the writeups with a neural network. **TabM** is a multilayer perceptron that behaves like many networks sharing most of their weights, 28 in their configuration, so one training run gives an ensemble. It outputs all four horizons at once, and censored labels are masked out of the loss.

The partner is one GBSA configuration with trees of depth 3. The final blend is 60% GBSA and 40% TabM, tilted towards the trees because the team worried that the network would overfit. They stratified folds on the 12-hour label so that each fold had enough urgent fires. Separate XGBoost or LightGBM models per target did not work for them, and neither did extra time and interaction features.

### Ranks 1, 5, 6, 7, 9 and 10

These teams published nothing I could find, so I will not guess at their methods. The leaderboard does tell us how often they tried. The winner made 7 submissions, and the median for the private top ten is 6.5. Heavy probing of the board was not needed.

## 8. What the other eight writeups add

**Rank 11, HippoStatistics.** Three GBSA configurations with three seeds each, plus LightGBM. The blend shifts with the horizon: 97% survival model at 12 hours, 95% at 24, but only 45% at 48. They set 72 hours to 0.9 instead of 1.0. If every scored fire there is a hit, a flat 0.9 costs ${0.7 \times 0.3 \times 0.1^2 = 0.0021}$. Their monotone step lifts any fire whose 48-hour value is above 0.9, so the real loss is probably smaller.

**Rank 19, Bob the Builder(s).** A first competition for its solo author, and the most elaborate pipeline here: six model families, separate near and far weights, and seven post-processing steps, including forcing the 12-hour probability to 0 beyond 15 km. A second-level stacking model received an optimal weight of 0.0. The author estimates that one GBSA on eight raw features would reach about 99% of the full pipeline's performance.

**Rank 27, Avoid Boosting the Flames.** Simona Gradinaru gave the trees only 7 features and averaged 80 GBSA fits, then added 10% from 70 Cox fits on 16 features. The logic for the split is worth keeping: trees find interactions by themselves and are hurt by extra columns, while a linear model needs curved relationships prepared for it and can shrink what it does not need. The folds are stratified by *event time* (hit by 24 hours, by 48, later, censored) and repeated three times. The reported spread across folds is ±0.00519, larger than the gap between private ranks 1 and 10.

**Rank 29, Kagglettes.** Top student team in the WiDS list. GBSA, Cox, RSF and LightGBM with a 5 km split. They refused to re-tune blend weights, because any search would leave fewer than 30 fires per fold and zone. The published weights match those in a popular public notebook, the Tri-Survival Stack, whose own log reaches the same conclusion: weight sweeps on cross-validation were *anti-correlated* with the leaderboard.

**Rank 40, BTT_Blackline.** No survival models at all. Four yes/no tasks, with censored rows dropped at each horizon, and a plain average of logistic regression, histogram boosting and a random forest. It scored 0.96518, 0.0078 behind the winner. Correct handling of censoring mattered more than owning a survival library.

**Rank 43, William Green.** Written before the private scores were out. The post compares near fires in train and test, finds the test ones larger and slower, and reweights training rows with an anomaly detector. A sweep of the weight floor moved the public score between 0.97085 and 0.97256. The private result was 0.96495. Two problems are visible in hindsight. The detector was fitted on training rows only, so it finds *unusual* fires, not *test-like* ones. And a sweep that moves the third decimal on about 51 public rows is mostly measuring noise.

**Rank 58, Lucia Yen.** Winner of the first-timer award, with a cautious 95/5 blend of two stacks of survival models. Few component details are given.

**Rank 385, Rola Islait.** Top high-school entry and one of the clearest explanations of censoring among the twelve. Unknown labels are masked, and calibration is fitted only on out-of-fold predictions. An ensemble of three LightGBM variants was tested, did not beat the best single one, and was dropped.

A paper by Hegde and co-authors also describes a blend of 90% IPCW-weighted XGBoost and 10% AFT. It quotes 0.9598 and rank 192, but that number matches the *public* score of the team at private rank 192, whose private score is 0.95875.

## 9. How much is one fire worth?

![Horizontal bars to scale: the gap between ranks 1 and 8 is 0.0032, one confidently wrong fire costs at least 0.0048 at 24 hours or 0.0064 at 48 hours, and the gap between ranks 1 and 50 is 0.0084](/imgs/blogs/kaggle-wids-2026-wildfire-survival-solutions-8.webp)

Kaggle says 54% of the 95 test rows were public, which leaves about 44 private rows. At 24 hours at most 44 fires count, so a single fire predicted with full confidence and wrong costs at least ${0.7 \times 0.3 / 44 = 0.0048}$. At 48 hours it is ${0.7 \times 0.4 / 44 = 0.0064}$.

The gap between ranks 1 and 8 is 0.0032. **One surprising fire is worth more than the entire distance between first and eighth place.** The order within the private top ten is weak evidence about which method is better. Patterns that recur across teams are stronger.

The public board shows the same thing:

- 22 teams scored 0.98 or more in public. Their best private rank was 128, and their median private score was 0.940.
- The public top ten averaged 0.990 in public and 0.936 in private.
- Across all 1,754 teams, the rank correlation between the two boards is 0.47.

Someone saw it coming. In March, participant Oleg Panichev warned that people were sharing seeds that happened to score well on about half of fewer than 100 rows, and that blending such files would produce a high public score with no guarantee behind it. See our post on [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups) for the same mechanism in LLM competitions.

I cannot prove that every fallen team overfitted, since most published nothing.

## 10. What I would do with 221 rows

If I had to rebuild a solution from these twelve, in order:

1. **Look at the target against each feature first.** One table of hit rate by distance was worth more than any model.
2. **Write the metric locally and probe its corners.** Check which rows are scored at each horizon.
3. **Start with one regularised Cox model and one shallow GBSA.** Average over seeds before adding model families.
4. **Split by regime only when the regimes are obvious.** The 5 km line needed no tuning.
5. **Build later horizons on earlier ones,** as rank 3 did, or apply a cumulative maximum at the end.
6. **Repeat stratified cross-validation and report the spread.** If an improvement is smaller than the spread, treat it as zero.
7. **Freeze decisions in writing.** Ranks 2 and 29 both did this, and it is the cheapest regulariser there is.

The failures are consistent too: ranks 4, 8 and 27 all found that piling on features did not help.

## 11. What carries over to progression-risk problems

Swap the fire for a patient and the evacuation zone for a relapse, and the structure stays the same:

- **Ask why records are censored.** Here every censored fire was a far fire. In follow-up studies, people may stop attending because they are well, or because they are very ill. Standard weights assume neither.
- **Separate "whether" from "when".** One variable may settle the first question and be useless for the second. Report performance inside the high-risk group, not only overall.
- **Check the scored population at every horizon.** If nearly everyone left at the last horizon had the event, a perfect score there says nothing about the model.
- **Rank and calibrate separately.** A model can order people well and still be wrong about the actual risk. Decisions with thresholds need the second property.
- **Never carry over a metric trick.** In a clinical tool, a constant like the one at 72 hours would be a serious error.

## References

**Solution writeups, by private rank**

- Rank 2, btt_mapping: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/703405) and [notebook](https://www.kaggle.com/code/marcellocarmello/wids-datathon-2026-winning-solution-btt-mapping)
- Rank 3, BTT_Heatwave: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/704743) and [code](https://github.com/Rishik15/WiDs)
- Rank 4, Rishabh Jain: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/698793)
- Rank 8, trcik is all you need: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/703229), [GBSA notebook](https://www.kaggle.com/code/i2nfinit3y/wids-gbsa-training) and [TabM notebook](https://www.kaggle.com/code/i2nfinit3y/wids-tabm-training)
- Rank 11, HippoStatistics: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/704700) and [notebook](https://www.kaggle.com/code/mariagantoi/wids-datathon-2026-4th-place-solution)
- Rank 19, Bob the Builder(s): [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/704124)
- Rank 27, Avoid Boosting the Flames: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/698757)
- Rank 29, Kagglettes: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/704528)
- Rank 40, BTT_Blackline: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/705435)
- Rank 43, William Green: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/696759)
- Rank 58, Lucia Yen: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/704284)
- Rank 385, Rola Islait: [writeup](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/704428)

**Competition pages and announcements**

- [WiDS Global Datathon 2026 on Kaggle](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26): overview, data description, evaluation and [leaderboard](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/leaderboard)
- [WiDS Worldwide: 2026 Global Datathon winners announced](https://www.widsworldwide.org/get-inspired/blog/2026-wids-worldwide-global-datathon-winners-announced/)

**Discussions and public notebooks**

- [Questions about metrics and censoring](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/670444), with host answers
- [Is my model cheating?](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/670430), on the 72-hour slice
- [Perfect 5 km distance threshold](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/672503), with the host reply
- [0.928 with zero data science](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/692448) and its [notebook](https://www.kaggle.com/code/joebenet/no-data-science-involved)
- [The 0.98+ score mystery](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/discussion/683765), with the overfitting warning
- [Tri-Survival Stack notebook](https://www.kaggle.com/code/furqonaryadana/0-9716-tri-survival-stack-distancestratifiedblend)

**Paper**

- Hegde, Naik, Guder and Ghateppagol, [Racing the Fire: Censored Survival Analysis for Wildfire Evacuation Forecasting](https://www.ijert.org/racing-the-fire-censored-survival-analysis-for-wildfire-evacuation-forecasting-ijertv15is080639), IJERT, 2026
