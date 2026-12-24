---
title: "AMP Parkinson's Progression on Kaggle: the protein competition that was won by the appointment calendar"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A solution-by-solution analysis of the 2023 AMP Parkinson's Disease Progression Prediction competition: why 18 teams finished about 6 points clear of the other 1,787, how the visit schedule gave away the control group, how to optimise SMAPE+1 properly, and why 1,195 blood features lost to random noise."
tags: ["kaggle", "learn-from-kaggle", "competition", "tabular", "clinical-data", "disease-progression", "data-leakage", "smape", "lightgbm", "cross-validation", "proteomics", "feature-selection"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** The host asked whether proteins in spinal fluid can predict how Parkinson's disease progresses. The winners, **Connecting dotts… (Dmitry Gordeev and Konstantin Yakovlev), private SMAPE+1 60.042**, ignored every protein value. The signal was in the **appointment calendar**: people seen only once a year were almost certainly healthy controls, and people who came back at month 6 were patients. Eighteen teams scored between 60.04 and 62.51. The next team scored 68.46. The second lever was the metric: SMAPE+1 rewards the prediction that minimises expected percentage error, which is neither the mean nor the median.

![Strip chart of private leaderboard scores: 18 teams between 60.04 and 62.51, an empty band about six points wide, then 1,787 teams from 68.46 upward](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-1.webp)

Most Kaggle leaderboards are smooth. This one, plotted above, has a hole in it. Eighteen teams sit on the left. Then come 5.95 points with nobody in them, and then the other 1,787 teams, most of them packed between 69 and 71. A gap like that is rarely about tuning. One group knew something the other did not.

What they knew has nothing to do with biology, and the same trap can sit in any dataset that follows patients over time.

**Coverage.** I found public writeups for seven of the top ten: ranks 1, 2, 3, 4, 5, 8 and 9. I found none for rank 6 (kz_team), rank 7 (Datrik Intelligence) or rank 10 (Chahhou Mohamed), so this post says nothing about their methods. Several lower ranks also published, and they help explain the edges of the gap.

## 1. The task in five minutes

The Accelerating Medicines Partnership for Parkinson's Disease ran the competition from 16 February to 18 May 2023. It drew 1,805 teams, 2,197 competitors and 40,764 submissions, with USD 60,000 split across three prizes.

Each patient in the study visits a clinic repeatedly over several years. At a visit, two things may happen:

- A clinician scores the **MDS-UPDRS**, the standard Parkinson's rating scale. Part 1 covers non-motor experiences such as mood and sleep, part 2 covers daily activities, part 3 is the motor examination, and part 4 covers complications of treatment. Higher is worse.
- A sample of **cerebrospinal fluid** is taken, and mass spectrometry measures the abundance of proteins and of the peptides that make them up.

The training set has only **248 patients**. Against that, it offers 227 protein features and 968 peptide features, 1,195 columns in all. A supplemental file adds clinical records from people with no fluid samples.

The hidden test set is delivered month by month through an API, so a model cannot look ahead. Whenever a patient gave a sample, you forecast all four parts for that visit and for 6, 12 and 24 months later. That makes 16 numbers per patient per visit.

![A month axis with a patient who visits at months 0, 12, 24 and 36, showing which of the forecasts made at month 0 and month 12 are scored and which are ignored](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-2.webp)

One line on the evaluation page matters more than the rest: **predictions for visits that did not take place are ignored.** The person in the figure comes once a year. When you stand at month 0 and forecast month 6, that forecast is thrown away, because there is no month-6 visit to compare it with. Section 3 shows why this is a clue.

Community probing filled in the rest. Vitaly Kudelya's summary thread reports 384 test patients with no overlap with training, ten possible visit months (0, 6, 12, 18, 24, 36, 48, 60, 72, 84), and a public leaderboard scored on just 50 of those patients.

## 2. SMAPE+1: a metric with a cliff at zero

The metric started as SMAPE, the symmetric mean absolute percentage error. Competitors quickly objected. If the true score is 0 and you predict 0.0001, plain SMAPE gives you 200, the worst possible mark. In March 2023 Kaggle changed it to **SMAPE+1**, which adds 1 to both truth and prediction first. For a true score $A$ and a forecast $F$:

$$\text{error}(A, F) = \frac{200\,|F - A|}{A + F + 2}$$

The change removed the absurd case but kept the character. A few values show it:

| True $A$ | Forecast $F$ | Absolute miss | SMAPE+1 |
| ---: | ---: | ---: | ---: |
| 30 | 36 | 6 | 17.6 |
| 5 | 10 | 5 | 58.8 |
| 0 | 1 | 1 | 66.7 |
| 0 | 6 | 6 | 150.0 |
| 0 | 22 | 22 | 183.3 |

Missing by 6 points costs 17.6 on a sick patient and 150 on a healthy one. So the leaderboard is mostly a test of one skill: **knowing who has a true score at or near zero.**

### A worked example

Take seven people whose true scores are 0, 0, 0, 20, 22, 25 and 28. Three are healthy and four are ill. You must give everyone the same forecast. Which number is best?

![Average SMAPE+1 for every constant prediction from 0 to 40 on the toy scores, with a valley at 0, a hill at 3, and the lowest point at 22](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-3.webp)

| Forecast for everyone | Average SMAPE+1 |
| --- | ---: |
| 0, right for the healthy | 105.3 |
| 3, close to the healthy | 133.6 |
| 14, the rounded mean | 102.5 |
| 20, the median | 86.8 |
| 22, the best constant | 84.9 |

The curve has two valleys with a hill between them. Three consequences follow, and every strong solution dealt with at least one:

1. **Squared-error regression aims at the wrong point.** It targets the mean, which lies in neither valley.
2. **Absolute-error regression is better but still not aligned.** It targets the median, which here is close to the optimum but not on it.
3. **Gradient descent on the metric can get stuck.** From a start near 0, going downhill leads back to 0, even though the better answer is 22.

Now the important part. Look at the errors of the best constant, 22. The three healthy people cost 183.3 each, or 550 points in total. The four ill people together cost only 44.4. **More than 92% of the loss comes from the healthy people.** If somebody tells you who they are, you predict 0 for them and 22 for the rest, and the average falls from 84.9 to 6.3. No amount of better regression can compete with that one bit of information.

## 3. The bit of information: who is a control?

The competition description mentions "normal age-matched control subjects". The data files contain no column that marks them. When a participant asked, the host replied that case and control labels would not be provided. Yet the label was in the data all along, written in the dates.

![Dot grid of visit months for a yearly schedule group and a half-yearly schedule group, with the month 6 and month 18 columns highlighted](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-4.webp)

AmbrosM, who finished 5th, described the discovery best. If you plot the median score for every month, months that are multiples of 12 sit lower than the months between them. Diseases do not improve on anniversaries. A scatter of all 248 patients against their visit months then shows three schedules:

- people seen at months 0, 3, 6, 9 and 12;
- people seen at months 0, 6, 12, 18 and 24;
- people seen at months 0, 12 and 24.

The third group has by far the lowest scores, and part 4, which concerns treatment complications, was rarely recorded for them. The natural reading is that the study protocol called controls in once a year and patients more often. The host never confirmed this, so treat it as a well-supported inference. For the score it makes no difference: **schedule predicts severity**.

### Why the forecast at month 0 is special

At month 0 nobody has a history, so nobody can be sorted. But the scoring rule still leaks something. A forecast for month 6 counts only if the person comes back at month 6, and only the patient-like group does that. So the +6 forecast should be made *as if the person is ill*, even when you have no idea.

Extend the toy example to show the effect. Suppose five of nine people are healthy (true score 0) and four are ill (20, 22, 25, 28). For the +12 forecast all nine return, and the best constant is 0, scoring 81.9. For the +6 forecast only the four ill people return, and the best constant is 22, scoring 11.1. Same people, same moment, opposite answers.

The winners noticed this in their own model output: forecasts from month 0 for 0, 12 and 24 months ahead were consistently *lower* than forecasts for 6 months ahead. As they say themselves, this is logical mathematically and unreasonable clinically.

### The general name for this

Survival analysis has a well-known relative of this problem called **informative censoring**. In a normal survival study, some people leave before the event happens, and we only know they lasted *at least* that long. Standard methods assume the leaving is unrelated to risk. When sicker people leave earlier, the assumption breaks.

Here the same thing happens to visits: the *observation process* depends on the state being measured. The usual name is an **informative visit process**. A model trained on such data learns how the disease behaves and how the clinic behaves, mixed together.

## 4. The solutions, one by one

### Rank 1: Connecting dotts…, 60.042

Dmitry Gordeev and Konstantin Yakovlev averaged two models trained on the same small feature set: visit month, forecast horizon, target month, which UPDRS part is being predicted, whether blood was taken, a flag for the supplemental dataset, flags for visits at months 6, 18 and 48, and a count of earlier visits that were not on a yearly date. The month-6 flag was the most valuable feature.

They reshaped the data so each row is one (patient, visit, horizon, UPDRS part) combination. That gives one model and one target column.

**Model A is the clever one.** Instead of regression, they trained LightGBM as a **classifier over 87 classes**, one for each integer score from 0 to 86. The output is a full probability distribution over scores. Then, for each row, they try all 87 candidates and pick the one with the lowest *expected* SMAPE+1. The two-valley problem disappears, because an exhaustive search cannot get stuck.

Here is an illustrative version of that step, not the team's code:

```python
import numpy as np

def best_forecast(probs):
    """probs[k] = P(true score == k). Return the integer with the lowest expected SMAPE+1."""
    scores = np.arange(len(probs))
    truth, guess = scores[:, None], scores[None, :]
    loss = 200 * np.abs(guess - truth) / (truth + guess + 2)
    expected = probs @ loss          # one expected loss per candidate guess
    return int(expected.argmin()), float(expected.min())

def distribution(samples, n_classes=87):
    return np.bincount(samples, minlength=n_classes) / len(samples)

everyone = distribution([0, 0, 0, 20, 22, 25, 28])
more_controls = distribution([0, 0, 0, 0, 0, 20, 22, 25, 28])
returned_at_6 = distribution([20, 22, 25, 28])

for name, p in [("3 of 7 healthy", everyone),
                ("5 of 9 healthy", more_controls),
                ("came back at 6", returned_at_6)]:
    print(name, best_forecast(p))
```

```console
3 of 7 healthy (22, 84.91610430385941)
5 of 9 healthy (0, 81.88926300037411)
came back at 6 (22, 11.10318253175396)
```

The answer jumps from 22 to 0 as the healthy share grows. It does not slide through the values in between.

**Model B** is a small neural network (64 hidden units in the published notebook) trained for 10 epochs directly on the SMAPE+1 loss. A leaky ReLU on the output stops it from getting stuck at negative predictions. The final answer is the rounded average of both models.

**Validation** was leave-one-patient-out: 248 folds, each holding out one person. It has no random split, so two runs can be compared without fold noise. The submission they chose was also their best private one.

They also tried the blood data. A bag of logistic regressions predicted from the first blood sample whether someone would return at month 6, and forecasts were nudged accordingly. With coefficients tuned on the public leaderboard, this lifted them to 2nd there. They judged it an overfit and used a mild version as their second final submission. It scored about 60.3 against 60.0.

After the deadline, Chris Deotte tried the classification trick on his own models. His XGBoost reached 60.29 private with it and 60.4 with absolute error. On his neural network it improved CV by 0.3 but made the private score 0.1 worse.

### Rank 2: no luck all skill, 60.077

This team of three, writing as Ethan, reached the same conclusion: information about `visit_month` is very useful and protein information is close to useless. Their features were the visit month, the gap since the last visit, and the number of visits so far. They trained only on the ten months that appear in the test set, and found CV tracked the leaderboard much better after that.

Their models were all simple MLPs, and the diversity came from the **shape of the output**. In the published notebook there are four layouts:

| Layout | Outputs per row | What the input must say |
| --- | ---: | --- |
| One number | 1 | which part and which horizon |
| Four parts | 4 | which horizon |
| Four horizons | 4 | which part |
| Everything | 16 | neither |

Blending these is a cheap way to get different errors from the same rows.

Theirs is also one of two published top-ten solutions that kept blood data. Each layout has a second version that takes protein and peptide values as **ratios of the sample total** instead of raw abundances, a sensible guard against samples that simply contained more material. The writeup itself describes the protein part as "little".

### Rank 3: Hajime Tamura, 60.141

Tamura won a solo prize with no conventionally trained model at all. The final predictor is a hand-built table plus small corrections, found by grid search.

![Step chart of the UPDRS part 3 baseline: the patient group climbs from 17 at month 0 to 36 at month 108 while the control group stays at zero](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-5.webp)

**Step 1: group.** Compute each person's smallest gap between visits so far. A gap of 12 months or more means "healthy", 6 or less means "unhealthy". Using the *running minimum* handles a case many people missed: someone who skips month 6 but appears at month 18 is not healthy.

**Step 2: baseline.** Each group gets an integer staircase per UPDRS part. For the patient group, part 3 starts at 17 and gains one point at listed months, reaching 36 at month 108. For the control group, parts 2, 3 and 4 are simply **0**, and part 1 is 2, rising to 3 from month 48.

**Step 3: severity offsets.** Nine labels describe the pattern of sample collection and the blood panel. Each adds or subtracts a small integer. In the published notebook, having a sample at month 6 adds 1 to part 2 and 2 to part 3. Having no sample at month 6 but one at month 18 subtracts 8 from part 3.

Two of the label families do use blood data, but look at *how*. They count how many distinct proteins were detected and how much the peptides changed since the previous sample. A low count of detected proteins was read as more severe. These summarise the panel instead of searching for the right protein among 227, so there are fewer chances to be fooled.

To protect against overfitting, Tamura kept a label only if it helped on both the 248 training patients and the 50 public leaderboard patients. Using the leaderboard as extra validation data is risky in general, but the number of choices here was small. LightGBM on the same features scored worse on the leaderboard and was dropped.

### Rank 4: Chris Deotte, 60.171

Deotte's winning features are the most reusable idea in the competition. For each possible visit month there is one flag with **three** states:

- `1`: we know the person visited in that month;
- `0`: we know the person did not;
- `-1`: we cannot know yet.

The third state is the point. If you stand at month 12 and forecast month 36, you do not know whether the person will attend at month 24. Encoding that as 0 would tell the model "did not attend", which is a statement about health.

![Cell grid showing one training row at month 24 turned into four rows with progressively more visit flags hidden](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-6.webp)

To train honestly, every row must look the way it would at forecast time. So each clinical record becomes up to four training rows, one per horizon, all with the same target but with different amounts of the past revealed. Rows whose starting month does not correspond to a real visit are not created. This cures a very common bug: building features from a patient's *full* history and then predicting the middle of it.

With 11 inputs (target month plus ten flags) a single cuML support vector regressor scored 60.5 private, which would have been good for gold. The final submission was an MLP with 10 hidden layers of 24 units, no dropout and no batch norm, trained with mean absolute error: CV 55.0, public 54.9, private 60.1. Predictions were snapped to integers. He used only the main clinical file, not the supplemental one.

### Rank 5: AmbrosM, 60.184

This is the smallest model in the top ten: **two features**, the group and the month being predicted.

- At month 0 the group is unknown, so predict one constant per part, chosen to minimise SMAPE+1.
- For patients, fit a straight line in time, optimised directly on SMAPE+1. The loss is not convex, so the notebook gives the optimiser bounds and a starting point.
- For controls, fit an **isotonic regression**, a step function that may only rise. The logic is that symptoms worsen with age even in healthy people, but we should not assume a straight line.

Group membership is updated as the API moves forward. The rule fits in a few lines:

```python
def update_group(group, visit_month):
    """Any off-anniversary visit marks a patient, permanently."""
    if visit_month % 12 != 0 or group == "ill":
        return "ill"
    if visit_month >= 12:
        return "healthy"
    return "unknown"

for schedule in ([0, 12, 24], [0, 6, 12], [0, 12, 18]):
    group = "unknown"
    history = []
    for month in schedule:
        group = update_group(group, month)
        history.append(group)
    print(schedule, history)
```

```console
[0, 12, 24] ['unknown', 'healthy', 'healthy']
[0, 6, 12] ['unknown', 'ill', 'ill']
[0, 12, 18] ['unknown', 'healthy', 'ill']
```

The third schedule is Tamura's special case, and the rule corrects itself when month 18 arrives. The notebook records a CV of 53.68.

AmbrosM's second submission added proteins. It had a *better* CV and a worse public score, 55.3 against 54.7. On the private set the simple model won here too, 60.18 against 60.4. The writeup adds a fair caution: failing to find a link between proteins and symptoms in this data does not mean that no link exists.

### Rank 8: all luck no skill, 60.313

Joseph Zhou's team called their post "one trick to win the gold", and the trick is the minimum gap between visits. The clinical and supplemental files together contain minimum gaps of 3, 5, 6, 12 and 36 months. Gaps of 3, 6 and 36 had clearly higher scores, 12 had clearly lower ones, and 5 looked abnormal and was dropped. They mapped 3 and 36 onto 6, which left two clean groups.

Each group then got a **piecewise-linear trend** with a bend at month 60, rounded to integers and fitted separately per group on SMAPE. For part 4, months before 60 are treated as month 60, which makes the early forecast flat. For the first API step, where no gap exists yet, they fitted a separate set of coefficients on everyone. They report that finding the two groups is enough for 60.1 to 60.7 on the private board.

### Rank 9: Makotu, 60.536

Makotu also split patients by rule: nobody with a visit at month 6 or 18 counts as healthy. The next step is specific to this solution. **The healthy patients were removed from the training data** before fitting the trend for everyone else, since they stay low regardless of time and would only drag the curve down. Healthy people got their own trend table.

The trend for the rest was a weighted blend of a linear model based on AmbrosM's public notebook and two CatBoost regressors, one with Huber loss and one with absolute error. Supplemental data was used, minus records at month 5 and patients who only had month 0.

The two final submissions make a clean natural experiment:

| Submission | CV | Public | Private |
| --- | ---: | ---: | ---: |
| Visit month and groups only | 54.41 | 54.4 | **60.5** |
| Same, plus a protein model | **54.02** | 54.9 | 61.2 |

The protein model won in cross-validation by about 0.4 and lost on 334 unseen patients by 0.7.

## 5. What the seven have in common

![Matrix of seven techniques against ranks 1 to 10, with ranks 6, 7 and 10 marked as having no writeup](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-8.webp)

All seven used the visit schedule. They split into two camps on *how*. Ranks 3, 5, 8 and 9 wrote the two-group rule by hand and fitted something tiny inside each group. Ranks 1, 2 and 4 handed visit flags to a flexible model and let it find the groups. The first camp needs the analyst to be right about the rule. The second needs correctly masked training rows. Both work: the best of each camp are 0.1 apart.

Also shared by all seven: **integer outputs**. UPDRS scores are whole numbers, and near zero the gap between 0 and 0.4 is expensive. Rank 1 found that rounding improved every model they tried.

The model family hardly mattered: trees, MLPs, straight lines and a lookup table all landed between 60.0 and 60.6.

### Teams at the edge of the gap

The remaining writeups show what it took to cross.

- **Rank 12 ([Win]Kinakomochi vs Sophia, 60.932)** grouped people by whether *medication information* was ever recorded, then trained LightGBM to predict that group from visit and protein data. Above 0.75 probability a person got the medicated trend, below 0.15 the unmedicated one, and otherwise a general trend. It is a softer route to the same split.
- **Rank 13 (Fnoa, 60.936)** trained 16 LightGBM models, one per part and horizon, on visit month, number of earlier visits and the relation between the two. That alone scored 60.3 private. Adding selected proteins with noise injection improved CV from about 54.57 to 53.46 and worsened private to 60.9.
- **Rank 18 (Eran Aharonovich, 62.514)** stacked models with visit counts, visit frequency and many protein features. This is the last team before the gap, and it had been 144th in public.
- **Rank 21 (Elias, 69.143)** is on the wrong side, and is the most instructive of all. This model *did* use the schedule, through a count of visits so far. My reading is that a count blurs the clue. It says little until it is compared with the month, while the direct question "was there a visit at month 6?" takes one split.

## 6. Why 1,195 blood features lost

It would be easy to conclude that the proteins contain nothing. The evidence supports something narrower: **with 248 patients, no one could tell protein signal from luck.**

Deotte ran the experiment that shows this. He created 1,000 columns of random numbers and ran forward feature selection on them. The random columns improved grouped cross-validation as much as the real proteins and peptides did.

Cross-validation is supposed to prevent this, so I reproduced the effect in a small simulation with 248 patients, a target that is pure noise, and 1,000 pure-noise columns. At each step I added the column that most improved 5-fold CV, then also measured the error on 5,000 fresh patients.

![Two diverging lines as random columns are selected: cross-validated error falls by 16.2 percent while error on fresh patients rises by 13.3 percent](/imgs/blogs/kaggle-amp-parkinsons-progression-solutions-7.webp)

After ten random columns, cross-validated error looks **16.2% better**. Error on fresh patients is **13.3% worse**. The folds are honest, but the *choice* of columns saw all of them. When you try 1,000 candidates and keep the best, you keep the ones that fit the accidents of these particular 248 people, in every fold at once.

Yakovlev published a companion notebook making the same point with the real proteins. A set of selected blood features predicts the month-6 visit nicely under any number of folds from 2 to 10, and the notebook's own comments call the result fake. The only real check is patients who played no part in the selection.

Now look back at how often this appeared in the final results:

- Rank 5: proteins improved CV, worsened public, and the simple model won.
- Rank 9: proteins improved CV by 0.4, and lost 0.7 in private.
- Rank 13: proteins improved CV by about 1.1, and lost 0.6 in private.
- Rank 29 (Kevin Liu) tested proteins one by one, in groups and in ratios. The better the combination looked in CV, the worse it did in private. A public model of plain medians, private 69.8, beat all of the simple protein adjustments.

There is one careful counterexample. Giba, in a post titled "Top 89", ignored the schedule on purpose and bagged support vector regressors over visit month and 200 standardised peptides, averaging many random patient splits. He reports a gain of about 0.3 in both CV and leaderboard over his baseline. Heavy averaging and no column selection is the right way to look for a weak signal. The size of the gain also shows how weak it is.

## 7. The leaderboard: small public set, large hidden effect

The public score used 50 patients, and the shake-up shows it. The team that was 4th in public finished 1,190th. The team that was 9th finished 1,376th. Yet of the 18 teams above the gap, 15 had also been in the public top 18. For people holding the real signal, even a noisy leaderboard was informative.

Compare how visible the signal was in each phase:

| | Public | Private |
| --- | ---: | ---: |
| Rank 1 | 53.106 | 60.042 |
| Rank 19, first below the gap | 56.082 | 68.461 |
| Difference | 2.976 | 8.419 |

In public, the schedule looked like a 3-point advantage. In private it was worth more than 8. One plausible explanation is a larger share of controls among the 334 private patients. The host has not published the split, so that is my inference.

On choosing final submissions, the writeups agree quite well:

- Prefer a change that improves CV **and** the leaderboard. Ranks 3 and 9 both used that filter.
- When CV rises and the leaderboard falls after adding many candidate features, suspect the selection step first.
- Use the two slots for two different *beliefs*. Ranks 1, 5 and 9 each paired a schedule-only model with a protein-assisted one. Rank 13 relied on CV for both and regretted it.

For more on how metrics and small public sets create this kind of movement, see the post on [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups). For the basics of grouped validation on tables, see [tabular data done right](/blog/machine-learning/traditional-machine-learning/tabular-data-done-right), and for the winner's tree model, the [LightGBM deep dive](/blog/machine-learning/traditional-machine-learning/lightgbm-deep-dive).

## 8. Was it cheating?

No. The dates were in the files, the rules allowed them, and the winners explained openly what they had done.

The winning models do not predict Parkinson's progression from biology. They detect which arm of a study a person belongs to, then apply an average curve. In a real clinic this is useless: whoever sets the appointment schedule already knows whether the person has Parkinson's.

The competition could have been designed to avoid it. Three changes would probably have done so: provide the control label openly, so it stops being a secret worth finding; score patients and controls separately; or report the gain over a baseline that already knows the schedule. **Before crediting an expensive measurement, check what the cheap metadata can do alone.**

## 9. What carries over to progression-risk problems

These lessons come only from this competition, but they apply to many problems where people are followed over time and the question is who will get worse.

**Audit the observation process before the measurements.** For each person, tabulate when they were seen, how often, which tests were ordered and which fields are blank. Fit a model on that table alone. If it performs well, you have found either a leak or a clinician's judgement, and you need to know which.

**Give "not known yet" its own value.** Deotte's `-1` belongs in any forecasting table. Mixing "did not happen" with "has not happened yet" is the tabular version of ignoring censoring.

**Rebuild each training row as it would look at prediction time.** One record can become several rows with different amounts of history. Then check that no feature uses anything later than the forecast date.

**Predict a distribution, then decide.** Rank 1's split between *what might happen* and *what number should I submit* works for any metric. If the metric changes, only the last step changes. That includes ranking metrics such as the concordance index, where only the order of the risks matters and rounding would be harmful because it creates ties.

**Count candidates, not just features.** A final model with 10 inputs chosen from 1,195 carries the risk of 1,195. Put selection inside the folds, add random columns as a control, and keep only features that beat them.

**Start with the smallest model that contains your idea.** A two-feature model came 5th out of 1,805 teams. When the idea is missing, 1,787 leaderboard entries suggest that a bigger model cannot make up for it.

## References

Competition pages:

- [AMP Parkinson's Disease Progression Prediction: overview, data, evaluation and rules](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction)
- [Final leaderboard](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/leaderboard)

Top-ten writeups and code:

- Rank 1, Connecting dotts…: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411505), [notebook](https://www.kaggle.com/code/dott1718/1st-place-solution), [blood randomness notebook](https://www.kaggle.com/code/kyakovlev/amp-blood-randomness), [H2O.ai interview post](https://h2o.ai/blog/2023/winners-insight-navigating-the-parkinsons-disease-prediction-challenge-with-ai/)
- Rank 2, no luck all skill: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/418143), [notebook](https://www.kaggle.com/code/dc5e964768ef56302a32/2nd-solution)
- Rank 3, Hajime Tamura: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411546), [notebook](https://www.kaggle.com/code/thajime/amp-pdpp-3rd-place-solution), [simplified notebook](https://www.kaggle.com/code/thajime/amp-pdpp-3rd-place-solution-simple)
- Rank 4, Chris Deotte: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411398), [notebook](https://www.kaggle.com/code/cdeotte/4th-place-solution-public-54-9-private-60-1)
- Rank 5, AmbrosM: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411388), [notebook](https://www.kaggle.com/code/ambrosm/pdpp-linear-and-isotonic-groups)
- Rank 8, all luck no skill: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411395)
- Rank 9, Makotu: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411380), [notebook](https://www.kaggle.com/code/mhyodo/amp-last-submit-v1)
- Ranks 6, 7 and 10: no public writeup found.

Other solutions discussed:

- Rank 12: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411394)
- Rank 13, Fnoa: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411436)
- Rank 18, Eran Aharonovich: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411410)
- Rank 21, Elias: [writeup](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411396)
- Rank 29, Kevin Liu: [writeup and experiments](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411425)
- Giba: [non-leaky solution](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/411561)

Background threads:

- [SMAPE: a good evaluation metric?](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/390682)
- [Is the metric really SMAPE+1?](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/396579)
- [Summary of facts about the test dataset](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/403045)
- [Control subjects in training](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/390028)
- [Which samples are normal controls?](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/discussion/393855)
