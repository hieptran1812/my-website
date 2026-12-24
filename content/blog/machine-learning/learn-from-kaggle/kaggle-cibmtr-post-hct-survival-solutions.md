---
title: "Kaggle CIBMTR Post-HCT Survival: how the top 10 split one risk score into two models"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A solution-by-solution reading of Kaggle's 2025 CIBMTR transplant survival competition: censoring and the stratified C-index from scratch, the event-times-rank split that at least nine of the top ten teams used, and why the winners' different formulas are mostly the same formula."
tags: ["kaggle", "learn-from-kaggle", "competition", "survival-analysis", "concordance-index", "tabular", "gradient-boosting", "ensembling", "fairness", "healthcare"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** CIBMTR's Kaggle competition (December 2024 to March 2025, 3,325 teams, a USD 50,000 prize pool) asked for one risk score per transplant patient, graded by a concordance index computed inside six race groups and then docked for the spread between them. At least nine of the top ten teams found the same move: train one model for *whether* an event happens, a second for *how early it happens if it does*, and merge the two with a formula. A single LightGBM pair built this way scored 0.69793 on the private board, enough for 8th place. The merge formulas look different from team to team, but with some algebra several of them collapse into $p\,(r + S)$, where the constant $S$ can be computed from the event rate. **The lesson:** when a metric grades two skills with one number, model the skills separately and do the arithmetic yourself.

![Scorecard of techniques used by the top ten teams](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-8.webp)

The grid above is the whole competition on one page. The top two rows are full for every team we know anything about. Everything below them is variation.

Ranks 1, 2, 3, 4, 5, 6 and 9 published writeups. Ranks 7 and 10 left short forum comments that confirm their approach but not their details. I found nothing public about the method behind rank 8, so it stays a question mark. Ranks 11, 12, 15, 16 and 17 also published and serve as contrast.

## The task: rank patients by risk after a transplant

An allogeneic hematopoietic cell transplant replaces a patient's blood-forming stem cells with a donor's. It can cure blood cancers, but the disease can return, or complications can kill.

CIBMTR, the transplant registry that hosted the competition, supplied 28,800 training rows with patient, donor and treatment variables: ages, disease type, tissue-matching (HLA) counts, conditioning regimen and so on. The hidden test set was about the same size. Submissions were offline notebooks with a nine-hour limit.

The target came as two columns:

- `efs_time`: a time in months.
- `efs`: 1 if an event was observed at that time, 0 if the patient was still event-free when last seen.

Despite the name (event-free survival), 1 is the bad outcome.

Two facts about the data shaped the outcome. First, race groups were balanced by design, with roughly 4,800 training rows each, which no real registry would show. Second, the rows were **synthetic**. The hosts trained SurvivalGAN, a generative model for survival data, on real CIBMTR records and released its samples. The seams showed: AmbrosM's exploratory notebook found that one patient age, 0.044 years, appears 1,005 times, while no other age appears more than six times. The second-place team read the SurvivalGAN paper and got its main idea from it.

## Censoring: knowing only half of the answer

Picture a marathon where the organisers go home after four hours. For runners who finished, you have an exact time. For the rest, you know only "more than four hours". Dropping them loses information, and recording "four hours" is false.

That is **right censoring**. A row with `efs = 0` and `efs_time = 30` does not say the patient relapsed at month 30. It says nothing had happened *by* month 30.

![Six toy patients on a timeline, three with events and three censored](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-1.webp)

Take the six toy patients in the figure. A, B and D had events at months 2, 5 and 9. C was censored at month 4, E at 30 and F at 40. C is the awkward one: they vanish from the record early, so we know almost nothing about them.

The classical way to use such rows is the **Kaplan–Meier estimator**. Walk through time, and at each event multiply the survival estimate by the fraction of at-risk patients who got through:

| Month | What happens | At risk | Survival estimate |
|---|---|---|---|
| 2 | A has an event | 6 | $5/6 = 0.833$ |
| 4 | C is censored | 5 | unchanged, 0.833 |
| 5 | B has an event | 4 | $0.833 \times 3/4 = 0.625$ |
| 9 | D has an event | 3 | $0.625 \times 2/3 = 0.417$ |

C never lowers the curve directly. C only leaves the denominator, so B's event counts as one in four rather than one in five.

Kaplan–Meier matters here because most public notebooks used it, or its cousin the Nelson–Aalen cumulative hazard, to squash `efs` and `efs_time` into one regression target. Each patient's target became the population's survival at that patient's time, and then any off-the-shelf regressor could fit it. Convenient and popular, but one 15th-place experiment put a single XGBoost of this kind at 0.688 private, about 0.01 short of the podium.

## The C-index, worked by hand

You cannot compute squared error against "more than 30 months". You can still ask a weaker question about *pairs*: of these two patients, who had the event first?

The **concordance index** is the fraction of answerable pairs that your risk scores put in the right order:

$$
C = \frac{\#\{\text{comparable pairs where the earlier event has the higher risk}\}}{\#\{\text{comparable pairs}\}}
$$

A pair is comparable only if the earlier of the two times is an observed event. If the earlier time is a censoring, we never learn who came first. Ties in predicted risk count one half. A coin flip scores 0.5 and a perfect ranking scores 1.

![Grid of the 15 patient pairs marked correct, wrong or not comparable](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-2.webp)

Suppose a model assigns our six patients risks of A 0.90, B 0.50, C 0.70, D 0.60, E 0.55 and F 0.20. There are 15 pairs.

- **A** (month 2) is comparable with all five others and outranks them all: 5 of 5.
- **B** (month 5) is comparable with D, E and F, but not C, who disappeared at month 4. B's risk of 0.50 beats only F: 1 of 3.
- **D** (month 9) is comparable with E and F and beats both: 2 of 2.
- **C, E and F** are censored, so they never open a pair.

That gives $C = 8/10 = 0.80$. Five of the 15 pairs told us nothing.

Now split those ten pairs by type. Three pairs are **event against event** (A-B, A-D, B-D), and we got 2 of 3. Seven are **event against censored**, and we got 6 of 7. The first type asks "who fails sooner?" The second asks "who fails at all?"

### The stratified version

CIBMTR did not want a model that is accurate on average and poor for one group. So the metric computes $C$ separately inside each of the six race groups, then takes the mean minus the standard deviation:

$$
\text{score} = \operatorname{mean}(C_1, \dots, C_6) - \operatorname{std}(C_1, \dots, C_6)
$$

![Per-group C-index bars with mean and standard deviation](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-3.webp)

Here is a real case. A participant posted per-group results for one XGBoost model: 0.6929, 0.7039, 0.6872, 0.6969, 0.6858 and 0.6876. The mean is 0.6924 and the population standard deviation is 0.0064, so the score is 0.6860. The best-served group in that run was Asian patients at 0.7039, about 0.018 above the worst.

This penalty has a loophole. Lower that 0.7039 by 0.010 and leave every other group alone: the mean falls to 0.6907, the standard deviation shrinks to 0.0041, and the score *rises* to 0.6866. Nobody is better served and one group is worse served, yet the number goes up. Several teams noticed, and we will come back to what it cost them.

## Two jobs inside one number

Say a fraction $e$ of patients have events, and, as a simplification, that censored patients all outlast them. Counting pairs, event-against-event pairs make up

$$
\frac{e^2/2}{e^2/2 + e(1-e)}
$$

of the comparable ones. With $e = 0.54$, that is $0.1458 / 0.3942 = 37\%$. The other 63% are event against censored.

So the C-index here is roughly 63% a classifier's AUC on `efs`, and 37% a ranking score among patients who have events. Rank 7, Sergey Bryansky, made this decomposition in a forum post at the close, and showed that moving a single target-transformation parameter trades one part against the other.

The trouble is that the two jobs want different orderings. Ordering patients purely by event probability ignores timing. Ordering them purely by expected timing puts a patient with a 10% chance of a very early event above one with a 90% chance of a late one.

![Events-only C-index against full score for four models from the 15th-place writeup](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-4.webp)

The 15th-place writeup, by tamryow, has the cleanest measurement of this. A model trained only on event rows reached 0.745 on event-against-event pairs, but 0.561 overall. A model trained on all rows had the opposite profile: 0.597 and 0.686. Neither is good. Combining them took the overall score to 0.694 while keeping 0.680 on event pairs.

## The merge: score = p(r + S)

Here is the common pattern. Train a classifier for

- $p$: the probability that this patient has an event,

and a regressor for

- $r$: *if* they have an event, how early it comes, as a rank from 0 (last) to 1 (first).

Then merge. The question is how. Multiplying, $p \times r$, is the obvious guess, and second place did something close to it. But there is a more principled answer, and both 4th place (Herra Huu) and 5th place (Robert Hatch) derived it from the metric. The version below is my own compact restatement.

Imagine our patient meets a random opponent. If our patient has an event at rank $r$, they rightly outrank every censored patient (a fraction $1-e$) and every later event ($e\,r$), and rightly rank below every earlier event ($e(1-r)$). Their net margin is $(1-e) + e(2r-1)$. If they have no event, they should rank below all events, for a net margin of $-e$. Weight the two cases by $p$ and $1-p$, then simplify:

$$
\text{expected margin} = 2e\left[\,p\,(r + S)\,\right] - e, \qquad S = \frac{1-e}{2e}
$$

Only the bracket affects the ranking. So the risk score is $p\,(r+S)$, and $S$ is the credit you get for having an event at all, whenever it comes.

This checks out against the writeups in a pleasing way. Hatch reports the constant as about 0.42456, derived from the training distribution. Solve $S = 0.42456$ for $e$ and you get 0.541, an event share of 54%, which fits AmbrosM's remark that only about half the rows have a known event time.

### The published formulas are cousins

Once you have that form, the writeups start to rhyme. The algebra in the right-hand column is mine, not the teams':

| Rank | Published merge | Rearranged |
|---|---|---|
| 2 | $p \cdot \sigma(-\text{predicted time})$ | $p\,(r + 0)$, with $r$ on a sigmoid scale |
| 3 | $p\,t + 1.35\,(1-p)$, with $t = 1-r$, low = risky | same order as $p\,(r + 0.35)$ |
| 4 | expected rank, per race group | same order as $p\,(r + S)$, $S$ set per group |
| 5 | $p\,r - (1-p)\,0.425$ | same order as $p\,(r + 0.425)$ |

Check the third row: $p(1-r) + 1.35 - 1.35p = 1.35 - p\,(r + 0.35)$. That team found 1.35 by tuning on cross-validation, not by deriving it. They landed close to the constant that Hatch computed on paper. Two independent routes to similar numbers suggest that the structure is real.

### What the constant does

![Iso-risk curves for S equal to 0 and 0.425 with two patients](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-5.webp)

Patient X has $p = 0.6$ and $r = 0.7$. Patient Y has $p = 0.8$ and $r = 0.5$: likelier to have an event, but later.

With plain multiplication, X scores 0.42 and Y scores 0.40, so X is riskier. With $S = 0.425$, X scores $0.6 \times 1.125 = 0.675$ and Y scores $0.8 \times 0.925 = 0.74$. The order flips. Most pairs test whether an event happens at all, so the second order is the better bet.

You can watch the trade-off in a toy simulation. Nothing here is competition data or a team's code. It gives us the *true* $p$ and $r$ for each patient, so any difference comes only from the merge.

```python
import numpy as np

def c_index(time, event, risk):
    i = event == 1                          # only an event can open a pair
    known = time[i][:, None] < time[None, :]
    diff = risk[i][:, None] - risk[None, :]
    return ((diff > 0) + 0.5 * (diff == 0))[known].mean()

rng = np.random.default_rng(0)
n = 5000
a, b = rng.normal(size=(2, n))              # two independent patient traits
p = 1 / (1 + np.exp(-(0.2 + a)))            # true chance of an event
m = 0.3 * a + b                             # true tendency to fail early
r = m.argsort().argsort() / n               # that tendency as a 0-1 rank
event = (rng.random(n) < p).astype(int)
early = (-m + rng.normal(size=n)).argsort().argsort() / n * 12
time = np.where(event == 1, early, 12 + 60 * rng.random(n))

ev = event == 1
e = event.mean()
S = (1 - e) / (2 * e)
print(f"event share {e:.3f}, derived S {S:.3f}")
for name, risk in [("p only", p), ("r only", r), ("p*r", p * r),
                   ("p*(r+0.35)", p * (r + 0.35)), ("p*(r+S)", p * (r + S)),
                   ("p*(r+0.8)", p * (r + 0.8)), ("p*(r+5)", p * (r + 5))]:
    print(f"{name:11s} all {c_index(time, event, risk):.3f}"
          f"  events only {c_index(time[ev], event[ev], risk[ev]):.3f}")
```

```console
event share 0.534, derived S 0.437
p only      all 0.678  events only 0.558
r only      all 0.642  events only 0.756
p*r         all 0.688  events only 0.724
p*(r+0.35)  all 0.702  events only 0.696
p*(r+S)     all 0.703  events only 0.689
p*(r+0.8)   all 0.704  events only 0.668
p*(r+5)     all 0.690  events only 0.594
```

Each model alone is weak. The merge gains about 0.025 over the classifier. The optimum is flat: anything from 0.35 to 0.8 lands within 0.002, with 0.8 slightly ahead of the derived value. The derivation is a very good starting point rather than an exact optimum, because expected margin against an average opponent is not quite the same as winning the most pairs.

### Why does splitting beat one good target?

Here is a puzzle the writeups do not settle. Suppose you train a single regressor on one combined target: events get their rank $r$, censored rows get $-S$. A perfect squared-error model predicts the average, which is $p\,r - (1-p)\,S$. That is Hatch's formula. In theory, then, one model with the right target already gives you the merged score.

In practice it did not. My reading is that the gain comes from estimation:

1. **Each job gets its own loss.** Log loss for a yes/no question, and squared error on a tidy rank for the other.
2. **Each job gets its own capacity.** The winner's best XGBoost and LightGBM depth for classification was 2, which they called nearly unheard of. The 6th-place notebook uses 4 leaves for its XGBoost classifier and 49 for its regressor. One combined model has to compromise.
3. **The timing model can ignore noise.** It never has to explain censored times, which say little about risk.
4. **The merge can be tuned after training**, cheaply, on out-of-fold predictions.

## The top ten, one at a time

![Private scores of single models and ensembles against the 10th-place line](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-6.webp)

| Rank | Team | Private | Public rank | Distinguishing idea |
|---|---|---|---|---|
| 1 | minerppdy | 0.70127 | 1 | 27 classifier-regressor pairs, each merged separately |
| 2 | agalar | 0.70038 | 2 | Read the generator's paper; `efs` as an input |
| 3 | SurvivalHorror | 0.69937 | 4 | Dozens of CV seeds; timing trained with cross-entropy |
| 4 | Herra Huu | 0.69928 | 3 | Expected-rank formula, computed per race group |
| 5 | Robert Hatch | 0.69881 | 38 | Same formula, 42 models, logits stretched |
| 6 | Aleksandr Timofeev | 0.69873 | 33 | Learned merge, trained on the metric itself |
| 7 | Sergey Bryansky | 0.69807 | 18 | Comments only: classification and ranking solved apart |
| 8 | Andrey Chankin | 0.69753 | 12 | No public description found |
| 9 | uedakeishi | 0.69743 | 27 | Split added two days before the deadline |
| 10 | hyd | 0.69722 | 792 | Comments only: LightGBM and a neural net, no ranker |

### 1st: minerppdy, merge first, then ensemble

The winner led the public board and the private one. The classifier side had nine models: XGBoost, LightGBM, CatBoost, a plain neural net, TabM (a neural net that imitates an ensemble cheaply), a graph network over each patient's 25 nearest neighbours, and pairwise-ranking versions of the three neural models. Their AUCs sat in a narrow band, 0.7586 to 0.7617.

The regressor side was three boosted-tree models. Neural nets did not work well there for this participant.

The best trick is in the regressor's training. The obvious plan is event rows only. But the winner noticed that such a model also predicted `efs_time` for *censored* rows surprisingly well, which should not happen if censoring times are arbitrary. The guess was that the synthetic generator had left similar patterns in both. So all rows went in, with `efs` as an input feature, event rows weighted 0.6 to 0.4, and `efs = 1` set for everyone at prediction time. The regressors reached about 0.77 on event pairs.

The merge is smooth and more flexible than ours. With $x$ the probability of *no* event and $y$ the predicted time, both scaled to 0–1, it computes $(1-c\,y^b)\,x^a + c\,y^b$, a survival score with $a$, $b$ and $c$ tuned by Optuna. The published values are 2.96, 1.77 and 0.52.

Most people would blend all classifiers, blend all regressors, and merge once. The winner merged each of the 27 classifier-regressor pairs separately, then blended the 27 results. Weights were restricted to 0.1 to 1 rather than 0 to 1, so no model could be dropped or take over, which acts as regularisation. Single pairs scored 0.691 to 0.695 in cross-validation, and the blend about 0.6965.

### 2nd: agalar, read how the data was made

This five-person team asked where the rows came from. SurvivalGAN's time regressor is trained on features *plus* the event label. So the data was generated in two steps, first the event and then a time given the event, and they modelled it in the same two steps.

Their timing models (XGBoost and a histogram-based booster) take `efs` as an input, set to 1 at test time: the same trick as the winner, reached from the paper rather than from an odd correlation. The classifiers were RealMLP, a histogram booster and CatBoost, with no feature engineering. Risk is the event probability times a sigmoid of the negated time prediction.

A second pipeline trains a neural net on a soft version of the C-index. For every event, it looks at everyone who lasted longer and pushes their risk below through a `tanh` of the difference. An auxiliary event-classification loss steadies it. The inference notebook blends ranks, 80% main pipeline and 20% this network.

Their appendix is the most instructive table in the forum. They handed the same two-model split to AutoGluon, an automated ML library, and got private scores of 0.697, 0.698 and 0.699 at its medium, high and best settings. Every one of those was in the gold zone.

### 3rd: SurvivalHorror, distrust a single split

Third place built three parts: a classifier, a regressor for events, and a small regressor for censored rows. The last barely mattered. Censored targets were squeezed into 1.345 to 1.355, and for the neural nets they were collapsed to the constant 1.35.

Two choices stand out. First, event ranks were computed within each race group and scaled to 0–1, which let them train the regressors with binary cross-entropy instead of squared error. They found it clearly better. Second, they removed up to about 1,000 event rows with the largest errors from the regression training folds, never from validation. The same cleaning *hurt* the classifier: its AUC improved while its log loss got worse, a sign that it had grown overconfident.

Their validation was the most careful of the ten. They used four folds, because the public test was 25% of the total, repeated over 20 to 100 random seeds. That let them simulate public and private scores for every experiment. The final blend was fitted on 20 sets of out-of-fold predictions at once.

### 4th: Herra Huu, write down the perfect answer first

This solo competitor began by describing a perfect submission: all event-free patients at the bottom in any order, then events sorted by time. Directly optimising that needs a smoothed loss, which they had found unstable in the past. So they predicted the two ingredients and computed the *expected rank*:

$$
\text{risk} = (1-p)\,\frac{s_0}{2} + p\,\bigl(s_0 + (1-s_0)\,r\bigr)
$$

Here $s_0$ is the predicted event-free share within the patient's race group. An event-free patient lands, on average, in the middle of the bottom block. A patient with an event sits above the block at a height set by $r$. Substitute $s_0 = 1 - e$ and you recover $p\,(r+S)$.

The metric ranks within groups, so using each group's own event rate is a sensible touch.

A patient censored early is only weak evidence of "no event", so negative rows in the classifier are weighted by the Kaplan–Meier probability of an event by that time: close to 0 for someone who vanished in month 1, and 1 for the longest follow-up. And ranks go through the inverse normal curve before regression, then back.

Without bagging, this participant's single-algorithm versions scored 0.69636 (TabM) to 0.69793 (LightGBM). The LightGBM version trained in five minutes and would have placed 8th.

### 5th: Robert Hatch, 1,780 targets later

Hatch first tried the other road at scale: a grid of 1,780 LightGBM models over variations of a Nelson–Aalen target. The best were the extremes, a clue that no single target was doing both jobs. The two-model version arrived 11 days before the deadline.

Hatch's "event" label is slightly different. Since a few patients have late events or early censoring, the classifier predicts whether time falls below 13.326 months, the cutoff that misplaces the fewest rows (about 460, or 2%). The timing model learns ranks spread from 0.03 to 0.97 and converted to logits, which emphasises the extremes.

The final trick is post-processing. Both models' logits are multiplied by 1.5 before the merge, which spreads out predictions near the ends. It began as a bug that improved cross-validation. A larger multiplier helped validation but not the public board, so Hatch backed off, and called the result a "winning gamble". Treat it as a lead, not a law.

Greedy selection kept 42 models from a pool of well over a thousand.

### 6th: Aleksandr Timofeev, learn the merge

Rather than derive a formula, sixth place fitted one. The inputs are $p$, the predicted time $t$, their squares and product, and the risk score of a separate TabM. A single linear layer combines them, trained on out-of-fold predictions from 20 folds and five seeds.

The loss is the point. It is the competition metric itself, with the hard "is this pair in order?" step replaced by a sigmoid, computed per race group, as mean minus standard deviation. The TabM uses the same loss, with large batches of 4,800 so that each group has enough pairs. This is the only top-ten writeup I found that puts the fairness penalty directly into training.

The learned weights include $-0.79\,p\,t$: a likely event counts for less if it is expected late. Gradient descent found the interaction that others wrote by hand.

### 7th to 10th: what we can and cannot say

**7th, Sergey Bryansky**, commented under both the first- and second-place posts that they had taken the same approach, solving the two tasks independently and then combining them. Stacking with event probabilities, they added, always overfitted. Models and formula were not described.

**8th, Andrey Chankin.** Hatch counted "at least top 7" using the split. Nothing public says whether 8th did.

**9th, uedakeishi**, shared one diagram. Boosted trees are trained only on patients with an event before 24 months, using three different survival targets (Cox, Breslow–Fleming–Harrington and Kaplan–Meier). Their outputs are multiplied by the event probability from two XGBoost classifiers. A parallel branch has two networks with pairwise ranking loss on all patients, bumped up when a classifier says "event". Everything is averaged by rank. The key step came two days before the deadline and earned a first gold medal.

**10th, hyd**, called the solution "not special": a classifier plus a regressor on event rows, using only LightGBM and a neural net, fixed by a last-hours bug repair. Public rank 792, private rank 10.

## Just outside: large ensembles without the clean split

- **11th** blended two members' pipelines: pairwise-loss networks plus ten boosted trees on Kaplan–Meier, Nelson–Aalen and Cox targets, with sample weights by race group.
- **12th** stacked 98 base models through ridge regression, hill climbing and AutoGluon, then corrected the result with a classifier.
- **15th** stacked 30 boosted-tree models twice, then combined all-data and events-only models with a threshold. This is a hard-edged version of the same split.
- **16th and 17th** blended several target types, with classifiers as post-processing.

The popular public trick, adding a constant when a classifier says "event", is a crude $S$ applied by step function. It helps, but a patient at 0.51 gets the full bonus and one at 0.49 gets nothing.

The gap between 11th (0.69607) and 1st (0.70127) is 0.0052. The gap between 11th and 100th (0.69353) is half that. Ninety-eight models stacked with great care scored lower than one LightGBM pair with the right formula.

## The shake-up, and the fairness hack that backfired

![Public to private rank changes for the top ten plus one contrast](/imgs/blogs/kaggle-cibmtr-post-hct-survival-solutions-7.webp)

Of the top 50 teams on the public board, I count 20 that stayed in the private top 50, and 11 that fell below rank 500. Yet the top four only reshuffled among themselves. A real advantage survives noise, while a crowd separated by 0.001 does not.

How noisy was the public board? It used about 25% of the test rows, so around 1,200 patients per group. In my toy simulation at that size, one fixed model scored on 100 random public/private splits varied with a standard deviation of 0.0044 on the public part and 0.0017 on the private. In the real contest, 0.0044 also separates private rank 10 from rank 500. A public gain of 0.001 was close to meaningless.

Then the loophole. Chris Deotte, who led the public board for the first month, added noise to Asian patients' predictions to shrink the spread between groups. It raised cross-validation by 0.0005 and helped the public score. On the private set it cost 0.0015: 854th place with the trick, about 50th without it. hyd saw nearly the same pattern, a 0.0017 private loss, but had also selected a clean submission, and *that* one took 10th. The winner tried noise too and found no gain on either board. The 2nd-place team rejected it because the benefit was not consistent across folds.

I would reject it on other grounds as well. A score of mean minus deviation is meant to pull weak groups up. Degrading predictions for one group satisfies the arithmetic and defeats the purpose, and in a clinic it would mean deliberately giving some patients worse information. If you design such a metric, consider rewarding the worst group's score instead, since that cannot be raised by harming the best one.

## What did not work

| Idea | Who reported it | What happened |
|---|---|---|
| Degrading one group's predictions | Deotte, hyd, 1st | Better CV, worse or flat private score |
| Target encoding | 3rd, 15th | No gain |
| Autoencoders, SVMs, Gaussian processes, TabNet, FT-Transformer | 3rd | Not competitive |
| More synthetic rows from a generator | 3rd | No substantial gain |
| Neural nets for the timing model | 1st | Weak, although 3rd and 4th used TabM there |

## What carries over to progression-risk problems

Predicting who will progress, and when, is a common shape in medicine. This competition suggests an order of work.

1. **Decompose the metric before choosing a model.** Count the pair types. If your data has 10% events rather than 54%, event-against-event pairs drop to about 5% of the comparable ones under the same simplification, and the timing model hardly matters. The split is not always worth it.
2. **Build the two-model baseline on day one.** One classifier, one timing regressor on events, and $p\,(r + S)$ with $S$ from the event rate. Then tune $S$ on out-of-fold predictions.
3. **Treat early censoring as weak evidence.** Weight those negatives down, as 4th place did, or remove the ambiguous ones, as 5th did. In real cohorts, first ask *why* patients were lost, since the usual methods assume that the reason is unrelated to risk.
4. **Do not assume that a clean event/no-event split exists.** Here nearly all events came before about 13 months and nearly all long follow-ups were event-free, partly because of the generator. With staggered entry and short follow-up, "no event" may only mean "not yet". Then a fixed-horizon question, such as "event within 24 months?", is safer, handled with censoring weights.
5. **Measure your noise floor.** Repeat cross-validation over many seeds and ignore gains smaller than the spread. Prefer changes that help in every fold.
6. **Report groups separately.** One penalised number can hide who lost.
7. **Separate leaderboard tricks from medical signal.** Setting `efs = 1` as an input may have worked because of how these rows were generated. Test it on real data first.

A last caution. A C-index of 0.70 means that about seven comparable pairs in ten are ordered correctly. That helps to rank a population. It is not a probability to quote to a patient, and a merged score such as $p\,(r+S)$ is not calibrated to be one.

For more on public-board noise, see [metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups). For the workhorse models, see [gradient-boosted trees](/blog/machine-learning/traditional-machine-learning/gradient-boosted-trees) and [CatBoost from the inside out](/blog/machine-learning/traditional-machine-learning/catboost-from-inside-out-ordered-boosting-oblivious-trees).

## References

**Competition**

- [CIBMTR: Equity in post-HCT Survival Predictions](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions): overview, data page, rules and [leaderboard](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/leaderboard) (scores and ranks read on 2026-12-24)
- [Official metric notebook](https://www.kaggle.com/code/metric/eefs-concordance-index)

**Top-ten writeups, code and comments**

- 1st, minerppdy: [writeup](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566550), [simplified code](https://www.kaggle.com/code/minerppdy/1st-place-simplified-private-lb-0-700)
- 2nd, agalar: [writeup](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566522), [inference notebook](https://www.kaggle.com/code/karakasatarik/2nd-place-solution-inference)
- 3rd, SurvivalHorror: [writeup and team comments](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566574), [full code](https://www.kaggle.com/code/churkinnikita/3rd-place-solution), [network-only solution](https://www.kaggle.com/code/ukrainskiydv/3rd-place-solution-nn-solo-0-69694-private-lb)
- 4th, Herra Huu: [writeup](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566528), [code](https://www.kaggle.com/code/herrahuu/4th-place-solution)
- 5th, Robert Hatch: [first post](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566541), [full writeup](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/568339), [why the split works](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/567596)
- 6th, Aleksandr Timofeev: [writeup](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566686), [code](https://www.kaggle.com/code/myprofileurl/6th-place-two-step-model)
- 7th, Sergey Bryansky: [ranking and classification trade-off](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566519), plus comments under the 1st- and 2nd-place posts
- 9th, uedakeishi: [writeup](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566948)
- 10th, hyd: comments in [this thread](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/567566) and [this one](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566523)

**Other solutions and analysis**

- [11th](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566624), [12th](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566584), [15th](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566756), [16th](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/567643) and [17th](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/566585) place writeups
- Chris Deotte: [understanding the metric](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/550003) and [50th without post-processing, 854th with it](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/567566)
- AmbrosM: [EDA which makes sense](https://www.kaggle.com/code/ambrosm/esp-eda-which-makes-sense)
- [Should we trust LB?](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions/discussion/554205), source of the per-group C-index example

**Papers**

- Norcliffe et al., [SurvivalGAN: Generating Time-to-Event Data for Survival Analysis](https://proceedings.mlr.press/v206/norcliffe23a.html), AISTATS 2023
- Gorishniy et al., [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210)
