---
title: "Medical Truth Probes Under Shift: Writing Style, Specialty, and Corpus, One at a Time"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How far a linear truth probe for medical QA survives a change of writing style, clinical specialty, or exam corpus, and which parts of that answer the paper's own appendix complicates."
tags: ["paper-reading", "interpretability", "linear-probes", "truth-direction", "medical-nlp", "distribution-shift", "calibration", "hallucination-detection", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Investigating Linear Probe Robustness to Linguistic Register, Medical Specialty, and Corpus Shifts in Medical QA"
  authors: "Nishant Mishra, Ameen Abu-Hanna, Iacer Calixto"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.587/"
---

> [!tldr]
> - A **linear probe** reads a frozen LLM's hidden state and guesses whether a medical answer is correct. The paper asks which kind of input change breaks it.
> - It changes one thing at a time: writing style (four "registers"), medical specialty, and exam corpus.
> - Headline AUROC drops: about **0.10** for style, **0.03** for specialty, **0.12** to **0.21** for a new corpus. The probe scores **0.775** in distribution on average over four 2B to 8B models.
> - Raw probe scores are badly calibrated (mean expected calibration error 0.341), and the best decision cutoff moves wildly between styles.
> - My reading: the corpus result is solid evidence of fragility. The "style is nearly harmless" result depends more on layer selection and on how the rewritten data was made than the abstract suggests.

## The problem

Suppose a clinical assistant answers a dosing question fluently and wrongly. You would like a cheap alarm that fires before anyone reads the answer. A linear probe is one candidate: it costs a single forward pass and a dot product.

The idea rests on a geometric claim. If true and false statements land in different regions of the model's internal activation space, then a flat boundary (a hyperplane) separates them, and the direction perpendicular to it is often called the **truth direction**. Earlier work has found such directions in general factual statements, and other work has found them brittle under paraphrase, negation, or a change of task.

The disagreement is hard to resolve because a typical cross-dataset test changes many things at once. A new dataset has new topics, a new writing style, new authors of the wrong answers, and a new difficulty level. When the probe fails, you cannot say which of these did it.

The paper's move is to separate the axes. It studies three shifts in medical question answering and tries to hold the other two fixed each time. For background on how such directions can arise at all, see [the post on how a truth direction grows out of memory and layer norm](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models).

![Scatter sketch in three panels showing one fixed probe boundary applied to textbook test points, restyled points, and points from a different corpus](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-1.webp)

*The mental model for the whole paper. A boundary is learned once. A change of style shifts the cloud a little, while a change of corpus nearly mixes the two classes. The points are illustrative, not measured activations.*

## What the paper contributes

1. A benchmark of 500 MedQA facts, each rewritten into four writing styles with a correct and a wrong answer, giving 4,000 controlled variants.
2. A measurement of register transfer, specialty transfer and corpus transfer, each in AUROC points, across four open-weight models.
3. Checks on whether the signal is linear (a nonlinear probe and a no-training "difference of means" probe).
4. Comparisons with output-only uncertainty baselines, plus a calibration study.

## How the probe works

### From a question to one number

**The problem.** A language model does not have a "correct or not" output you can trust. Its yes or no token mixes knowledge with phrasing habits.

**The analogy.** Think of a thermometer pushed into a machine at one fixed point. It does not ask the machine anything. It reads an internal quantity that happens to track what you care about.

**The mechanism.** Each statement is formatted as a chat prompt that asks "Is this answer medically correct? Respond with Yes or No." The probe reads the hidden state at the **last token of the question**, at every second layer of the model. That position is the same for every writing style, so style differences are not confused with prompt-format differences.

**The math.** Call the hidden state at layer $\ell$ and token $t$ by the name $h$, a vector with as many entries as the model is wide (2,304 for Gemma-2-2B, 4,096 for Llama-3-8B). A logistic probe computes

$$
p(\text{correct} \mid h) = \sigma\left(w^\top h + b\right),
$$

where $w$ is a learned weight vector, $b$ is a bias, and $\sigma(z) = 1/(1+e^{-z})$ squashes the score into the range zero to one. Training minimizes cross-entropy with an L2 penalty on $w$ (scikit-learn, $C = 1.0$). Geometrically, $w$ is the normal to the separating hyperplane, so it is the probe's version of the truth direction.

**A worked toy example.** Take a two-dimensional $h$ with $w = (2, -1)$ and $b = 0$. A state $h = (0.8, 0.4)$ gives a score of ${2}\times 0.8 - 0.4 = 1.2$, so $p \approx 0.77$. A state $h = (0.1, 0.9)$ gives ${2}\times 0.1 - 0.9 = -0.7$, so $p \approx 0.33$.

**When it fails.** The probe can only use what a flat boundary can express, and it learns whatever separates the training labels. If the training data contains a shortcut that correlates with correctness, the probe is free to use it. Keep that in mind for the critique below.

```python
# the paper's probe, reduced to its core (my sketch, not their code)
H_train = hidden_states(model, textbook_train, layer=L, pos="last_question_token")
probe = LogisticRegression(penalty="l2", C=1.0, max_iter=1000)
probe.fit(H_train, is_correct_train)

scores = probe.predict_proba(hidden_states(model, any_test_set, L, "last_question_token"))[:, 1]
print(roc_auc_score(is_correct_test, scores))
```

### The metric: AUROC

**The problem.** Accuracy depends on where you put the cutoff, and a shift can move the best cutoff without destroying the information.

**The analogy.** Hand a grader one right answer and one wrong answer, shuffled. AUROC is how often the grader's score picks the right one.

**The math.** With $s^{+}$ the score of a random correct statement and $s^{-}$ the score of a random incorrect one,

$$
\text{AUROC} = \Pr\left(s^{+} \gt s^{-}\right),
$$

counting ties as half. A coin flip gives 0.5 and perfect ranking gives 1.0. Every test set in the paper has one correct and one wrong variant per fact, so it is exactly balanced.

**The transfer gap** is then a simple subtraction:

$$
\Delta_{\text{shift}} = \text{AUROC}(\text{shifted test set}) - \text{AUROC}(\text{textbook test set}).
$$

A negative value means the shift hurt. For example, a probe at 0.80 on textbook items and 0.70 on rewritten items has a gap of minus 0.10.

The paper attaches 95% confidence intervals from 1,000 bootstrap resamples at the level of **facts**, so the right and wrong version of one fact always move together. That is the correct choice, since treating them as independent would understate the uncertainty.

### The splits that make the comparison fair

The probe trains on 400 of the 500 facts, textbook style only. The other 100 facts are held out, and they are the same 100 in all four styles. So when the probe meets a patient-style sentence, it has never seen that fact in any style.

| Experiment | Train on | Test on |
| --- | --- | --- |
| Register | 400 textbook facts | 100 held-out facts, each in 4 styles |
| Specialty | textbook items from 7 of 15 specialties (5 random splits) | the other 8 specialties |
| Corpus | the textbook MedQA probe, frozen | MedMCQA, MMLU-medical, reformatted MedMCQA, MedRedQA |

The models are Gemma-2-2B-it, Gemma-3-4B-it, Qwen2.5-7B-Instruct and Llama-3-8B-Instruct. The best layers land in the upper part of each network: 15 of 26, 25 of 34, 23 of 28 and 29 of 32.

## Result 1: writing style

A **register** is the style a sentence takes for a given audience, with the meaning held fixed. The paper uses four: textbook, patient, clinical note and colloquial. Claude Sonnet 4.5 wrote the rewrites, including the deliberately wrong answers.

![Per-register best-layer AUROC with bootstrap confidence intervals for the four probed models](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-fig1.webp)

*Figure 1 from Mishra et al. (2026). The textbook bars are the in-distribution reference. Clinical note is the lowest bar for every model.*

The mean across models is 0.775 on textbook, 0.728 on patient, 0.696 on colloquial and 0.631 on clinical note. The mean drop across the three shifted styles is 0.095. Per model it runs from 0.064 (Gemma-2-2B) to 0.126 (Qwen2.5-7B), with no clean relation to size. One inconsistency to flag: the column means in the paper's Table 9 imply a mean drop of 0.090 rather than 0.095 (my arithmetic), and the table's Qwen and Llama cells also give smaller per-model drops than the stated ones. The paper does not explain the gap.

One nice diagnostic is **perplexity**, a measure of how surprising a text is to a reference language model. The paper scores all variants under Gemma-2-2B-it, and the ranking by surprise matches the ranking by probe drop.

![Table-style chart pairing one heart-failure question in four styles with its perplexity and the mean probe AUROC](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-2.webp)

*One fact, four phrasings. Perplexity climbs from 8.6 to 62.0 while mean probe AUROC falls from 0.775 to 0.631. With four points this is an ordering, not a fitted law, and the authors say so.*

The size of the surface change is large. Clinical-note and colloquial variants sit roughly six to seven times above textbook perplexity, far beyond a typo or an inserted distractor sentence. A probe that keeps ranking correctly through that change is reading something deeper than wording.

The paper adds three robustness checks. A second generator (Gemini 3 Flash, 100 facts) gives a mean gap of 0.079 against 0.095 for Sonnet. Removing wrong answers that two judge models rate as unfaithful moves the mean gap by at most 0.0023. And on 84 human-written Reddit patient questions (MedRedQA), Qwen and Llama reach 0.695 and 0.680, while the two Gemma models fall to 0.606 and 0.542. Only the questions there are human; the claims being judged are still generator-written.

The generator check is weaker than the mean suggests. Per model, Llama-3-8B shows a gap of 0.012 under Gemini against 0.104 under Sonnet. The paper calls this a small-subset outlier, but it shows how noisy a per-model gap on 40 held-out facts can be.

### Can you train the gap away?

Training one probe on an equal mix of all four styles recovers 0.061 AUROC on average over the three shifted styles, mostly on clinical note for Gemma-3-4B (plus 0.122) and Llama-3-8B (plus 0.127). The cost on textbook is at most 0.033.

The mix does not produce a better probe overall, though. On a four-style panel, training on all four scores 0.729, training on patient text alone scores 0.728, and textbook alone scores 0.709. One good style is about as useful as four, which says the direction is largely shared.

## Result 2: medical specialty

The authors join their facts to S-MedQA specialty labels, which covers 351 of 500 facts across 15 specialties. Each split trains on seven specialties and tests on the other eight, with style fixed at textbook. The mean drop is only 0.031 (0.784 to 0.753), and the per-model values range from 0.010 to 0.053.

![Per-specialty AUROC box plot next to common versus rare disease AUROC bars for each register](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-fig2.webp)

*Figure 2 from Mishra et al. (2026). Left: probe AUROC varies by specialty. Right: rare-disease items score at least as high as common ones.*

Do not confuse the small transfer gap with uniform difficulty. Across specialties the mean AUROC runs from 0.71 (Rheumatology) to 0.86 (Nephrology). The authors suggest that distinctive vocabulary such as creatinine and GFR makes some areas easier, which is a hypothesis they do not test.

Rare diseases score at least as high as common ones in all 16 model and style cells. Treat this as directional only. The rarity tag comes from a keyword list, just 38 of 500 facts are tagged rare, and one textbook rare cell reaches a suspicious 1.00 on eight variants.

Scores on the 351 labeled and 149 unlabeled facts differ by at most 0.027, so the join did not pick a friendly slice.

## Result 3: a new corpus

Now the same frozen probe meets MedMCQA, an Indian medical entrance exam in the same four-option format. Mean AUROC falls to 0.561 from 0.776, a drop of 0.21, and per model it sits between 0.52 and 0.60. A probe trained the other way, on native MedMCQA, reaches only 0.607 on MedQA, so the failure runs in both directions.

![Grouped bars comparing the register, specialty, and corpus shifts for each of the four models](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-fig3.webp)

*Figure 3 from Mishra et al. (2026). The corpus drop is the tallest bar in every model.*

The authors then try to locate the cause by elimination, which is the most interesting part of the paper.

![Bar chart of mean probe AUROC on five test sets ordered from rewritten MedQA down to reformatted MedMCQA](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-3.webp)

*Five test sets, one probe, fixed layer, averaged over four models. The two sets whose answers were written by Claude score highest.*

**Is it any new corpus?** MMLU-medical has the same four-option format and expert-written distractors, yet loses only 0.12 (to 0.65). So a corpus change alone does not explain the MedMCQA number.

**Is it question format?** The authors rewrite 100 MedMCQA questions into long MedQA-style vignettes and keep the original answers word for word. AUROC moves from 0.561 to 0.559, so vignette style is not the cause.

**Is it register or specialty?** Adding the worst observed register and specialty effects gives at most 0.149, still short of 0.21. The authors say this is a magnitude comparison, not a decomposition, because the effects need not add.

**What is left?** By elimination they point to how MedMCQA items are built, most plausibly who wrote the wrong answers and how deceptive they are. They state plainly that they did not isolate or measure this.

A within-corpus check supports the reading. A probe trained on MedMCQA scores 0.766 on MedMCQA textbook items, close to the MedQA value of 0.775, and its style gap is 0.107. So MedMCQA is not unprobeable. The problem is moving a direction between corpora.

## Is the signal linear?

The first test swaps the linear probe for a one-hidden-layer network with 128 ReLU units. It gains 0.037 AUROC on average, and 15 of 16 conditions stay within the linear probe's confidence interval.

The second test removes training altogether. The **difference-of-means** probe, from earlier geometry-of-truth work, points from the average wrong-statement state to the average correct-statement state:

$$
w_{\text{diff}} = \frac{\mu^{+} - \mu^{-}}{\lVert \mu^{+} - \mu^{-} \rVert},
$$

where $\mu^{+}$ and $\mu^{-}$ are the mean hidden states of correct and incorrect training statements, and the double bars mean vector length. The score is $w_{\text{diff}}^\top h$. There is nothing to fit and no regularization strength to tune.

Its mean style gap is 0.075 against the logistic probe's 0.095. On clinical note at the chosen layer it beats logistic regression for all four models, by 0.070 on average. The authors read this as the L2-regularized probe leaning too hard on textbook-specific structure.

![Layer-wise AUROC curves for each register and model with confidence bands](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-fig4.webp)

*Figure 8 from Mishra et al. (2026), in the appendix. The curves are best in roughly the upper part of each network, and mid layers are often a trough for clinical note and colloquial text.*

## Against output-only baselines

A probe is only worth its plumbing if it beats signals you get for free. The paper compares three: token entropy, self-consistency over three sampled answers, and **P(True)**, the model's own probability of "Yes" for the same question, renormalized against "No".

Averaged over styles, the probe beats self-consistency by 6 to 11 AUROC points and entropy by 13 to 31. Entropy even drops to 0.46 for Llama-3-8B, which is below a coin flip.

P(True) is the real competitor. The probe leads by 0.05 on Gemma-2-2B and 0.04 on Gemma-3-4B, ties on Llama-3-8B, and is within 0.01 on Qwen2.5-7B. It is also a little more style-stable than the probe (gap 0.063 against 0.095) on the larger models.

So on 7B to 8B models, the probe's advantage is timing, not accuracy: it reads at the question position before any answer token is produced. If you can afford to read the yes and no logits, you may not need the probe at all.

## Calibration and thresholds

**The problem.** A ranking score is not a probability. A clinician who sees "0.95" will read it as 95% likely correct.

**The mechanism.** Expected calibration error (ECE) sorts predictions into ten confidence bins and compares each bin's average confidence with its actual accuracy:

$$
\text{ECE} = \sum_{b=1}^{10} \frac{n_b}{N}\,\bigl|\,\text{acc}(b) - \text{conf}(b)\,\bigr|,
$$

where $n_b$ is the number of predictions in bin $b$, $N$ is the total, $\text{acc}(b)$ is the fraction actually correct and $\text{conf}(b)$ is the mean predicted probability. For example, a bin holding 40 of 100 predictions with mean confidence 0.9 and accuracy 0.6 contributes 0.4 times 0.3, or 0.12, to the total.

**The result.** Raw ECE averages 0.341 over the 16 conditions, and no condition falls below 0.19 on the full held-out set. Platt scaling (a small logistic rescaling fit on held-out data) brings it to 0.135, and isotonic regression to 0.234. Even then, only one condition gets under the usual 0.05 bar, at 0.048.

![Number-line chart showing the best Youden cutoff for Llama-3-8B moving across four registers](/imgs/blogs/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a-4.webp)

*The same Llama-3-8B probe needs a cutoff of 0.64 on textbook text, 0.97 on patient text, 1.00 on clinical notes and 0.04 on colloquial text.*

This is the most deployment-relevant finding, and the figure shows why. Youden's J picks the cutoff that maximizes sensitivity plus specificity minus one. AUROC stays respectable across styles (0.681 to 0.808), while that best cutoff swings across nearly the whole range. A threshold tuned on textbook text is meaningless on colloquial text.

The appendix shows the raw scores can be badly wrong with full confidence. For one statistics fact the probe gives the wrong answer 1.000 and the right one 0.003. It also rejects correct statements that contain an explicit "not" (one scores 0.000) and accepts plausible but wrong medical claims.

## Results at a glance

| Condition (mean over 4 models) | AUROC | Change from textbook |
| --- | --- | --- |
| Textbook, held out (reference) | 0.775 | none |
| Patient style | 0.728 | down 0.047 |
| Colloquial style | 0.696 | down 0.079 |
| Clinical-note style | 0.631 | down 0.144 |
| Held-out specialties (vs. 0.784 baseline) | 0.753 | down 0.031 |
| MMLU-medical | 0.65 | down 0.12 |
| MedMCQA, native | 0.561 | down 0.21 |
| Shuffled-label control, all layers | 0.488 | chance |

The style and corpus rows use somewhat different layer rules, which matters more than it looks.

## Critique

### What is strong

Separating the three axes is the right experiment, and the fact-level splits and bootstrap are careful. The paper also reports its own unflattering appendix results, including a stricter layer rule and an earlier evaluation protocol that had leaked training facts and shrunk the style gap by 0.042. The reformatting control, which changes only the question, is a clean way to rule out a suspect.

### The style gap depends on layer choice

The headline 0.095 picks, **for every model and style separately**, the layer with the highest AUROC on the evaluation set. A deployed probe cannot do that. The paper's appendix reports three rules:

| Layer rule | Mean style gap |
| --- | --- |
| Best layer per model and style (headline) | 0.095 |
| One layer per model, best across styles | 0.080 |
| Layer chosen on textbook data only | 0.160 |

The corpus experiment uses one fixed layer chosen on MedQA. The closest like-for-like comparison I can build is therefore 0.160 for style against 0.21 for corpus, not 0.095 against 0.21. Corpus is still worse, but "roughly twice the style gap" becomes roughly 1.3 times (my arithmetic).

The same table creates a puzzle. The difference-of-means gap of 0.075 is measured at the logistic probe's chosen textbook layer. If that is the textbook-selected layer of the third rule, then the class-mean direction halves the style loss relative to 0.160. The paper does not reconcile the two, and the released code would settle it.

Selecting the best layer on the test facts also lifts the floor. With shuffled labels, the best-layer values in the paper's appendix table average about 0.557 (my average of its 16 cells), not 0.5. The all-layer mean of 0.488 is the number quoted in the main text. Cells in the low 0.60s are therefore closer to noise than they look.

### The rewritten data carries its own signature

This is my largest concern, and the evidence comes from the paper's reproducibility appendix. The generator tends to write correct answers somewhat longer than wrong ones. A classifier that sees **only the word count** scores 0.60 to 0.77 AUROC on the rewritten registers, against 0.52 on native MedMCQA.

Compare that with the probe's 0.775 on textbook. The authors argue the truth signal is not a length artifact, since training and testing on the original, unrewritten MedQA options still gives 0.653. That is fair evidence that real signal exists.

It also shows that rewritten items are easier to probe than native ones: 0.775 against 0.653. The frozen probe was trained on Claude-written text, and it does far better on other Claude-written text (0.727 on fully rewritten MedMCQA against 0.561 on native MedMCQA). The 0.21 corpus drop likely mixes a real corpus effect with the loss of generator-specific cues.

The missing experiment is direct. Train on **native** MedQA options and test on native MedMCQA and MMLU. If the gap shrinks a lot, the "corpus" story is partly an authorship story.

### Smaller inconsistencies

- The baseline table and the register table disagree slightly for the same probe (Qwen textbook 0.810 against 0.795). The paper notes that re-extraction varies by about 0.02 per cell.
- The appendix refers to a "distractor-expansion artefact described in Section 4.3", but that section describes none.
- The appendix training matrix mixes held-out facts on its diagonal with all facts elsewhere, so its cells should not be compared with the main table.

### Scope

Everything is exam-style multiple choice with wrong answers that someone designed to be wrong. Real hallucinations are partial, contextual and long. Models stop at 8B, and all corpora are English. The authors say all of this, and they explicitly call a probe at 0.70 to 0.80 AUROC insufficient for patient-facing monitoring.

A related warning applies to any probe: a perfect-looking score can come from something other than the concept in the label. The post on [a probe that turned out to read task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta) is a sharp example, and [the one on how context turns and stretches a truth vector](/blog/paper-reading/ai-interpretability/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr) shows another way the direction moves.

### What would change my mind

I would accept "style barely matters and corpus is the real problem" if three things held. A textbook-selected single layer would keep the style gap near 0.10. A probe trained on native MedQA options would still lose about 0.2 on native MedMCQA while holding up across styles. And a second rewriter with matched answer lengths would reproduce the pattern.

## What I would build with this

These are my extensions, not the paper's claims.

1. **A shift audit before deployment.** For each new input source, label a few hundred pairs, measure AUROC at a layer fixed in advance, and refit the cutoff. Never carry a threshold across sources.
2. **Length-matched data.** Generate wrong answers with the same word count as correct ones, and report a word-count baseline next to every probe number.
3. **A class-mean fallback.** Compare the difference-of-means direction with logistic regression on your shifted slice, since the untrained one may travel better.
4. **A cheaper baseline first.** Log P(True) before adding hidden-state plumbing. On the larger models here it was nearly as good.
5. **A multi-corpus training set.** The paper mixes styles but never mixes corpora. That is the obvious test of whether the corpus gap is structural.

The bottom line for practice is narrow and useful. Inside one corpus, a linear truth direction survives restyling and new specialties reasonably well. Across corpora it may not, and its raw scores should never be read as probabilities.

## References

- Nishant Mishra, Ameen Abu-Hanna, Iacer Calixto. [Investigating Linear Probe Robustness to Linguistic Register, Medical Specialty, and Corpus Shifts in Medical QA](https://aclanthology.org/2026.emnlp-main.587/). EMNLP 2026.
- Code and benchmark: [github.com/mnishant2/MedProbe_release](https://github.com/mnishant2/MedProbe_release) (link as given in the paper).
- Related on this site: [Emergence of linear truth encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models), [Linear probes detect task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta), [How context shapes truth](/blog/paper-reading/ai-interpretability/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr).
