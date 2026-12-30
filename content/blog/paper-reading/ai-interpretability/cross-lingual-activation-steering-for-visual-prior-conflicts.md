---
title: "Cross-Lingual Activation Steering for Visual-Prior Conflicts: does one direction serve twelve languages?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a hidden-state difference vector moves a multimodal model between what it sees and what it knows, how well it travels across 12 languages, and what the image-grounded numbers cost."
tags: ["paper-reading", "activation-steering", "interpretability", "multimodal", "multilingual", "vision-language-models", "knowledge-conflict", "representation-engineering", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Cross-Lingual Activation Steering for Visual-Prior Conflicts"
  authors: "Yufei Wang, Xiang Lorraine Li, Adriana Kovashka"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1280/"
---

> [!tldr]
> - **The question.** A picture shows a blue banana. A multimodal model can answer from the picture or from what it knows about bananas. Does the internal direction that controls this choice work in languages other than English?
> - **The method.** Ask the same counterfactual image two questions, subtract the two hidden states, and add a scaled copy of the difference back at inference.
> - **The headline.** On Qwen3-VL-8B, an English-built direction raises common-knowledge accuracy on counterfactual images from 40.0% to 68.7% in higher-resource languages and from 29.1% to 50.1% in lower-resource ones.
> - **The surprise.** The English vector matches or beats each language's own vector on those questions.
> - **The catch.** On image-grounded questions, steering every example makes accuracy worse in every setting, sometimes by 20 points or more.

## Why a blue banana is a useful test

A counterfactual image changes one attribute of a familiar object. The paper uses the colour split of Visual CounterFact, where each example pairs a real photo with an edited one whose colour is wrong: a blue banana, a blue strawberry. Every image gets two kinds of question.

- **Common knowledge (CK):** "What color are most bananas?" The right answer is yellow, whatever the picture shows.
- **Image grounded (IG):** "What color is this banana?" The right answer is blue.

Both questions are easy on a real photo, because the two sources agree. On a counterfactual photo they disagree, and the model has to pick a winner. Colour is a clean choice for this because it needs no counting, comparison or spatial reasoning.

The authors translate the split into 11 languages besides English: Chinese, Japanese, Korean, Spanish, German, French, Arabic, Hindi, Vietnamese, Thai and Bengali. They translate with HY-MT1.5-7B, then run GPT-5.5-assisted quality control and fix errors by hand. A typical error was the colour "orange" rendered as the fruit. They made 32 manual fixes across 5,423 translated rows.

![Figure 2 of the paper: the multilingual conflict, the per-language steering vector, and the choice of vector source](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-fig1.webp)

*Figure 2 of Wang, Li and Kovashka (2026). Panel (a) shows the two question types, panel (b) the vector construction, and panel (c) the four places a vector can come from.*

The languages are split into two groups by the unsteered model's accuracy on real-image grounded questions. "Higher-resource" averages English, Chinese, Japanese, Korean, Spanish, German and French. "Lower-resource" averages Arabic, Hindi, Vietnamese, Thai and Bengali.

The baseline already shows the problem.

| Qwen3-VL-8B, unsteered | Real, CK | Real, IG | Counterfactual, CK | Counterfactual, IG |
|---|---|---|---|---|
| Higher-resource average | 95.8 | 94.9 | 40.4 | 93.5 |
| Lower-resource average | 83.4 | 82.3 | 30.0 | 72.4 |

Counterfactual pictures drag common-knowledge accuracy from about 96% to about 40% in the higher group. The model looks at the blue banana and answers "blue" to a question about bananas in general. In lower-resource languages the grounded answer also suffers, falling from 82.3% to 72.4%.

One detail of the grouping does not match its stated rule. In the appendix table of full baseline numbers, Thai scores 95.5 on real grounded questions and Arabic 95.1, both above French at 90.3. Yet Thai and Arabic sit in the lower group and French in the higher one. The split is still a reasonable prior about resources, but it is not purely the accuracy rule the text describes.

## Building the direction

### The problem

We want a knob that changes which source the model trusts, without retraining. Fine-tuning would change many things at once. Activation steering adds one vector at one token position, in a chosen band of layers.

### The analogy

Think of a sound desk. You do not rewire the band to get more vocals, you push one fader. A steering vector is meant to be such a fader: a direction in hidden-state space where moving one way favours the picture and the other way favours the prior.

### The mechanism

For each language, take training examples where the unsteered model answers both counterfactual questions correctly. These are the cases where the model can clearly do both behaviours. For each example, run the image with the CK question and again with the IG question. Read the hidden state at the final question token, at layer $\ell$.

Call these $h^{(\ell)}_{\text{common}}$ and $h^{(\ell)}_{\text{grounded}}$. Both are vectors of the model's hidden width $d$. The two steering directions are the mean differences:

$$
v^{(\ell)}_{CK \to IG} = \operatorname{mean}\left(h^{(\ell)}_{\text{grounded}} - h^{(\ell)}_{\text{common}}\right), \qquad v^{(\ell)}_{IG \to CK} = -\,v^{(\ell)}_{CK \to IG}
$$

The mean runs over the eligible training examples. The second vector is the exact negation of the first, so there is one axis per language and layer, used in two directions.

At inference, the intervention adds the vector to the final prompt token during the prefill pass:

$$
\tilde{h}^{(\ell)} = h^{(\ell)} + \alpha \, v^{(\ell)}
$$

Here $\alpha$ is a scalar strength, and the edit is applied only at selected layers $\ell$. For CK questions the model gets $v_{IG \to CK}$, and for IG questions it gets $v_{CK \to IG}$. In other words, the benchmark's question type tells the method which way to push.

![Two clouds of hidden states for the two question types, their difference as a steering arrow, and twelve per-language arrows fanned tightly around one shared axis](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-1.webp)

*The left panel is an illustrative sketch of the construction. The right panel shows how tightly the twelve per-language vectors cluster around one axis, using the paper's mean cosine of 0.917.*

### A worked micro-example

Take a toy 2-dimensional hidden space. Suppose the mean grounded state in training is $(3, 1)$ and the mean common-knowledge state is $(1, 2)$. The direction toward the prior is the common state minus the grounded state, which is $(-2, 1)$.

At test time the model is asked about most bananas, and its state is $(2.5, 1.2)$, leaning toward the picture. With strength one quarter, the steered state is $(2.5, 1.2) + 0.25 \times (-2, 1) = (2.0, 1.45)$. The state moved part of the way toward the prior side. It did not jump there, and whether the output word flips depends on how close it already was to the boundary.

### When it fails

The construction assumes the two question types differ mainly in which source the model should use. But they also differ in wording: one asks about "most bananas", the other about "this banana". The difference vector contains both effects. I return to this in the critique.

## Where to intervene

The authors probe where in the network the model separates the right answer from the tempting wrong one. At each layer they project the hidden state through the output embedding, a method usually called the logit lens. Each candidate colour gets an average token log-probability.

The margin at layer $\ell$ is:

$$
m^{(\ell)} = \max_{c \in \mathcal{C}} \overline{\log p^{(\ell)}}(c) - \max_{w \in \mathcal{W}} \overline{\log p^{(\ell)}}(w)
$$

$\mathcal{C}$ is the set of accepted correct colour words and $\mathcal{W}$ the set of prior-wrong words. The bar means averaged over the tokens of each word. The margin is then averaged over examples the baseline got right. A positive value means the correct word is ahead at that depth.

![Figure 3 of the paper: layer-wise margin curves for common-knowledge questions in twelve languages](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-fig2.webp)

*Figure 3 of the paper: the margin on counterfactual images with common-knowledge questions, one panel per language. Most curves sit near zero through the early layers and rise late.*

For each language they take the longest run of consecutive layers, no later than layer 32, whose mean margin exceeds 1.0. Later layers are excluded because very large margins there may reflect output formatting, not a useful steering site.

![Figure 5 of the paper: the layer window each language selects, with the shared 26 to 32 window marked](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-fig3.webp)

*Figure 5 of the paper: the language-specific windows. Most overlap layers 26 to 32. Arabic, at layers 15 to 22, does not.*

The windows are far from identical. English selects 26 to 32, German 19 to 32, French 30 to 32, Hindi 29 to 30 and Arabic 15 to 22. For a fair comparison across vector sources, the main experiments use a single shared window of layers 26 to 32 with resid_pre (the input to each block) and $\alpha = 0.25$.

The appendix tests that choice by comparing the shared window with each language's own window. The text says the shared window performs better on average. I averaged the twelve rows of that table and got 53.96% for the shared window against 53.87% for the language-specific windows. That gap of 0.09 points is a tie (author-computed). On steer-all accuracy the language-specific window wins in 6 languages, the shared one in 4, and 2 are equal.

Arabic drives the average. Its shared-window score is 51.5 against 31.3 for its own window. Dropping Arabic leaves the language-specific windows ahead, 55.9 to 54.2 (author-computed). The fair reading is that the shared window costs nothing on average and rescues one language whose probe pointed somewhere unhelpful.

## Four places to get a vector from

The central experiment keeps the layers and strength fixed and varies only the source of the vector.

| Source | What it is | What it tests |
|---|---|---|
| Language-specific | Built from the target language's own training examples | The natural reference point |
| English vector | The English axis applied to every language | Direct transfer |
| Shared-SVD | One axis extracted from all 12 language vectors | A common component |
| LOO-SVD | Same, with the target language left out | Common component without leakage |

The Shared-SVD vector comes from a singular value decomposition. At each layer, stack the language vectors as rows of a matrix $M^{(\ell)}$ of size $\lvert L \rvert \times d$, where $\lvert L \rvert$ is the number of languages. Take the top right singular vector, flip its sign if needed to agree with English, and scale it by the average projection of the language vectors onto it.

The paper summarises how much of the variation this one axis holds:

$$
E^{(\ell)}_1 = \frac{\left(\sigma^{(\ell)}_1\right)^2}{\sum_j \left(\sigma^{(\ell)}_j\right)^2}
$$

The $\sigma^{(\ell)}_j$ are the singular values of $M^{(\ell)}$. Averaged over layers 26 to 32, $E_1$ is 85.9%, and the mean cosine between a language vector and the shared axis is 0.917.

The decomposition is uncentred, so the common mean counts as energy. That is the right choice here, since the mean direction is what we care about. The two numbers agree with each other: a cosine of 0.917 squared is about 0.84 (author-computed). Energy falls a little with depth, from 87.9% at layer 26 to 80.8% at layer 32.

For lower-resource targets, the paper also tries borrowing one higher-resource language. "Activation-nearest" picks the donor with the closest vector by cosine. "Linguistically nearest" picks the closest donor in URIEL, a database of typological, geographic and family features of languages.

## The common-knowledge results

Two scores appear throughout. **Acc.** steers every held-out example. **Rec.** (recovery) keeps every answer the model already had right and steers only the ones it had wrong. Rec. is a diagnostic, because a deployed system does not know which answers are wrong.

The held-out set is small: 99 base examples, from an 80/20 split of 493, with 394 used to build vectors.

| Qwen3-VL-8B, CK on counterfactual | Higher Acc. | Higher Rec. | Lower Acc. | Lower Rec. |
|---|---|---|---|---|
| Unsteered | 40.0 | | 29.1 | |
| Language-specific | 61.9 | 66.8 | 42.8 | 51.7 |
| English vector | **68.7** | **73.2** | **50.1** | **57.6** |
| Shared-SVD | 64.8 | 69.7 | 47.5 | 54.5 |
| LOO-SVD | 65.2 | 70.0 | 46.9 | 54.3 |

Every source helps. The English vector gains 28.7 points in higher-resource languages and 21.0 in lower-resource ones. Leave-one-out matches the full shared vector almost exactly, so including the target language is not what makes the shared axis work.

![Dumbbell chart of per-language accuracy showing unsteered, own-language vector and English vector on common-knowledge questions](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-3.webp)

*Per-language common-knowledge accuracy. The English vector is never behind the language's own vector, and Japanese shows by far the largest gap.*

The English vector winning is the most interesting result, and the per-language table shows where the win comes from. English and Chinese tie. Japanese is 24.2 with its own vector and 52.5 with the English one.

That one language is a large part of the story. Across the seven higher-resource languages, the English vector's lead is 6.8 points. Japanese alone supplies 4.0 of them (author-computed, 28.3 points divided by 7).

My guess at the cause is sample size, though the paper does not test it. A language's vector is built only from training examples the model answers correctly both ways. Japanese gets 7.5% on counterfactual common questions before steering. If the training split resembles the full set, that leaves at most about 30 usable examples out of 394 (author-computed). A mean difference over so few pairs is likely noisy. English gets 60.9%, so its vector can average many more.

If that guess is right, "English transfers better" partly means "a better-estimated vector transfers better than a poorly estimated one". The paper does not report the eligible count per language, which would settle it.

![Table 5 of the paper: per-language accuracy and recovery for every steering source on both question types](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-fig4.webp)

*Table 5 of the paper. Each steering cell shows Acc. / Rec. The lower block, the image-grounded questions, is where steering costs accuracy.*

On uncertainty, the paper gives 95% Wilson intervals for non-English pooled results. The baseline is 33.2% (30.5 to 36.1) and English transfer 58.4% (55.5 to 61.3), far apart. The pool treats 11 translations of the same 99 examples as independent, so the true intervals are probably wider (my observation). A gain of 25 points survives that. Differences of 3 or 4 points between sources may not.

### Borrowing a neighbour

For lower-resource targets, the linguistically nearest donor beats the activation-nearest one on average: 49.1% against 46.1% accuracy, 57.4% against 54.3% recovery. It picks Spanish for Arabic, Korean for Bengali, and Chinese for Hindi, Thai and Vietnamese.

It nearly matches the English vector at 50.1%. So the typologically clever choice does not beat the simple one. It is also not uniform: activation-nearest is slightly better for Bengali, and Thai is a near tie.

## The image-grounded bill

Now the other question type. Grounded questions start strong, so there is little to gain and much to lose.

| Qwen3-VL-8B, IG on counterfactual | Higher Acc. | Higher Rec. | Lower Acc. | Lower Rec. |
|---|---|---|---|---|
| Unsteered | 94.7 | | 72.9 | |
| Language-specific | 86.0 | 95.5 | 60.0 | 75.4 |
| English vector | 86.4 | 96.0 | 48.7 | 75.2 |
| Shared-SVD | 88.0 | 95.4 | 54.9 | 75.2 |
| LOO-SVD | 88.0 | 95.2 | 54.5 | 75.2 |

Every steer-all number is below the unsteered one. In lower-resource languages the English vector takes accuracy from 72.9% to 48.7%.

The recovery scores look reassuring, but they only measure what steering fixes. The appendix gives the transition counts for lower-resource grounded questions, which cover 495 answers (5 languages times 99 examples).

![Diverging bars of answers fixed against answers broken on grounded questions for each vector source](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-2.webp)

*Lower-resource grounded questions. Each source fixes about a dozen wrong answers and breaks several times as many correct ones.*

| Source | Wrong to correct | Correct to wrong | Net answers (author-computed) |
|---|---|---|---|
| Language-specific | 12 of 134 | 76 of 361 | -64 |
| English vector | 11 of 134 | 131 of 361 | -120 |
| Shared-SVD | 11 of 134 | 100 of 361 | -89 |
| LOO-SVD | 11 of 134 | 102 of 361 | -91 |

The paper's own reading is right: the English vector recovers about as many answers as the native one but preserves far fewer. What I would add is the size of the imbalance. The native vector breaks about 6 correct answers for each one it fixes, and the English vector about 12 (author-computed).

So on grounded questions, the direction does not sharpen the model's use of the image on net. It mostly adds disruption. Arabic shows it clearly: its own vector keeps grounded accuracy at 89.9 (from 92.9), while the English vector drops it to 52.5. Arabic's probe window also sits much earlier than the shared one, which may be related.

### How strong to push

The strength ablation uses common-knowledge questions, averaged over all 12 languages, starting from 35.44%.

![Line chart of accuracy, recovery and retention falling as steering strength rises from a quarter to one](/imgs/blogs/cross-lingual-activation-steering-for-visual-prior-conflicts-4.webp)

*All three scores fall as the strength rises. Nothing below 0.25 was tested.*

At strength 0.25, steer-all accuracy is 53.96%. At 1.00 it is 31.65%, below the unsteered baseline. Retention of originally correct answers falls from 77.52% to 43.14%.

The chosen value sits at the low edge of the grid. The best point of a curve that only falls may lie further left, at a value nobody tried. The paper calls 0.25 "moderate", but within its own sweep it is the smallest.

The activation-source ablation is cleaner. Steering resid_pre gives 53.96% and full block output 51.94%. Attention output gives 35.10%, no better than baseline, and MLP output 39.14%. The effect is strongest when the edit targets the accumulated stream, not one sublayer's contribution.

## Other models

The authors rebuild everything for Qwen3-VL-32B and Gemma-3-4B, selecting layers and strength per model: layers 49 to 57 at 0.1 for the 32B, layers 18 to 30 at 0.2 for Gemma.

| Model, lower-resource | CK unsteered | CK English vector | IG unsteered | IG English vector |
|---|---|---|---|---|
| Qwen3-VL-8B | 29.1 | 50.1 | 72.9 | 48.7 |
| Qwen3-VL-32B | 39.8 | 47.3 | 86.3 | 70.5 |
| Gemma-3-4B | 17.6 | 38.8 | 96.6 | 68.7 |

The direction of the common-knowledge effect replicates, and so does the grounded cost. The 32B model gains less (7.5 points) and pays 15.8. Gemma gains 21.2 and pays 27.9 (author-computed). On the 32B model, the language-specific vector actually lowers lower-resource common accuracy, from 39.8 to 38.8, while the transferred vectors raise it. That again fits the idea that weakly estimated native vectors are the soft spot.

## What is strong, what is weak

**Strong.** The leave-one-out control is the right test for a shared axis, and it passes. The recovery-versus-steer-all split is reported openly, and the appendix publishes the transition counts that make the cost visible. Replication on a second model family helps.

**Weak, or at least open.** These are my observations.

- **The direction may encode question wording.** The two hidden states come from the same image and differ only in the question: "most bananas" versus "this banana". A generic-versus-this-one phrasing direction could also be shared across languages, and it could also push answers toward the prior. Cross-lingual agreement cannot tell these apart.
- **No random or shuffled control.** No random direction of equal norm is reported. Some disruption from any perturbation could explain part of the grounded cost.
- **Oracle routing.** The method picks the push direction from the benchmark's question type. A real assistant would first have to classify the question. The authors say this is a diagnostic and not a deployment method.
- **Selection on the evaluation split.** The paper describes a train split and 99 held-out examples, and no separate validation split. The ablations that chose the source, strength and window appear to use the held-out set.
- **Colour only.** Size, action, counting and cultural priors are untested, as the limitations section says.
- **Translation.** The one native-speaker spot check covered 100 Simplified Chinese examples.

**What would change my mind.** Build the same vectors from real images, where picture and prior agree and there is no conflict to resolve. If that direction steers counterfactual common answers about as well as the reported one, the axis is mostly about question phrasing. If it does nothing while the conflict vector still works, I would accept that this is a shared visual-prior arbitration direction. A random-direction baseline on the grounded questions would be the cheapest second test.

## What to take from it

For anyone trying steering across languages, three practical points follow.

1. Try the vector from your best-served language first. Here it matched or beat native vectors on common-knowledge questions, plausibly because it was estimated from more examples.
2. Report what steering breaks, not just what it fixes. A higher-resource recovery score of 96.0% sat next to a lower-resource net loss of 120 answers in 495 from the same vector.
3. Do not steer unconditionally. The grounded results say a gate that decides when to intervene matters more than which vector you pick. The authors suggest confidence-based gating as future work.

The narrow claim holds up well: a direction built in one language moves behaviour in the others, and the per-language vectors point almost the same way. The broader claim, that this direction is the model's arbitration between seeing and knowing, still needs the controls above.

For related reading, [the semantic hub hypothesis](/blog/paper-reading/ai-interpretability/the-semantic-hub-hypothesis-language-models-share-semantic-representations-across-languages-and-modalities) argues for shared representations across languages and modalities. [The geometry of low-resource language representations](/blog/paper-reading/ai-interpretability/the-geometry-of-low-resource-language-representations) looks at why data-poor languages behave differently inside the network. [Target-language generation by activation steering](/blog/paper-reading/ai-interpretability/target-language-generation-in-multilingual-models-activation-steering-and-optima) treats the choice of intervention step more formally.

## References

- Yufei Wang, Xiang Lorraine Li, Adriana Kovashka. [Cross-Lingual Activation Steering for Visual-Prior Conflicts](https://aclanthology.org/2026.findings-emnlp.1280/). Findings of EMNLP 2026. Read from the ACL Anthology PDF.
- Code and data linked by the authors: [github.com/elffiona/cross-lingual-visual-prior-steering](https://github.com/elffiona/cross-lingual-visual-prior-steering)
- Golovanevsky et al., Pixels versus priors: controlling knowledge priors in vision-language models through visual counterfacts, EMNLP 2025 (the source of Visual CounterFact).
- [The semantic hub hypothesis](/blog/paper-reading/ai-interpretability/the-semantic-hub-hypothesis-language-models-share-semantic-representations-across-languages-and-modalities)
- [The geometry of low-resource language representations](/blog/paper-reading/ai-interpretability/the-geometry-of-low-resource-language-representations)
