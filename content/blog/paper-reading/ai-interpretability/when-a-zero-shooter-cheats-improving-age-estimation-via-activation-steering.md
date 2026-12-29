---
title: "When a Zero-Shooter Cheats: the Identity Shortcut in VLM Age Estimation"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How vision-language models answer an age question by recognising the face and recalling a biography, and what one steering vector can and cannot fix."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "vision-language-models", "task-vectors", "shortcut-learning", "age-estimation", "robustness", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "When a Zero-Shooter Cheats: Improving Age Estimation via Activation Steering"
  authors: "Erik Imgrund, Pia Hanfeld, Klim Kireev, Konrad Rieck"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.17658"
---

> [!tldr]
> - **Claim.** Vision-language models asked for a person's age often recognise the person and report a remembered age, not the age visible in the photo. The authors call this the identity shortcut.
> - **Why it matters.** It breaks predictions for non-celebrities who get mistaken for someone famous, and it makes models look unusually robust on celebrity-heavy benchmarks.
> - **Fix.** Add one activation difference, "unknown-identity state minus known-identity state", to the first half of the model at the last prompt token.
> - **Headline result.** Mean absolute error falls by 10.8% on average across ten model and dataset pairs, and by up to 25.36%.
> - **Where it is weak.** The share of samples flagged as using the shortcut does not track the size of the gain, one setup gets clearly worse, and there is no control direction.

I read the arXiv version (v1, 17 May 2026, marked as a preprint) of a paper listed as a [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/151023). The camera-ready text may differ.

## The problem: a question about pixels, answered from memory

Age estimation sounds like a pure perception task. You look at skin, face shape, hair and posture, and you produce a number. Laws in the EU and Australia now push platforms to gate content by age, so automated estimators are becoming real infrastructure.

The best estimators today are not the specialised ones. According to the work this paper builds on, general vision-language models (VLMs), prompted with no task-specific training, now beat purpose-built networks. That is what "zero-shot" means here: the model was never trained on an age-estimation objective, it is just asked.

The trouble with asking is that you do not control how the model answers. A VLM has seen a huge amount of text and images about public people. When it sees a familiar face, it has a second route to a number: recognise the person, recall when they were born, and report their age at the model's knowledge cutoff.

That route answers a different question. The photo might be twenty years old. The correct answer is the age in the photo, and the recalled answer is the age today.

![Number lines showing that Gemma 3 predicts 50 for a celebrity photo taken at age 32 with or without noise, while noise moves its guess for an unknown person from 25 to 60](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-1.webp)

The paper's opening example uses Gemma 3. A photo of a well-known actor labelled age 32 gets a prediction of 50. Adding severe noise to the image does not move the answer: it stays at 50.

A second photo, of a random person aged 24, behaves like a normal perception system. The clean prediction is 25 and the noisy one is 60. Corrupting the pixels destroys the estimate, as it should.

So the same model is fragile when it has to look, and rock solid when it does not. The stability is the warning sign. A prediction that ignores heavy noise is probably not being computed from the fine detail of the face.

## What the authors test

The study covers eight estimators: two fully supervised models and six zero-shot VLMs.

| Estimator | Type | Parameters | Release |
|---|---|---|---|
| ResNet-18 (called "CNN") | supervised | 12M | 2018 |
| MiVOLO | supervised | 27M | 2023 |
| LLaVA 1.5 | zero-shot | 7B | 2023 |
| Qwen-VL 2.5 | zero-shot | 7B | 01/2025 |
| Gemma 3 | zero-shot | 4B | 03/2025 |
| Qwen 3.5 | zero-shot | 9B (4-bit) | 02/2026 |
| Gemma 4 | zero-shot | 31B (4-bit) | 04/2026 |
| Gemini 3 Flash | zero-shot | not disclosed | proprietary |

Every VLM gets the same prompt, at temperature zero, asking for a single integer and nothing else.

There are four datasets. CelebA and AgeDB are full of celebrities. FG-Net contains 1,002 childhood-to-adult photos of 82 private people. The fourth, VideoScrape, is new: face crops taken from publicly shared drone videos uploaded after the models' knowledge cutoffs, so no model can have memorised them.

VideoScrape is the clean control. Anything a model does there cannot be recall of those exact people.

## Measuring the shortcut's size

### The problem and the idea

You would like to run the same model twice on the same photo: once knowing who this is, once not knowing. Then the gap between answers is the shortcut. You cannot do that, because you cannot surgically remove one person from a model's memory.

The workaround is a stand-in. Use a second estimator that has no identity knowledge at all, and compare the VLM with it on two groups of photos: people the VLM recognises, and people it does not.

Think of weighing a bag on a scale you do not trust. You weigh a known reference to learn the scale's bias, then subtract that bias from the reading you care about.

### The math

Write $f(x \mid k)$ for the VLM's output on image $x$ when it knows the person, and $f(x \mid \neg k)$ for its output when it does not. The expected impact of the shortcut is

$$
\delta_k = \mathbb{E}_{x \sim X}\,\bigl|\, f(x \mid k) - f(x \mid \neg k) \,\bigr|
$$

where $X$ is the distribution of images. The surrogate estimator $g(x \mid \neg k)$ is MiVOLO, chosen because its training data is unlikely to contain celebrity photos. Let $K_f$ be the images of people that $f$ knows. Then the paper writes

$$
\mathbb{E}_{x \sim K_f}\,\bigl|\, f(x \mid k) - g(x \mid \neg k) \,\bigr| \approx \delta_k + E_{f,g}
$$

with the modelling error measured on everyone the model does not know:

$$
E_{f,g} = \mathbb{E}_{x \sim X \setminus K_f}\,\bigl|\, f(x \mid \neg k) - g(x \mid \neg k) \,\bigr|
$$

In words: the disagreement on recognised faces, minus the ordinary disagreement on unrecognised faces, is the extra that identity knowledge causes. Recognition is checked on CelebA by asking the model for a name, then confirming that name in a separate context with a yes-or-no question.

### The results

The numbers are in years. The last column is mine: the difference divided by the two standard errors combined, assuming they are independent.

| Model | $\delta_k + E_{f,g}$ | $E_{f,g}$ | $\delta_k$ | ratio to error (author-computed) |
|---|---|---|---|---|
| LLaVA 1.5 | 3.71 ± 0.20 | 3.46 ± 0.17 | 0.25 | 1.0 |
| Qwen-VL 2.5 | 4.57 ± 0.24 | 4.16 ± 0.21 | 0.41 | 1.3 |
| Gemma 3 | 5.55 ± 0.25 | 4.39 ± 0.21 | 1.16 | 3.6 |
| Qwen 3.5 | 7.82 ± 0.37 | 7.89 ± 0.32 | -0.07 | -0.1 |
| Gemma 4 | 3.32 ± 0.15 | 3.05 ± 0.14 | 0.27 | 1.3 |
| Gemini 3 Flash | 4.48 ± 0.37 | 3.03 ± 0.25 | 1.45 | 3.2 |

Two models stand out clearly: Gemma 3 and Gemini 3 Flash, both above one year. The other four are small relative to their noise, so "measurable impact on most VLMs" reads stronger than the table supports.

Qwen 3.5 comes out slightly negative. The authors argue that it takes the shortcut on every CelebA image, recognised or not, which would inflate the error term and hide the effect. That is a plausible story, and it also shows the method's weak point: if a model misidentifies strangers, the baseline group is contaminated.

There is a second, quieter issue that I want to flag as my own reading. By the triangle inequality, subtracting one expected gap from another gives at best a lower bound on $\delta_k$, not an estimate of it. It also compares two different sets of photos, which may differ in difficulty for reasons unrelated to identity.

## Deceptive robustness

The second measurement is the one I find most useful. The authors take the standard image corruptions of Hendrycks and Dietterich (noise, blur, fog, compression and so on), plus adversarial perturbations, and measure how far each prediction moves.

$$
\mathbb{E}_{c \in C,\, x \in X}\; \frac{|f(x) - f(c(x))|}{\max_{x' \in X} |f(x') - f(c(x'))|}
$$

Here $c$ is one corruption at one strength and $C$ is the set of them. Dividing by the largest deviation that corruption ever causes puts mild and violent corruptions on the same zero-to-one scale. Low values mean the model barely changes its mind.

For a tiny example, suppose a blur moves the answer by 1, 2 and 8 years on three photos. The largest is 8, so the normalised values are 0.125, 0.25 and 1.0, with a mean of about 0.46.

![Figure 2 from Imgrund et al.: mean normalised deviation against corruption severity for eight age estimators on AgeDB, FG-Net, CelebA and VideoScrape](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-fig1.webp)

Read the orange CelebA curve in each panel. For most VLMs it sits well below the other datasets. For the two supervised models (top left) it does not stand apart in the same way.

On Qwen-VL 2.5, LLaVA 1.5, Gemma 3, Gemma 4 and Gemini 3 Flash, predictions on the celebrity images are the hardest to move. Qwen 3.5 is the exception: its CelebA curve is close to FG-Net and VideoScrape, and only AgeDB is more fragile.

The practical lesson is blunt. A robustness score measured on celebrity photos partly measures memory. It says little about how the system behaves on a stranger's blurry selfie, which is the case that matters for age gating.

The adversarial results are worse in absolute terms. The paper reports that every model is reliably attacked with a perturbation budget below 1/255, which is under one intensity step per pixel.

The authors also say that rewording the prompt, including telling the model to ignore what it knows about the person, did not change the behaviour. No numbers are given for that experiment.

## Strangers get the shortcut too

You might expect the problem to vanish on FG-Net, where nobody is famous. It does not.

![Figure 3 from Imgrund et al.: distribution of absolute age error on FG-Net for Gemma 4, Gemma 3 and MiVOLO](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-fig2.webp)

MiVOLO's errors form one peak near zero. The Gemma curves have a long second shoulder, clearest for Gemma 3, with a lot of mass between 10 and 20 years of error.

A model that only misjudged faces would tend to give one broad hump. Two humps suggest two behaviours. The authors' hypothesis is that the model sometimes decides a stranger looks like someone it knows and answers for that person.

That is a hypothesis at this stage. The plot shows that something splits the errors, not what.

## Task activation steering

### The problem and the analogy

Prompting did not help, retraining is expensive, and unlearning celebrity knowledge costs accuracy elsewhere. So the authors intervene inside the model at inference time.

The analogy is a railway switch. The same question can be routed down a "look at the face" track or a "recall the biography" track. You do not rebuild the railway, you push the switch.

### Task vectors

The idea comes from the work of Hendel, Geva and Globerson on task vectors. A language model's forward pass can be thought of as two steps: first form an internal description of the task, then apply it to the input. This paper lets that description depend on the image too:

$$
f(x) = a\bigl(x,\; t(x, p)\bigr)
$$

Here $p$ is the prompt, $t(x,p)$ is the task vector, and $a$ is the rest of the computation. The task vector is read from the activations at the **last prompt token**, across **all layers in the first half of the model**. Hendel et al. used a single layer; taking half the stack avoids searching for the right one.

Average it over recognised people to get $t_k$, and over everyone else to get $t_{\neg k}$:

$$
t_k = \mathbb{E}_{x \sim K_f}\, t(x, p), \qquad t_{\neg k} = \mathbb{E}_{x \sim X \setminus K_f}\, t(x, p)
$$

![Figure 4 from Imgrund et al.: task vectors are averaged over known and unknown identities, then their difference is added back during inference](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-fig3.webp)

The left half of the figure builds the two averages. The right half adds one and subtracts the other while a new image is being processed.

### The steering rule

$$
f(x \mid \neg k) \approx a\bigl(x,\; t(x, p) + \alpha \cdot (t_{\neg k} - t_k)\bigr)
$$

Read it as: take whatever internal state this image produced, and push it along the direction that leads from "I know this person" to "I do not". The strength $\alpha$ is set to 3 for every model, tuned by hand on a separate set of celebrity and non-celebrity photos. The size of that set is not reported.

The vector sum looks harmless, so work it through in two dimensions. These numbers are mine. Put $t_k$ at (0, 0) and $t_{\neg k}$ at (2, 0), and let an image produce $t$ at (0.5, 1).

With strength 3 the push is three times (2, 0), so the steered state is (6.5, 1). Its distance to $t_{\neg k}$ is now about 4.6, up from 1.8. The point started near the "known" mean and ended far past the "unknown" mean, farther from both than before.

![Two-dimensional sketch of steering with strength 3: a sample near the known-identity mean is pushed by three times the gap between the means and lands beyond the unknown-identity cluster](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-2.webp)

That is what the written formula implies, not something the paper measures. A strength above 1 may work well because it overshoots, but it then matters whether the direction is really about identity or also carries other things that change with it. As written, the push is also applied to every image, including those that never took the shortcut.

## Looking inside: how far along the axis is each image?

To see which images sit near which mean, the paper defines a one-number score:

$$
\Delta_k(t) = \lVert t - t_{\neg k} \rVert - \lVert t - t_k \rVert
$$

The text then says that vectors closer to the shortcut give $\Delta_k \lt 0$. As printed, the formula does the opposite. If $t$ sits next to $t_k$, the second distance is small, so the difference is positive.

In my 2D example, the original point is 1.8 from $t_{\neg k}$ and 1.12 from $t_k$. The formula gives about +0.68 for a point that is closer to the shortcut. The plot below agrees with the text and not the equation, so I read it as a swapped sign in equation 8.

![Figure 5 from Imgrund et al.: left, densities of the axis score for known and unknown identities, FG-Net and VideoScrape on Gemma 4; right, FG-Net error distributions with and without steering](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-fig4.webp)

On the left, known identities (blue) and unknown identities (red) separate well for Gemma 4, with peaks at roughly -12 and +12 by eye. FG-Net (black) sits near the unknown group. VideoScrape (pink) is a narrow peak in between, overlapping both.

The authors then count samples that look like "known" and unlike "unknown". The test is that the probability of belonging to the unknown distribution is below 0.1 while that of the known distribution is above 0.1.

| Dataset | LLaVA 1.5 | Qwen-VL 2.5 | Gemma 3 | Qwen 3.5 | Gemma 4 |
|---|---|---|---|---|---|
| FG-Net | 6.98% | 0.58% | 0.00% | 1.16% | 1.16% |
| VideoScrape | 6.82% | 0.00% | 0.91% | 17.73% | 10.91% |

The striking entry is Qwen 3.5 on VideoScrape: nearly 18% of photos of people it cannot know look like recognised identities.

One bookkeeping point. The text says VideoScrape has 200 images, the demographics table adds up to 215 (my sum), and these percentages fit a denominator of 220. The FG-Net row fits 172, while the table's FG-Net subsample adds up to 148. The conclusions probably survive, but the counts should be fixed.

## Results

### Mean absolute error

Mean absolute error (MAE) is the average number of years between prediction and label. Lower is better.

| Dataset and variant | LLaVA 1.5 | Qwen-VL 2.5 | Gemma 3 | Qwen 3.5 | Gemma 4 |
|---|---|---|---|---|---|
| AgeDB default | 9.21 | 8.94 | 8.48 | 13.52 | 6.50 |
| AgeDB steered | 8.93 | 7.78 | 8.01 | 10.72 | 6.73 |
| FG-Net default | 7.06 | 9.03 | 8.36 | 8.80 | 5.23 |
| FG-Net steered | 7.13 | 7.02 | 6.24 | 7.17 | 5.08 |

Standard errors are about 0.04 to 0.09 on AgeDB and 0.35 to 0.58 on FG-Net. Gemini 3 Flash is absent because steering needs access to activations.

![Bar chart of the relative change in mean absolute error from steering for ten model and dataset pairs, with two bars below zero](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-3.webp)

The big wins are Gemma 3 on FG-Net (25.36% lower error), Qwen-VL 2.5 on FG-Net, and Qwen 3.5 on both datasets. These are roughly 1.6 to 2.8 years of MAE, which is large for this task.

The rest is modest or negative. Gemma 4 on AgeDB gets worse, from 6.50 to 6.73, and with standard errors of 0.04 that looks like a real regression. LLaVA on FG-Net is slightly worse and Gemma 4 on FG-Net slightly better, both inside the noise.

Averaging the ten relative changes from the rounded table, I get 10.7%, against the paper's 10.8%, which is consistent with rounding. Split by dataset it is about 7.7% on AgeDB and 13.6% on FG-Net.

Note also that the strongest unsteered model, Gemma 4, gains little or loses. The paper reports larger AgeDB improvements for correctly identified people than for misidentified ones, without giving those numbers.

### What the right half of Figure 5 adds

The dashed curves are unsteered and the solid ones steered, on FG-Net. Gemma 3's flat, two-shouldered curve becomes more peaked at low error. Gemma 4 barely changes. That matches the table.

## The result that does not fit

The authors conclude that the identity shortcut is the reason for the bimodal errors. Their own two tables make this harder to accept, and they say there is "no clear correlation" between shortcut rate and gain.

![Scatter plot of shortcut detection rate against error reduction on FG-Net: the largest gains come from models with almost no flagged samples](/imgs/blogs/when-a-zero-shooter-cheats-improving-age-estimation-via-activation-steering-4.webp)

Gemma 3 has 0.00% of FG-Net samples flagged and the largest gain, 25.36%. LLaVA has the most flagged samples, 6.98%, and gets slightly worse. Qwen-VL has 0.58% flagged and gains over 22%. Qwen 3.5 and Gemma 4 share the same 1.16% rate and gain 18.5% and 2.9%. The dashed arrow in the plot is a hypothetical trend for comparison, not paper data.

If the gain came only from rescuing flagged samples, it could not happen with zero such samples. I see three readings:

1. **The detector is too strict.** The 0.1 thresholds miss most shortcut cases, so the true rate is much higher than the table says.
2. **The shortcut is graded.** Identity retrieval influences many predictions a little, without moving any vector fully into the "known" region.
3. **The vector does something else.** The difference of means may also encode properties that differ between the two groups, such as image quality, photo era, pose or age range. Pushing along it could improve calibration with no identity involved.

The paper does not separate these. The second or third could easily be true, and they lead to very different conclusions about mechanism.

## Critique

### What is strong

The phenomenon is concrete, easy to reproduce and important. Anyone benchmarking a VLM on celebrity-heavy face data should worry about it.

The robustness asymmetry is a neat diagnostic that needs no access to internals. If accuracy survives heavy corruption on one dataset and not another, ask what the model is really reading. VideoScrape is also a sensible idea for a set that cannot have been memorised.

The fix costs almost nothing at inference time, and it moves error in the right direction in most cells.

### What is weak

- **No control direction.** A random vector, or the difference between two random halves of the data, scaled to the same norm, would show whether this particular direction matters. A push of this size could change outputs by itself.
- **Possible overlap between building and testing.** The known and unknown distributions are described on AgeDB, and steering is evaluated on AgeDB. The paper does not say the images used for the averages are held out.
- **One strength, tuned by hand.** There is no sweep over $\alpha$ and no report of the validation set size.
- **Unclear sample counts.** AgeDB's standard errors are about ten times smaller than FG-Net's, which suggests far more images than the matched subsample described in the appendix. The paper does not state the number.
- **Very few children.** The motivation is protecting minors, but in the VideoScrape demographics all the bins up to age 20 together hold 15 of 215 images (my sum). No result is reported for under-18 decisions.
- **Memorisation inference.** The authors argue that because robustness is similar on AgeDB, FG-Net and VideoScrape, the benchmarks must be absent from training data. That does not follow, and AgeDB is a celebrity set by their own description.

The authors list two limitations themselves: the method needs open weights, and only age is studied. They expect similar shortcuts for gender, height and weight, which is untested.

### What would change my mind

I would accept "the identity direction is what helps" if three things held. A norm-matched control direction gives no comparable gain. Steering helps far more on samples where the model does name a person than on samples where it says "Unknown". And the gain survives when the two means are computed on identities that never appear in evaluation.

If instead a random or quality-based direction matched the gain on Gemma 3 FG-Net, I would treat the method as a useful recalibration trick and the mechanism as open.

## Takeaways for practitioners

- **Test on people the model cannot know.** For any attribute read from a face, include a set collected after the knowledge cutoff.
- **Treat suspicious robustness as a bug report.** Stability under heavy noise can mean the answer is not coming from the input.
- **Ask for a name first.** A cheap "do you know this person" probe tells you which predictions deserve doubt.
- **Verify steering per model.** One direction recipe and one strength helped some models a lot and hurt another. Measure on your own model before shipping.
- **Do not rely on this for age gating.** The authors say error under small perturbations is unacceptable for security-critical use, and I agree with their caution.

The code link in the paper is an anonymised review copy at `anonymous.4open.science/r/identity-shortcut-4D53`.

## References

- Imgrund, Hanfeld, Kireev, Rieck. [When a Zero-Shooter Cheats: Improving Age Estimation via Activation Steering](https://arxiv.org/abs/2605.17658). arXiv 2605.17658, NeurIPS 2026.
- Hendel, Geva, Globerson. In-Context Learning Creates Task Vectors. Findings of EMNLP 2023.
- Hendrycks and Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019.
- Related on this site: [activation steering decoding against hallucination in vision-language models](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language), [FairSteer: inference-time debiasing with dynamic steering](/blog/paper-reading/ai-interpretability/fairsteer-inference-time-debiasing-for-llms-with-dynamic-activation-steering), and [a geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).
