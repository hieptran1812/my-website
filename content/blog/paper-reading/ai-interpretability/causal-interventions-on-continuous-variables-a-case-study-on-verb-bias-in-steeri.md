---
title: "Causal Interventions on Continuous Variables: Editing Verb Bias Inside Steering Vectors"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How to set a graded feature, not just a yes-or-no one, to a counterfactual value inside an activation vector, what this EMNLP 2026 case study shows with verb bias, and where its own tables and code complicate the story."
tags: ["paper-reading", "interpretability", "steering-vectors", "causal-intervention", "in-context-learning", "structural-priming", "function-vectors", "linear-probes", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Causal Interventions on Continuous Variables: A Case Study on Verb Bias in Steering Vectors for In-Context Learning"
  authors: "Zhenghao Herbert Zhou, R. Thomas McCoy, Robert Frank"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.989/"
---

> [!tldr]
> - Most causal interventions flip a yes-or-no feature. This paper sets a graded one, verb bias, to any value you like inside a steering vector.
> - The recipe is PCA, a regression that reads the value off 50 principal components, and the smallest step along the top 5 of them that makes the readout say the target.
> - In Llama-2-13B, editing the value changes downstream sentence preference in the predicted direction, and mirroring the value flips the trend across verbs.
> - The paper also edits a signed "prediction error" variable, and concludes that the ingredients of error-driven adaptation are present but not used by plain vector addition.
> - My reading: the verb-bias result is real but the controls are thin. With one prime sentence, one of the two priming directions is flat in the paper's own table, and the error-signal pattern is mostly what any linear edit would produce.

## A feature that is a number, not a label

Interpretability researchers like to prove that a model uses some feature by editing it. You find the direction that encodes grammatical number, push the activation from singular to plural, and watch whether the verb agreement changes. The feature has two values, so the edit has two destinations.

Plenty of things a model tracks are not like that. They are degrees. The paper takes one of the cleanest examples from psycholinguistics: **verb bias**.

English often lets you say the same thing two ways. "I gave her a book" is the **double object** form (DO). "I gave a book to her" is the **prepositional dative** (PD). Verbs differ in which they prefer, and the preference is a matter of degree.

The authors measure the preference directly in the model. For a pair of sentences that differ only in structure, they compute

$$
\text{RawPref}(t)=\frac{p(t_{\text{PD}})}{p(t_{\text{PD}})+p(t_{\text{DO}})}
$$

where $p(t_{\text{PD}})$ is the probability the language model assigns to the whole PD version of target sentence $t$, and $p(t_{\text{DO}})$ the probability of the DO version. A value near ${1}$ means the model leans PD, near ${0}$ means it leans DO. Averaging over all sentence pairs for a verb $v$ gives its bias $b_v$.

A tiny example. Suppose the model gives the PD version of a "showed" sentence probability 0.0002 and the DO version 0.0058. Then RawPref is 0.0002 divided by 0.0060, about 0.03, which is where the paper's SHOW sits.

![Number line of the 22 verbs placed by verb bias, from SHOW near 0.03 to DESIGN near 0.80](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-1.webp)

The dots above come from the bias file in the authors' code release. The 22 verbs spread from SHOW (0.03) to DESIGN (0.80), with a mean of about 0.34 (my average). A yes-or-no probe would have to cut this line somewhere and throw the rest away.

## Why priming makes it testable

A representation is only interesting if something downstream depends on it. The paper's lever is **structural priming**: after you hear a sentence in one structure, you are more likely to use that structure again. Humans do this, and language models do it too.

Priming has a second property that matters here. In humans, a *surprising* prime has a bigger effect. A PD sentence with a verb that hates PD should push harder than a PD sentence with a verb that loves it. This is the **inverse frequency effect** (IFE), and it is the usual signature of learning driven by prediction error.

The same group had earlier reported the IFE in LLM in-context priming ([Zhou et al., 2025](https://aclanthology.org/2025.naacl-long.586/)), and argued that priming is a form of in-context learning with an error-driven update. So the questions here are two. Does a steering vector carry the verb bias? And does it carry the error-driven update too?

## Building the steering vector

A **steering vector** (also called a task or function vector) is a hidden state captured from an in-context prompt and then added into a different run. If you want the background on what heads make such vectors work, see [the post on task recognition and task learning](/blog/paper-reading/ai-interpretability/localizing-task-recognition-and-task-learning-in-in-context-learning-via).

The construction here:

1. Pick a verb $v$ and a structure $s$, either DO or PD.
2. Write $n+1$ sentences with that verb and structure, sharing no content words except the verb.
3. Treat the first $n$ as primes and the last as the query, and read the hidden state at the query's verb, at layer $l$.
4. Average over 10 such sequences to get one vector $\bar\theta^{\,l}_{\langle v,s\rangle}$.
5. In a new run with no primes at all, add that vector to the target sentence's hidden state at its verb, at the same layer.

The dataset has 22 ditransitive verbs and 23,100 synthetic DO and PD sentences. The reported model is Llama-2-13B (40 layers, 5,120 hidden dimensions). The authors say Llama-3 1B and 8B showed no qualitative difference, but those results are not shown.

They extract 50 vectors for each verb and structure pair, which makes 2,200 vectors, and test each against a fixed set of 250 target pairs per verb. Target pairs that reuse the prime verb are excluded, so the effect cannot be simple word repetition. The released code also uses a pronoun-recipient version of the corpus ("brought a pie to him"), a detail I did not find in the paper.

"Primed preference" is the same ratio as before, measured with the vector injected. Priming succeeds if PD-prime vectors raise it above RawPref and DO-prime vectors push it below.

![Figure 2 from Zhou et al. (2026): raw and primed PD preference for 22 target verbs at layer 10 and layer 20](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-fig2.webp)

The figure above shows the clean version of the story. At layer 10 (top) both kinds of vector often shift in the same direction. At layer 20 (bottom), red PD-primed dots sit above blue raw dots and green DO-primed dots sit below.

One thing to hold on to: the paper's caption does not say how many prime sentences were used. The filename of this plot in the code release indicates $n=7$. That matters, as the next section shows.

## Experiment 1, read with the table open

The paper summarizes Experiment 1 as: from layer 15 onward, all verbs show the expected priming in both directions. Table 1 in the appendix lets you check this. It reports the **priming effect** (primed preference minus raw preference), averaged over target verbs.

![Line chart of priming effect by layer for one prime sentence and for seven prime sentences](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-4.webp)

| Layer | n=1 PD-prime | n=1 DO-prime | n=7 PD-prime | n=7 DO-prime |
| --- | --- | --- | --- | --- |
| 5 | -0.084 | -0.098 | -0.068 | -0.095 |
| 10 | -0.081 | -0.114 | -0.027 | -0.105 |
| 15 | -0.044 | -0.152 | +0.143 | -0.172 |
| 20 | -0.002 | -0.176 | +0.192 | -0.248 |
| 30 | -0.005 | -0.175 | +0.231 | -0.257 |
| 35 | 0.000 | -0.161 | +0.238 | -0.263 |

With seven primes the claim holds: from layer 15 on, both directions work, and the table reports 100% of target verbs correct each way.

With **one** prime it does not. The PD-prime effect is negative at layers 5 to 15 and indistinguishable from zero at layers 20 to 35. At layer 20 it is -0.002 with a 95% interval of -0.012 to 0.009, and only 54.5% of verbs move the right way, which is a coin flip. DO-prime vectors work; PD-prime vectors do nothing on average.

This is not a footnote, because the headline plot for Experiment 2 uses layer 20 with **one** prime sentence. When the paper says the standard priming effect "continues to be observed" there, what the plot shows is PD vectors sitting higher than DO vectors. Higher than DO is not the same as higher than no steering.

## The method: set a graded variable to a chosen value

Now the core contribution. You have vectors $h_i \in \mathbb{R}^d$, each with a number $y_i$. You want a new vector $h_i'$ whose encoded value is some target $y_i^*$, changed as little as possible.

![Figure 3 from Zhou et al. (2026): PCA, z-normalization, regression, counterfactual edit and inverse transforms](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-fig1.webp)

### Step 1: shrink the space

*Problem.* There are 2,200 vectors in 5,120 dimensions, and only 22 distinct labels. A regression in the full space would have endless ways to fit the labels using noise.

*Mechanism.* Run PCA and keep 50 components, giving $z_i$. Then standardize each component, $\tilde z_{ij}=(z_{ij}-\mu_j)/\sigma_j$, where $\mu_j$ and $\sigma_j$ are that component's mean and standard deviation.

Standardizing means a step of size 1 costs the same along every component. Without it, "smallest edit" would be dominated by whichever component happens to have the largest raw variance.

### Step 2: fit a readout

Verb bias lives in $(0,1)$, so the authors use beta regression with a logit link:

$$
\hat\eta_i = g(\hat y_i) = \beta_0 + \beta^\top \tilde z_i,
\qquad g(y)=\log\frac{y}{1-y}
$$

Here $\hat y_i$ is the predicted bias, $\hat\eta_i$ is the same prediction on the unbounded logit scale (call it the *score*), $\beta_0$ is an intercept, and $\beta \in \mathbb{R}^{50}$ is the direction along which the score changes. For signed variables that are not confined to $(0,1)$, they use ordinary least squares and drop $g$.

### Step 3: take the smallest step that hits the target

You want the new score to equal $\eta_i^*=g(y_i^*)$, editing only a chosen set $S$ of components:

$$
\Delta\tilde z_i = \frac{\eta_i^* - \hat\eta_i}{\lVert\beta_S\rVert_2^2}\,\beta_S,
\qquad \tilde z_i' = \tilde z_i + \alpha\,\Delta\tilde z_i
$$

$\beta_S$ is $\beta$ with every coordinate outside $S$ set to zero. The strength $\alpha$ is fixed at ${1}$, meaning "go all the way". $S$ is the 5 components with the largest coefficients (after an optional Lasso filter).

Why this formula? The score is linear, so moving perpendicular to its level lines is the shortest way to change it. Any sideways component is wasted motion.

![2D sketch of level lines of the readout, a point moved perpendicular to them, and a longer alternative path](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-2.webp)

The dots in this sketch are illustrative points I made up to stand for steering vectors. They are not data from the paper.

*Worked example* (my numbers, not the paper's). Take two components with $\beta=(1.2,\,0.5)$, $\beta_0=0$, and a vector at $\tilde z=(-0.5,\,0.2)$. Its score is $1.2\times(-0.5)+0.5\times 0.2=-0.50$. To reach a score of $+0.50$ you divide the gap of 1.00 by $1.2^2+0.5^2=1.69$ and multiply by $\beta$, giving a step of about $(0.71,\,0.30)$. The new point is $(0.21,\,0.50)$, and its score is $+0.50$.

Finally, undo the two transforms: $h_i'=\text{PCA}^{-1}(\sigma\tilde z_i'+\mu)$. The paper reports that editing the top 1, the top 5 or all components made no significant difference.

This is a cousin of concept erasure methods such as INLP and LEACE, which also use a linear readout to find a direction. Erasure removes the information. This sets it to a value, which is a different and in some ways stronger test.

### Step 4: what gets compared

Four conditions, each defined by the value the readout is told to report:

| Condition | Target bias for verb $v$ | Predicted pattern across verbs |
| --- | --- | --- |
| Unchanged | $b_v$ | the natural trend |
| Flip | $1-b_v$ | trend reversed |
| Fully PD | ${1}$ | flat, high |
| Fully DO | ${0}$ | flat, low |

For each condition they plot the primed PD preference for each prime verb against that verb's $b_v$ and fit a line. The slope says how much the verb's own bias matters.

## Experiment 2: the trend flips

![Figure 4 from Zhou et al. (2026): four intervention conditions for PD primes and DO primes at layer 20](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-fig3.webp)

This is the paper's best figure. The numbers below are for layer 20 with one prime, from appendix Table 2.

| Condition | PD primes: slope, intercept | DO primes: slope, intercept |
| --- | --- | --- |
| Unchanged | 0.278, 0.251 | 0.160, 0.117 |
| Flip | -0.273, 0.522 | -0.233, 0.313 |
| Fully DO | 0.010, 0.139 | 0.010, 0.073 |
| Fully PD | -0.028, 0.608 | -0.065, 0.453 |

The blue Unchanged line rises: vectors from PD-leaning verbs give more PD preference. Under Flip the line falls. Under the two saturated conditions it is nearly flat, so the differences between verbs are gone.

So the direction the regression found does control the output, in a graded way, and you can predict what a new setting will do. That is the claim, and the data support it.

The effect also shows up at layer 5, earlier than priming itself does. The authors infer that verb bias is available early as a property of the word, while combining it with the observed structure happens later.

### What a mirror image predicts

There is a simple check the paper does not run. If the edit does nothing more than relabel a vector's bias from $b_v$ to $1-b_v$, and the natural trend is $c+s\,b_v$, then the flipped line should be its mirror image:

$$
c + s\,(1-b_v) = (c+s) - s\,b_v
$$

where $c$ and $s$ are the Unchanged intercept and slope. So Flip should have slope $-s$ and intercept $c+s$.

![Predicted mirror-image lines against measured flip lines at layer 20 and layer 30](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-5.webp)

For PD primes at layer 20 the prediction is slope -0.278 and intercept 0.529. The measured values are -0.273 and 0.522 (my calculation from Table 2). That is an impressively close match.

At layer 30 it breaks. The prediction is -0.260 and 0.514, while the measured line is -0.514 and 0.640, about twice as steep. For DO primes at layer 20 the measured flip (-0.233) is also steeper than the mirror (-0.160). So in later layers the edit is not just reproducing natural differences between verbs. It pushes harder than nature does.

### The saturated conditions aim very far out

Now look at what "fully PD" means on the logit scale. The score of $1$ is infinite, so a real implementation must clip. The released code clips to 0.0001 and 0.9999, which puts the targets at scores of about -9.2 and +9.2. The paper does not mention the clipping.

![Number line of readout scores showing real verbs between about -3.4 and 1.4 and the full edits at -9.2 and 9.2](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-3.webp)

Real verb biases from 0.03 to 0.80 cover scores of roughly -3.4 to +1.4 (my calculation). The saturated edits go far past anything the regression was fitted on.

That helps explain why those lines are flat: the edit swamps the verb's own signal. It also explains why the ends are extreme. At layer 30 the fully PD intercept reaches 0.878. A flat line under a huge push shows the direction has a strong effect, not that it behaves like a calibrated bias dial out there.

### Unchanged is not untouched

The paper describes Unchanged as keeping the original verb bias information. In the released code, Unchanged goes through the same edit function as the other conditions, with the target set to the verb's measured $b_v$. So the vector's predicted bias is replaced by the true label, and the vector is rebuilt from 50 principal components.

That keeps the four conditions comparable with each other, which is good. It also means none of them is the raw steering vector. The Unchanged slope is partly a product of writing $b_v$ into the vectors, so it is weaker evidence about what the raw vectors do on their own.

## Experiment 3: editing the surprise

The IFE says surprising primes should push harder. In Figure 4 terms, the Unchanged slope should be **negative**: a PD prime with a DO-leaning verb should push most. It is positive. The vectors behave like a stored structural preference that is added on top, not like an update that scales with surprise.

The authors then ask whether the ingredients for surprise are at least in there. They define a signed error:

$$
e = b_v - s, \qquad s=\begin{cases}1 & \text{PD prime}\\ 0 & \text{DO prime}\end{cases}
$$

So $e\in(-1,1)$. A DO prime with a verb biased 0.8 toward PD gives $e=+0.8$, a big surprise pointing toward DO. A PD prime with a verb biased 0.03 gives $e=-0.97$.

They fit ordinary least squares for $e$, then edit: Flip sets $e'=-e$, and the two saturated conditions set $e'=-1$ for PD and $e'=1$ for DO. (The released code defaults to a magnitude of 0.95 unless overridden.) Because Unchanged already contains a priming effect, they plot the *change* from Unchanged.

![Figure 6 from Zhou et al. (2026): error-signal interventions on DO primes at layer 10 and layer 15](/imgs/blogs/causal-interventions-on-continuous-variables-a-case-study-on-verb-bias-in-steeri-fig4.webp)

At layer 10 the four lines sit on top of each other (slopes 0.235 to 0.266). At layer 15 they separate: Unchanged 0.209, Flip 0.424, DO 0.235, PD 0.378. The paper reads this as the error signal becoming causally usable at layer 15, although prime structure can be decoded from the vectors well before that.

The predicted ordering, confirmed in the paper's Figure 5, is that the change in slope is largest for Flip, then PD, then DO, all positive.

### How much of that ordering is free

Here is the part I would push on. Suppose the edit direction has *any* steady effect: each unit of decrease in $e$ raises PD preference by $k$. For DO primes, $e=b_v$. Then the change from Unchanged is:

| Edit | Change in $e$ | Change in preference | Slope in $b_v$ | Value at $b_v=0$ |
| --- | --- | --- | --- | --- |
| Flip | $-2b_v$ | $2k\,b_v$ | $2k$ | ${0}$ |
| PD | $-1-b_v$ | $k\,(1+b_v)$ | $k$ | $+k$ |
| DO | $1-b_v$ | $-k\,(1-b_v)$ | $k$ | $-k$ |

Flip having twice the slope, a near-zero intercept, and PD and DO having opposite intercepts all follow from arithmetic (my derivation). The one thing this toy model does not give is a DO slope smaller than the PD slope, and the paper explains that with a floor: preference is already low, so it cannot fall much.

The layer-15 numbers fit well. Flip's change in slope is 0.215, and PD plus DO is 0.169 plus 0.026, or 0.195. In the layer-wise summary of Figure 5 (which the release labels as seven primes) the match is looser but the shape is similar.

So the result that carries information is that the direction has an effect from layer 15 and not at layer 10. The detailed pattern across conditions is not independent evidence for error-driven computation.

### The decoding score has a high floor

The appendix supports the error variable with a leave-one-verb-out probe: fit on 21 verbs, predict the held-out one, and rank-correlate. The signed-error correlation peaks at 0.91 in layers 17 to 23. The paper text says values are averaged per held-out verb. The released code instead averages per verb **and structure**, giving 44 points.

Under that scoring, $e$ is negative for every PD point and positive for every DO point. A probe that knew only the prime structure, with nothing about the verb, would already reach a Spearman correlation of about 0.87 (my calculation). So 0.91 says little about verb bias being combined with structure. The authors do note that the signed error is partly dominated by prime structure.

By contrast, the verb-bias probe cannot be gamed this way. It reaches about 0.8 around layer 10 on held-out verbs, which is good evidence that the direction generalizes and is not just verb identity. Note that the intervention itself is fitted on all 22 verbs, so the editing results are not held-out.

## Strengths, weaknesses, and what would change my mind

**What is strong**

- The question is good. Graded features are everywhere, and "set it to this value" is a sharper test than "remove it".
- The method is short and reproducible: PCA, one regression, one closed-form step.
- Flip is a well-chosen counterfactual. A generic push toward PD could not reverse a trend across verbs.
- The authors report the negative result on the IFE plainly, and code is public.

**What is weak**

- There is no random-direction control. An edit of the same size along a random direction in the same 50 components would show how much of the flattening is just disruption.
- There is no raw-vector condition in Experiments 2 and 3.
- With one prime, PD-prime vectors have no net effect at the layer used for the headline figure.
- The saturated targets are far outside the data.
- One model family, one alternation, 22 verbs, one extraction position. The authors name the position limit themselves.

One more wrinkle on the negative result. With seven primes and DO primes, the Unchanged slope shrinks with depth (0.237 at layer 5, 0.033 at layer 20) and turns slightly negative at layers 30 and 35 (-0.010 and -0.017, the last with an interval excluding zero). That is the IFE's direction, though tiny. "Steering vectors do not produce the IFE" is safe for the layer-20, one-prime plot, and less tidy across the whole table.

**What would change my mind.** I would read the verb-bias result as solid if a random direction of equal step size left the slopes unchanged, and if Flip still reversed the trend when the regression was fitted without the verb being edited. I would accept the error-signal reading if the effect showed something a single linear direction cannot produce, such as a negative Unchanged slope recovered by the edit.

## What to take from it

If you want to run this on your own graded variable (difficulty, confidence, sentiment strength), the recipe is cheap. Add the controls the paper leaves out:

1. Report the raw vector next to the rebuilt one.
2. Add a random direction with a matched step.
3. Keep targets inside the range you observed, or say that you did not.
4. Fit the edit direction on held-out items.
5. Write down what a purely linear effect predicts *before* you read your conditions as evidence for a mechanism.

The wider lesson matches [work on why linear concept directions arise at all](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models): a direction can carry a value and respond predictably to edits without telling you that the model computes with it that way. The paper draws the same line between information that is present and information that is used.

## References

- Zhou, McCoy and Frank, [Causal Interventions on Continuous Variables: A Case Study on Verb Bias in Steering Vectors for In-Context Learning](https://aclanthology.org/2026.emnlp-main.989/), EMNLP 2026. I read the ACL Anthology PDF.
- Authors' code: [herbert-zhou/contVar_intervention_ICL](https://github.com/herbert-zhou/contVar_intervention_ICL). Statements about clipping, the Unchanged condition and probe grouping come from reading it, not from running it.
- Zhou, Frank and McCoy, [Is In-Context Learning a Type of Error-Driven Learning?](https://aclanthology.org/2025.naacl-long.586/), NAACL 2025.
- On this site: [task recognition and task learning heads](/blog/paper-reading/ai-interpretability/localizing-task-recognition-and-task-learning-in-in-context-learning-via), [task-oriented information removal in ICL](/blog/paper-reading/ai-interpretability/mechanism-of-task-oriented-information-removal-in-in-context-learning), and [the origins of linear representations](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models).
