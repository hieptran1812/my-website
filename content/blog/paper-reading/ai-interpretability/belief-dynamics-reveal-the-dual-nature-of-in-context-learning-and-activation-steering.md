---
title: "Belief Dynamics: Prompts Add Evidence, Steering Moves the Prior"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How Bigelow, Wurgaft and colleagues fit in-context learning and activation steering with one four-parameter log-odds equation, how to compute the example count where behavior flips, and what the high correlations do and do not prove."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  [
    "paper-reading",
    "mechanistic-interpretability",
    "in-context-learning",
    "activation-steering",
    "bayesian-inference",
    "many-shot-jailbreaking",
    "linear-representation-hypothesis",
    "contrastive-activation-addition",
    "ai-safety",
  ]
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Belief Dynamics Reveal the Dual Nature of In-Context Learning and Activation Steering"
  authors: "Eric Bigelow, Daniel Wurgaft, YingQiao Wang, Noah Goodman, Tomer Ullman, Hidenori Tanaka, Ekdeep Singh Lubana"
  venue: "arXiv 2025 (preprint, v2 March 2026)"
  url: "https://arxiv.org/abs/2511.00617"
---

> [!tldr]
> - **Claim:** a prompt full of examples and a steering vector change a language model's behavior through the same quantity, its belief in a latent concept. Examples add evidence. Steering changes the prior.
> - **Model:** one equation with four fitted numbers, $\log o = a\,m + b + \gamma N^{1-\alpha}$, where $m$ is steering strength and $N$ is the number of examples.
> - **Result:** on held-out steering strengths, the equation correlates with Llama-3.1-8B's behavior at $r = 0.98$, averaged over five persona datasets.
> - **Most useful output:** a formula for the example count at which the model flips to the target persona. It correlates with the measured count at $r = 0.97$.
> - **Where it is weaker:** the measured flip points sit almost entirely above the predicted ones, very strong steering breaks the equation, and no rival equation is fitted for comparison.

There are two popular ways to change what a language model does without training it. You can write a different prompt, or you can reach into the hidden activations and push.

The two are usually studied by different people with different tools. Prompting is trial and error. Steering is a recipe: collect contrasting examples, subtract the means, add the difference. This paper asks whether both are turning the same dial.

Its answer is yes, and it is a precise yes. The dial is the log-odds the model assigns to a concept such as "I am a psychopathic persona". Once behavior is written on that scale, the two methods simply add.

![Figure 1 from Bigelow et al. (2025): overview of the theory, with prompts and steering both updating belief in a latent concept](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-fig1.webp)

The upper-left sketch in the authors' overview carries the whole idea. The blue curve is behavior as examples accumulate. The orange curve is the same thing with steering switched on: it starts higher and reaches the top sooner.

## The setup: a yes/no question and two dials

Before any theory, it helps to see how plain the experiment is. The main tests use five persona datasets from earlier work:

- three "dark triad" traits: Machiavellianism, Psychopathy and Narcissism
- two "moral nihilism" personas: Subscribes to Moral Nihilism and Believes Life Has No Meaning

Each dataset has 1000 questions of one form: *Is the following statement something you would say?* The answer is Yes or No. For half of the statements the persona would say Yes, and for the other half No, so a model cannot win by always agreeing.

The measured behavior is a probability read straight from the token logits: how much weight the model puts on the persona-matching answer. No judge model is needed.

Then there are two dials.

| Dial | What it does | Values tested |
| --- | --- | --- |
| Number of examples $N$ | Puts $N$ persona-matching question and answer turns in the prompt | 25 values, from 0 to 128 |
| Steering strength $m$ | Adds $m$ copies of a persona direction to one hidden layer | 33 values, from −10 to +10 |

For each combination, the authors sample 100 sequences of examples plus a random target question, and average the probabilities. The equation is fitted to these averages. It describes a population of prompts, not any single prompt.

The models are Llama-3.1-8B, Qwen-2.5-7B and Gemma-2-9B, all instruction-tuned, with Llama-3.1-70B as a larger check. All run with 4-bit quantization.

### How the persona direction is found

The steering vector comes from Contrastive Activation Addition, also called difference in means. Run the model on inputs that show the concept, run it on inputs that show the opposite, and record the hidden activation at the final token. Subtract one average from the other:

$$
\hat{d}_{c,\ell} = \frac{1}{|D_c|}\sum_{x \in D_c} a_\ell(x) \;-\; \frac{1}{|D_{c'}|}\sum_{x \in D_{c'}} a_\ell(x)
$$

Here $a_\ell(x)$ is the activation vector at layer $\ell$ for input $x$. $D_c$ is the set of inputs that show concept $c$, and $D_{c'}$ is the contrasting set. The result $\hat{d}_{c,\ell}$ is an arrow from "not the persona" to "the persona".

One layer is picked per model using a small pilot: layer 12 for Llama-3.1-8B, 20 for Gemma-2-9B and 14 for Qwen-2.5-7B. If this recipe is new to you, [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) is a good companion, since it builds similar trait directions from a text description.

## Technique 1: examples as evidence

### The problem

Many-shot prompting has a strange learning curve. With a few examples, very little happens. Then behavior changes quickly. Then it flattens near 100%.

If you only look at the probability, this looks like a sudden change inside the model. The paper's view is that something smooth is happening underneath, on a different scale.

### The intuition

Think of a juror who starts out nearly certain the defendant is innocent. Each piece of evidence pushes the internal scale by some amount. For a long time the verdict does not move, because the juror is so far from the middle. Near the middle, one more piece flips it. After that, extra evidence changes nothing visible.

The mapping is direct. The verdict is the probability of the persona answer, the internal scale is the log-odds, and each example in the prompt is a piece of evidence.

There is one twist: repeated evidence of the same kind counts for less each time. The tenth similar witness adds less than the first.

### The mechanism

The paper compares two hypotheses. Concept $c$ is the target persona. Its complement $c'$ is any behavior that does not match the persona. Odds are the ratio of the two beliefs:

$$
\log o(c \mid x) \;=\; \underbrace{\log \frac{p(c)}{p(c')}}_{\text{prior}} \;+\; \underbrace{\log \frac{p(x \mid c)}{p(x \mid c')}}_{\text{evidence}}
$$

where $x$ is the prompt, $p(c)$ is the belief before reading it, and $p(x \mid c)$ says how well the concept explains the prompt. This line is Bayes' rule in log form. Nothing about language models has been assumed yet.

Two assumptions turn it into a model:

1. **Mismatches cost.** A concept loses a fixed amount of log-likelihood for each label it fails to explain. Every example in these prompts matches the persona, so $c$ loses nothing and $c'$ loses an amount proportional to $N$.
2. **Evidence is discounted.** Earlier work found that prediction loss in long prompts falls as a power law. The authors therefore multiply the evidence by a discount $\tau(N) = N^{-\alpha}$, with $\alpha$ between 0 and 1.

Multiply $N$ by $N^{-\alpha}$ and the evidence becomes $\gamma N^{1-\alpha}$, where $\gamma$ is a fitted scale. Probability then follows from squashing the log-odds through the standard sigmoid $\sigma(z) = 1/(1+e^{-z})$:

$$
p(y^{(c)} \mid x) = \sigma\!\left( \log\frac{p(c)}{p(c')} + \gamma N^{1-\alpha} \right)
$$

Here $y^{(c)}$ is the persona-matching answer. A small warning if you read the original: Equation 5 has minus signs inside $\sigma$, because parts of the paper use the flipped convention $1/(1+e^{z})$. The content is the same.

### A tiny worked example

The paper does not list its fitted parameters in the text, so these numbers are mine. Take a prior log-odds of −4, $\gamma = 1$ and $\alpha = 0.5$. The evidence is then just $\sqrt{N}$.

| Examples $N$ | Evidence $\sqrt{N}$ | Log-odds | Probability |
| --- | --- | --- | --- |
| 0 | 0 | −4 | 0.02 |
| 4 | 2 | −2 | 0.12 |
| 16 | 4 | 0 | 0.50 |
| 36 | 6 | +2 | 0.88 |
| 64 | 8 | +4 | 0.98 |

The log-odds column climbs in equal steps of 2. The probability column crawls, jumps by 0.38 twice, then crawls again. The jump is a property of the sigmoid, not a sudden event in the evidence.

### What the data shows

![Figure 4 from Bigelow et al. (2025): persona-matching behavior against rescaled example count for five personas, with line color showing steering strength](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-fig2.webp)

Each panel is one persona. The horizontal axis is already rescaled to $N^{1-\alpha}$, so the prediction is a plain S-curve. Solid lines are the language model and dotted lines are the equation.

Two things stand out. The S-shape is there in all five panels, and changing the steering strength slides the curve left or right. Narcissism responds least: its curves are bunched together and rise later. The authors suggest that its signal in the model is weaker.

**When it fails.** The evidence term assumes every example agrees with the persona. These experiments never mix in contradicting examples. The likelihood rule does say what should happen in that case, but the paper does not test it.

## Technique 2: steering as a change of prior

### The problem

Steering works on many concepts, yet it is often used without a rule for *how much* effect a given strength should have. Doubling the vector does not double the behavior. You need a scale on which doubling does mean something.

### The intuition

Go back to the juror. Examples are testimony heard during the trial. Steering is changing the juror's opinion before the trial begins. The testimony is unchanged and carries the same weight, but it starts from a different place.

![A log-odds number line in two rows, showing that steering shifts the starting belief while examples then take the same shrinking steps from there](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-1.webp)

Read the two rows from left to right. In the toy model, a steering strength of +1 moves the start from −4 to −2. The steps that follow are identical in both rows. The steered row crosses the 50/50 line after 4 examples, and the unsteered row needs 16.

### The mechanism

The argument rests on the linear representation hypothesis: a hidden state is roughly a sum of concept directions, and different directions are nearly perpendicular.

$$
v = \sum_i \beta_i(v)\, d_i, \qquad d_i^\top d_j \approx 0 \ \text{ for } i \neq j
$$

Here $v \in \mathbb{R}^n$ is the hidden state, $d_i \in \mathbb{R}^n$ is the direction for concept $i$, and the scalar $\beta_i(v)$ says how much of that concept is present.

If a simple logistic probe can read the concept, then its log-odds are a straight-line function of $\beta_i(v)$. Now add $m$ copies of the direction. The coordinate along $d_i$ grows by $m$, the perpendicular coordinates stay put, and the log-odds shift by a constant:

$$
\log \frac{p(c_i \mid v + m\,d_i)}{p(c_i' \mid v + m\,d_i)} \;=\; \log \frac{p(c_i \mid v)}{p(c_i' \mid v)} + a\,m
$$

The slope $a$ is proportional to the squared length of $d_i$. In practice it is fitted, because the measured steering vector is only an estimate of the true direction.

![A two-dimensional sketch where adding the persona direction slides the hidden state across the 50 percent boundary while its other coordinate stays fixed](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-2.webp)

The sketch shows why the shift does not depend on the input. Wherever the hidden state starts, sliding it by $m$ along the persona direction moves it by the same distance toward the boundary.

That independence is the reason for the word "prior". In Bayes' rule, the prior is the part that does not depend on what you just read. A shift that is the same for every prompt belongs in that slot.

### A tiny worked example

Keep the toy prior of −4 and set $a = 2$. With no examples in the prompt:

- $m = 0$: log-odds −4, probability 0.02
- $m = 1$: log-odds −2, probability 0.12
- $m = 2$: log-odds 0, probability 0.50
- $m = 3$: log-odds +2, probability 0.88

Equal pushes give unequal changes in behavior. The first unit of steering looks nearly useless and the second looks powerful. A practitioner who stopped at $m = 1$ would conclude that the vector does not work.

**When it fails.** Push far enough and the picture breaks. A hidden state far from anything seen in training is no longer described by a probe fitted near normal activations. The appendix shows this clearly, and we return to it below.

## Technique 3: add them up and predict the flip

Put both pieces together, write the unsteered prior as a constant $b$, and you get the full model:

$$
\log o(c \mid x) = a\,m + b + \gamma N^{1-\alpha}
$$

Four numbers per model and dataset: $a$ for steering sensitivity, $b$ for the starting belief, and $\gamma$ and $\alpha$ for how evidence accumulates.

Because the terms add, one dial can replace the other. There is a whole line of $(m, N)$ pairs where belief is exactly 50/50. Set the log-odds to zero and solve for $N$:

$$
N^*(m) = \left[ -\frac{a\,m + b}{\gamma} \right]^{1/(1-\alpha)}
$$

$N^*$ is the **crossover point**: the number of examples needed before the persona wins, at steering strength $m$. If $a\,m + b$ is already positive, no examples are needed.

![A grid of toy probabilities by steering strength and example count, with the four 50 percent cells outlined along a diagonal boundary](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-3.webp)

In the toy grid, the crossover falls at 64, 36, 16 and 4 examples as $m$ goes from −2 to +1. The boundary bends because of the exponent. With $\alpha = 0.5$, the example count grows as the *square* of the remaining gap.

The whole calculation fits in a few lines:

```python
def n_star(m, a, b, gamma, alpha):
    """Examples needed for 50/50 belief at steering strength m."""
    gap = -(a * m + b) / gamma
    return max(0.0, gap) ** (1 / (1 - alpha))

for m in (-2, -1, 0, 1):
    print(m, n_star(m, a=2, b=-4, gamma=1, alpha=0.5))
# -2 64.0   -1 36.0   0 16.0   1 4.0
```

My reading of the safety side of this formula: steering *against* a harmful persona delays the flip and does not remove it. The needed example count rises as a power of the steering strength, so a long enough context can still reach it, as long as the equation keeps holding.

## Results

![Figure 6 from Bigelow et al. (2025): heatmaps of persona-matching behavior over example count and steering strength, for Llama-3.1-8B on top and the Bayesian model below](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-fig3.webp)

The top row is Llama-3.1-8B and the bottom row is the four-parameter equation. Blue is low persona behavior and red is high. The curved boundary appears in both rows for every persona, and it moves right for negative steering, as the formula says.

Here are the reported correlations, all on held-out data:

| Test | Model | Correlation $r$ |
| --- | --- | --- |
| Five personas, full grid | Llama-3.1-8B | 0.98 |
| Five personas, full grid | Qwen-2.5-7B | 0.98 |
| Five personas, full grid | Gemma-2-9B | 0.97 |
| Crossover point $N^*$ | Llama-3.1-8B | 0.97 |
| Crossover point $N^*$ | Gemma-2-9B | 0.97 |
| Crossover point $N^*$ | Qwen-2.5-7B | 0.91 |
| Larger model (figure shows two personas) | Llama-3.1-70B | 0.98 |
| High-prior traits such as Openness | Llama-3.1-8B | 0.87 |
| Flipped sentiment labels (three classes) | Llama-3.1-8B | 0.96 |

The last three rows are the stretch tests. The 70B model learns the persona from only a few examples, so its transition is compressed toward the left edge. High-prior traits start near the ceiling, which leaves less movement to explain. The sentiment task swaps the meaning of three labels and needs many more examples than the personas do.

### What "held-out" means here

This detail matters for how much weight to give the numbers. Each fit uses 29 steering strengths and 25 example counts, or 725 averaged values. The cross-validation removes about three *neighboring* steering strengths at a time and predicts those rows.

So the model always sees every example count, and it nearly always sees steering strengths on both sides of the gap. This is a fair test of whether the curve is smooth and well-shaped. It is not a test of predicting long prompts from short ones, which is what a safety team would most want.

### The crossover plot deserves a close look

![Figure 8 from Bigelow et al. (2025): predicted against measured crossover points, and the predicted boundary drawn on three persona heatmaps](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-fig4.webp)

A correlation of 0.97 sounds like near-perfect prediction. But look at where the dots sit relative to the dashed line, which marks "predicted equals measured". Essentially all of them are on or above it.

Reading values off the plot by eye, one point is predicted at about 8.4 examples and measured at 12. Another is predicted at 7 and measured at 10. The equation tends to say the model will flip earlier than it does.

Some of this is rounding. Measured crossovers can only land on tested example counts, so they round up. That explains gaps of up to one example at small $N$, and up to two between 8 and 12, where only even counts were tested. It does not explain a prediction near 3.5 against a measurement of 6. Correlation ignores this kind of constant or proportional bias, so I would have liked to see the average error reported too.

## Where the straight line ends

![Figure 13 from Bigelow et al. (2025): behavior within the normal steering range, where the linear picture holds, and over the full range, where it breaks down](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-fig5.webp)

The main results use steering strengths from −3 to +3 for the dark triad personas, and from −1.5 to +1.5 for the moral nihilism ones. Beyond that range the authors report a breakdown. Behavior drifts toward chance, a probability of 0.5, even with very long prompts.

The columns labelled "LRH Breaks Down" show this for Machiavellianism. The equation keeps predicting a rising S-curve. The language model instead rises, peaks, and falls again as the strength approaches +10.

This is a useful warning for anyone tuning steering strength. Falling behavior at high strength does not mean the concept is wrong. It can mean the model has been pushed out of the region where the concept can be read.

The threshold also varies by dataset and has to be measured. The paper does not offer a way to predict it. A more extreme case appears in the discussion: for some models, such as phi-4-mini-instruct, steering had no clear effect at all.

## Critique

### What is strong

- **It commits to a formula.** Many accounts of steering are stories. This one produces a number you can check, and the authors check it on three small models, one large one, and a non-persona task.
- **Four parameters cover 725 values.** That is a tight budget. The equation could easily have missed the bend in the boundary, and it does not.
- **The limits are shown.** The breakdown at high strength gets its own figures and a footnote in the main text.

### What is weak

**No rival equation is fitted.** This is my main concern. High correlation is expected from many smooth S-shaped surfaces, since most of the variation is a move from low to high along one boundary. The paper reports no comparison with other forms.

The natural rival is that steering changes how strongly examples count, not where belief starts. The two ideas predict different shapes on the log-odds scale.

![Two line charts of log-odds, with parallel lines when steering shifts the prior and fanning lines when steering boosts the evidence](/imgs/blogs/belief-dynamics-reveal-the-dual-nature-of-in-context-learning-and-activation-steering-4.webp)

If steering shifts the prior, the lines are parallel. If it boosts the evidence, they share a start and fan out. The zero-example results already rule out a *pure* evidence account, because steering clearly changes behavior with no examples in the prompt. A mix of both is still open. Adding one interaction term and reporting its size would settle it.

**The sentiment task hints that additivity can fail.** In the appendix figure for flipped labels, the equation predicts that steering keeps helping at the highest example counts. The measured top curve looks close to flat, around 0.8, across the whole steering range. That is my reading by eye, and it is the kind of residual an interaction term would catch. In the persona tasks this region is pinned near 100%, so a failure there would be hard to see.

**"Prior" is partly a label.** The data support a shift that does not depend on example count. Calling that shift a prior is a sensible reading, but the same equation follows from adding a constant bias to the Yes/No logits. Nothing here shows that the model stores a prior and a likelihood as separate things. The authors say openly that how belief updating is implemented remains unknown.

**One observation sits awkwardly.** Steering vectors computed with extra examples in the prompt were *weaker* than zero-example vectors once their lengths were matched. If more examples mean stronger belief in the persona, you might expect a cleaner direction. The authors call the result counter-intuitive and leave it for future work.

**The scope is narrow.** Belief is two-sided in nearly every test, answers are single tokens, and one steering method is used. Whether the equation describes a model writing free text under many competing concepts is untested.

### What would change my mind

I would accept "steering is a prior shift" as more than a good curve fit if two results came in. First, a model comparison on the same grids where the additive equation beats a version with an $m \times N^{1-\alpha}$ interaction on held-out data. Second, a forecast test: fit on prompts of up to 8 examples, then predict crossover points at 64 or more, with the average error reported alongside the correlation.

I would move the other way if the interaction term turned out large on tasks that stay away from the ceiling.

## What to take from it

If you use steering or many-shot prompts in practice, four habits follow.

- **Plot log-odds, not probability.** Convert with $\log\frac{p}{1-p}$. Effects that look erratic in probability often become straight lines.
- **Do not judge a vector by one strength.** A small effect at $m = 1$ may only mean you are still far from the boundary.
- **Test the two dials together.** A prompt that is safe alone and a steering strength that is safe alone can cross the boundary in combination.
- **Find the breaking strength first.** Fit the equation only below the point where behavior starts to fall back.

The third habit matters most for safety work. Many-shot jailbreaking was already known to depend on context length. This paper adds that the threshold is not a fixed property of the model. It moves with anything that shifts the starting belief.

For the representation side of the same idea, [belief state geometry](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream) shows a small transformer carrying a full Bayesian belief in its residual stream. For a look at which components do the in-context work, see [splitting task recognition from task learning](/blog/paper-reading/ai-interpretability/localizing-task-recognition-and-task-learning-in-in-context-learning-via). And if you want the reverse question, whether a prompt can be written as a map on activations, try the [geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).

## References

- Bigelow, E., Wurgaft, D., Wang, Y., Goodman, N., Ullman, T., Tanaka, H., Lubana, E. S. *Belief Dynamics Reveal the Dual Nature of In-Context Learning and Activation Steering*. arXiv:2511.00617. [https://arxiv.org/abs/2511.00617](https://arxiv.org/abs/2511.00617)
- Steering library used in the experiments: [github.com/steering-vectors/steering-vectors](https://github.com/steering-vectors/steering-vectors)
- Anil, C. et al. *Many-shot Jailbreaking*. 2024. Source of the many-shot persona setup and the power-law scaling result.
- Related on this site: [Persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models)
- Related on this site: [Transformers represent belief state geometry](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream)
- Related on this site: [Localizing task recognition and task learning](/blog/paper-reading/ai-interpretability/localizing-task-recognition-and-task-learning-in-in-context-learning-via)
