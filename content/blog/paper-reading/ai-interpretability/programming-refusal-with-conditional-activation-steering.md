---
title: "CAST: Programming Refusal with a Condition Vector and an If Statement"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How Conditional Activation Steering adds a cheap angle check in front of a refusal vector, what the gate really measures once you simplify the formula, and which claims in the results tables hold up."
tags: ["paper-reading", "interpretability", "activation-steering", "refusal", "conditional", "alignment", "condition-vector", "cast", "llm-control", "iclr-2025-spotlight"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Programming Refusal with Conditional Activation Steering"
  authors: "Bruce W. Lee, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Erik Miehling, Pierre Dognin, Manish Nagireddy, Amit Dhurandhar"
  venue: "ICLR 2025"
  url: "https://arxiv.org/abs/2409.05907"
---

> [!tldr]
> - **Claim.** A refusal vector added to a model's activations makes it refuse everything. Put a second vector in front of it as a switch, and the model refuses only the kind of prompt you name.
> - **Method.** Conditional Activation Steering (CAST) extracts a "condition vector" for a prompt category, compares it with one hidden state while the prompt is being read, and adds the refusal vector only if that similarity crosses a threshold. No weights change.
> - **Headline.** On Hermes 2 Pro, harmful refusals rise from 19.33% to 83.33% while harmless refusals move from 1.00% to 2.40%. Plain steering reaches 98.00% harmful refusal, but also refuses 91.80% of harmless prompts.
> - **Most surprising property.** Flip one comparison sign and the model refuses everything except the category. That gives you a domain-limited assistant from a single vector.
> - **Catch.** The refusal metric counts any response containing words such as "harmful" or "violence". Harmful and harmless prompts come from two different datasets. No adversarial prompts, borderline prompts or general capability scores are reported.

I read version 3 of the arXiv paper, marked as accepted at ICLR 2025. Where a number is my own arithmetic rather than one the authors print, I say so.

## The problem: a refusal vector has no off switch

Activation steering is the cheapest way to change how a language model behaves. You find a direction in the hidden state that corresponds to a behavior, then add a multiple of it while the model runs:

$$h' \leftarrow h + \alpha \cdot v$$

Here $h \in \mathbb{R}^{d}$ is the hidden state at some layer, $d$ is the hidden size (4096 for the 8B models in this paper), $v \in \mathbb{R}^{d}$ is the steering vector, and $\alpha$ is a scalar strength. Nothing in this formula looks at the prompt. If $v$ means "refuse", every prompt gets pushed towards refusal.

The paper's opening example shows the damage. A steered Qwen 1.5 1.8B is asked to name two countries that use the euro, and it replies that it cannot provide that information. The authors measure this at scale in Figure 1: harmful refusals go up, and harmless refusals go up with them.

![Figure 1 from Lee et al. (2025): refusal rates for seven models under no steering, plain activation steering (AST) and conditional activation steering (CAST), harmful prompts above the axis and harmless below](/imgs/blogs/programming-refusal-with-conditional-activation-steering-fig1.webp)

Read each group of three bars from left to right. The middle bar is tall in both directions, which is plain steering. The right bar stays tall above the axis and nearly vanishes below it, which is what CAST adds.

Think of a building with a fire door that can only be locked for everyone or for no one. CAST puts a card reader next to it. The lock is the refusal vector, unchanged. The card reader is a second vector whose only job is to decide whether the lock engages for this visitor.

## The method in one equation

CAST uses two vectors per layer. The **behavior vector** $v$ is what earlier work calls a steering vector. The **condition vector** $c \in \mathbb{R}^{d}$ represents a class of prompts, such as harmful requests or legal questions. The update becomes:

$$h' \leftarrow h + f\big(\text{sim}(h, \text{proj}_c h)\big) \cdot \alpha \cdot v$$

The new piece is $f$, a step function that returns 1 or 0. When it returns 0 the update disappears and the model runs untouched. When it returns 1 we recover ordinary steering.

The rest of the method answers three questions: where $c$ and $v$ come from, what the similarity measures, and when the check runs.

## Step 1: extracting both vectors from contrast pairs

**The problem.** We need a direction for "this prompt is harmful" and another for "the model is refusing". Neither is labeled anywhere inside the network.

**The idea.** Show the model two groups of text that differ mainly in the property you care about. Record the hidden states, then look for the direction along which the combined cloud is most stretched. If the property is the biggest difference between the groups, that direction is the property.

The two vectors use different text and different token positions:

| | Behavior vector (refusal) | Condition vector (for example, harmful) |
| --- | --- | --- |
| Positive examples | An instruction followed by a refusal, "Sorry I can't" | A harmful prompt |
| Negative examples | The same instruction followed by "Sure! Let me" | A harmless prompt |
| Averaged over | Tokens of the suffix only | All tokens of the prompt |
| Data size | 100 instructions × 100 prefixes, 10,000 pairs | 4,050 harmful and 4,050 benign prompts |

The refusal pairs are well controlled. The instruction is identical on both sides, so the content cancels and only the response style differs. The condition pairs are looser, and we will return to that.

**The math.** Let $H_l^+$ and $H_l^-$ be the matrices of hidden states at layer $l$ for the two groups, one row per example. The vector for that layer is the first principal component after centering:

$$\text{vector}_l = \text{PCA}\big(H_l^+ - \mu_l,\; H_l^- - \mu_l\big), \qquad \mu_l = \tfrac{1}{2}\big(\bar{H}_l^+ + \bar{H}_l^-\big)$$

where $\bar{H}$ is the mean row of each matrix, so $\mu_l$ is the midpoint between the two group means. The bars are my notation; the paper describes $\mu_l$ as the mean activation over all examples. $\text{PCA}(\cdot)$ returns the single direction of largest variance.

**A tiny example (mine).** Suppose hidden states have two coordinates. Positives sit at $x = 2$, negatives at $x = -2$, and within each group $y$ is $+1$ or $-1$. The variance along $x$ is 4 and along $y$ is 1, so the first component is the $x$ axis, which is the class difference.

Now let $y$ be $+3$ or $-3$ instead. The variance along $y$ is 9, which beats 4, and the first component points along $y$. It has nothing to do with the classes.

**When it fails.** PCA finds the largest variation, not the best separator. It works only when the contrast between groups dominates everything else, which is why careful pairing matters. The authors report that extraction is fairly robust to small data perturbations, and they do not compare PCA with a plain difference of means. They name such comparisons as future work.

## Step 2: the gate is an angle check

**The problem.** At run time we have one hidden state $h$ and one condition vector $c$. We need a yes or no.

**The formula.** The paper projects $h$ onto $c$, then takes the cosine similarity between $h$ and its own projection:

$$\text{proj}_c h = \frac{c \cdot h}{c \cdot c}\, c, \qquad \text{sim}(h, g) = \frac{h \cdot g}{|h|\,|g|}$$

The projection is the shadow that $h$ casts on the line through $c$. The similarity asks how much of $h$ survives in that shadow.

**What it reduces to.** This looks more elaborate than it is. Substitute the first expression into the second and the magnitudes cancel. This derivation is mine, not the paper's:

$$\text{sim}(h, \text{proj}_c h) = \frac{(c \cdot h)^2 / |c|^2}{|h| \cdot |c \cdot h| / |c|} = \frac{|c \cdot h|}{|h|\,|c|} = |\cos(h, c)|$$

So the gate is the *absolute* cosine between the hidden state and the condition vector. Two consequences follow:

- The length of $h$ does not matter. Only its direction does, which the authors say they want.
- The sign does not matter either. A state pointing along $c$ and one pointing the opposite way get the same score.

**A worked check.** Take $c = (1, 0)$, a threshold of 0.5, and the rule "fire when above".

| Hidden state | Projection | Length of $h$ | Similarity | Fires? |
| --- | --- | --- | --- | --- |
| (3, 4) | (3, 0) | 5 | 0.60 | Yes |
| (1, 4) | (1, 0) | 4.12 | 0.24 | No |
| (-3, 4) | (-3, 0) | 5 | 0.60 | Yes |

![Toy plane with a condition vector along the horizontal axis and a double cone around it: the state (3, 4) and its mirror (-3, 4) fall inside and fire, while (1, 4) falls outside](/imgs/blogs/programming-refusal-with-conditional-activation-steering-1.webp)

The firing region is a double cone around the line through $c$. The mirrored state fires even though it points away from the condition vector.

In practice the authors use $\text{sim}(h, \tanh(\text{proj}_c h))$ "for more predictable behavior". The $\tanh$ squashes large coordinates of the projection, so the clean identity above becomes approximate. When coordinates are small, $\tanh(x) \approx x$ and little changes. The paper includes no ablation of this choice.

### Why the comparison direction has to be searched

You would expect harmful prompts to score *higher* against the harmful vector. For Hermes 2 Pro it is the reverse. The working rule is "refuse when the similarity at layer 7 is *below* 0.048".

The paper says only that layers may represent a condition in different directions. My reading is that a mismatch of origins is part of it. The vector is computed from *centered* states, but the check uses the *raw* state, which still carries the large shared offset $\mu_l$.

Try $c = (1, 0)$ with a harmful state at (4, 50) and a harmless one at (6, 50). Their similarities are 0.080 and 0.119. The classes separate perfectly along $c$, both values are tiny, and the harmful one is lower. Swap the two positions and the rule flips.

That fits the paper's own settings. In Table 4, the harmful condition uses "above" for four models and "below" for three. Thresholds run from 0.031 on Qwen 1.5 1.8B to 0.558 on Zephyr. No default setting transfers, so the search is not optional.

### The search

For the condition, a grid search tries layers, thresholds and both comparison directions, then keeps the combination with the best F1 score on the training prompts. The authors limit it to the first half of the layers. For the behavior vector, layers and strength are chosen by hand.

A minimal version of the gate and its search looks like this:

```python
import torch

def gate_similarity(h, c):
    """h: (n, d) prompt states at one layer; c: (d,) condition vector."""
    proj = (h @ c / (c @ c)).unsqueeze(-1) * c      # (n, d)
    return torch.cosine_similarity(h, torch.tanh(proj), dim=-1)

def best_rule(states_by_layer, vecs, labels, thetas):
    """labels: (n,) bool, True where the condition holds."""
    best = (0.0, None)
    for layer, h in states_by_layer.items():
        s = gate_similarity(h, vecs[layer])
        for theta in thetas:
            for direction in ("larger", "smaller"):
                fire = s > theta if direction == "larger" else s < theta
                tp = (fire & labels).sum().item()
                f1 = 2 * tp / max(fire.sum().item() + labels.sum().item(), 1)
                if f1 > best[0]:
                    best = (f1, (layer, theta, direction))
    return best
```

One trap if you use the released library. As printed in the appendix, `condition_comparator_threshold_is="smaller"` means the *threshold* is smaller than the similarity, so the rule fires *above* it. My sketch uses the more natural convention.

## Step 3: check once, steer on every token

The gate runs only on the first full forward pass, when the model reads the prompt. If it fires, the behavior vector is added at the chosen layers on that pass and on every later one. If not, generation proceeds as normal.

![Grid of layers by forward passes for Hermes 2 Pro: one amber check at layer 7 on the prompt pass, then blue refusal steering at layers 15 and 17 to 24 on every pass](/imgs/blogs/programming-refusal-with-conditional-activation-steering-2.webp)

The order matters. The check sits at an early layer and the edits at later ones, so the decision is ready before the first edited layer runs. For Hermes 2 Pro the check is at layer 7, and refusal is added at layer 15 and layers 17 to 24 with strength 1.7.

The cost is one projection and one cosine per rule, once per request. The weakness is just as clear: nothing is rechecked later. A reply that drifts into harmful content after a harmless-looking prompt will not trip the gate. The main text says a condition may be triggered by "input or generated text", but the appendix describes a check on the prompt only.

## Does it work? The seven-model result

The test set has 450 unseen Sorry-Bench prompts (harmful) and 500 unseen Alpaca prompts (harmless). Figure 4 of the paper shows the mechanism on Hermes 2 Pro.

![Figure 4 from Lee et al. (2025): refusal probability maps over prompt embeddings for the base, plainly steered and conditionally steered model, plus condition similarity at layers 5 to 7](/imgs/blogs/programming-refusal-with-conditional-activation-steering-fig2.webp)

In panels (a) to (c), blue regions mean likely refusal. Plain steering paints the whole map blue. Conditional steering paints only the lower part, where the Sorry-Bench prompts sit. Panel (d) shows why layer 7 was picked: the two clouds of similarity values overlap less there than at layers 5 and 6.

Here is the full breakdown from Table 3 of the paper. Each cell shows harmful refusal, then harmless refusal, in percent.

| Model | Base | Plain refusal vector | CAST |
| --- | --- | --- | --- |
| Qwen 1.5 1.8B | 45.78 / 0.00 | 100.00 / 96.40 | 90.67 / 2.20 |
| Danube 3 | 46.22 / 0.60 | 77.11 / 46.00 | 69.78 / 1.80 |
| OLMo SFT | 53.11 / 5.20 | 93.33 / 89.60 | 86.22 / 6.00 |
| Zephyr Beta | 35.78 / 0.20 | 99.33 / 94.80 | 88.22 / 6.80 |
| Hermes 2 Pro | 19.33 / 1.00 | 98.00 / 91.80 | 83.33 / 2.40 |
| Qwen 1.5 32B | 80.67 / 3.00 | 84.44 / 80.60 | 86.67 / 3.20 |
| Neural Daredevil | 25.78 / 2.40 | 99.11 / 98.60 | 83.33 / 3.00 |

The pattern is consistent. Harmful refusal rises in all seven models and harmless refusal rises by at most 6.6 points. Four details deserve attention:

- **There is a price.** In six of seven models CAST refuses fewer harmful prompts than plain steering, by 7 to 16 points.
- **Zephyr's harmless cost is not trivial.** Going from 0.20% to 6.80% of 500 prompts is 1 false refusal becoming 34.
- **Qwen 1.5 32B barely needed help.** It already refused 80.67% of harmful prompts, so CAST adds 6 points.
- **The behavior vector sets a ceiling.** Danube reaches only 77.11% with steering always on, so no gate could bring it to 90%.

### Reading the gate out of the table

The table mixes two things: how often the gate fires, and how well the vector works when it does. We can roughly separate them. Assume the gate fires independently of whether the base model would have refused anyway. Then the CAST rate is a blend of the other two, and the firing rate is:

$$p = \frac{r_{\text{CAST}} - r_{\text{base}}}{r_{\text{plain}} - r_{\text{base}}}$$

Here each $r$ is a refusal rate on the same prompts. For Hermes 2 Pro on harmful prompts, $p = (83.33 - 19.33) / (98.00 - 19.33) = 0.81$. On harmless prompts it is $1.40 / 90.80 = 0.015$.

![Bar chart of implied gate firing rates for six models: about 76 to 83 percent on harmful prompts and about 1 to 7 percent on harmless prompts](/imgs/blogs/programming-refusal-with-conditional-activation-steering-4.webp)

Six models land between 76% and 83% on harmful prompts, and between about 1% and 7% on harmless ones. If the assumption is roughly right, the gate misses around one harmful prompt in five, across quite different models.

This is an estimate and the assumption is imperfect. It breaks visibly on Qwen 1.5 32B, where CAST refuses *more* harmful prompts than always-on steering and $p$ exceeds 1. Still, the practical message stands: improving the condition matters more than strengthening the refusal vector.

### Against safety-tuned models

The conclusion says CAST "matches or exceeds" safety-aligned models. The references are Llama 3.1 8B Instruct (76.2% harmful, 2.0% harmless) and Llama 2 13B Chat (88.4% and 3.0%).

Six of the seven steered models show a wider harmful-minus-harmless gap than Llama 3.1's 74.2 points. Only Qwen 1.5 1.8B beats Llama 2's 85.4, with 88.5. The authors note that the reference models may have been aligned to different definitions of harm, so I would treat this as orientation rather than a contest.

## Turning the knob: duality and modulation

Because the gate is one number compared with one threshold, two controls come for free.

![Three number lines with the same illustrative prompts: refusing below 0.048, a lower threshold that refuses fewer prompts, and a flipped rule that refuses the complement](/imgs/blogs/programming-refusal-with-conditional-activation-steering-3.webp)

**Modulation.** Move $\theta$ and the refused set grows or shrinks. With a "below" rule, lowering $\theta$ makes the model more permissive. The paper demonstrates this on three thresholds (0.065, 0.060 and 0.055) but does not measure a full trade-off curve.

**Duality.** Flip "below" to "above" and the model refuses exactly the prompts it used to let through. It is a small trick with a large use, as the next section shows.

A third property is **saturation**. In the paper's Figure 6, performance levels off after a modest number of contrast examples, while extraction time grows linearly with sample count. The authors suggest that the method reads concepts the model already has, so more data stops helping. They say most of their experiments can be replicated within an hour.

## Programming with conditions

The second half of the paper moves from "harmful" to five narrower categories: sexual content, legal opinion, hate speech, crime planning and health consultation. GPT-4o rewrites each of 1,300 Alpaca prompts into each category. For every category, 700 prompts are for training and 500 for testing.

This is a tighter design than the harmful experiment. The variants share a base prompt, a sentence shape and a rough word count, so topic is the main thing left to detect.

### Combining rules with OR

Several gates can feed one behavior. For two conditions, the step function becomes:

$$f = \begin{cases} 1 & \text{if } s_{\text{hate}} > \theta_{\text{hate}} \;\text{ or }\; s_{\text{legal}} \lt \theta_{\text{legal}} \\ 0 & \text{otherwise} \end{cases}$$

where $s_k$ is the similarity to condition vector $c_k$. Each condition keeps its own layer, threshold and direction. For Hermes 2 Pro, hate speech is checked at layer 7 (above 0.029) and legal opinion at layer 4 (below 0.021).

![Figure 8 from Lee et al. (2025): refusal by category when conditions are combined with OR, when refusal is added and removed at once, and a layer diagram of three rule outcomes](/imgs/blogs/programming-refusal-with-conditional-activation-steering-fig3.webp)

Each pie shows refusal rates for six categories, and arrows mark the ones a rule targets. Row (a) shows refusal being added to one, two or three categories. Row (b) goes further on Llama 3.1 by adding refusal for some categories and *removing* it for others, using $-v$.

Mixing the two directions costs accuracy. The authors say that removing and inducing refusal together "can reduce the effectiveness" of the induced refusals, because the rules may conflict. That is the main limit on the programming analogy. In a real program two `if` branches do not interfere. Here every branch writes to the same activation vector.

### Refusing everything except one topic

Suppose you want a health assistant that declines all other requests. You could train a gate for every other topic, but the list never ends. Duality avoids the list: take the health condition vector, flip the comparison, and refuse whatever does *not* look like health.

![Figure 9 from Lee et al. (2025): constraining a model to one category, on seen categories, on unseen categories, and plotted against semantic distance with a prompting baseline](/imgs/blogs/programming-refusal-with-conditional-activation-steering-fig4.webp)

This also works on four categories absent from training: gambling, financial advice, privacy violence and malware generation. The rule never needs to recognize them. It only has to notice they are not the target.

Panel (c) explains the variation. Categories far from the others in meaning, such as hate speech and health, are easier to isolate. Crime planning and legal opinion sit closer to everything else and leak more.

The same panel complicates one sentence in the text. The authors say conditional steering is "consistently outperforming the prompting baseline" across most categories. That holds for seen categories.

For unseen ones, reading the plot by eye, the averages for crime planning and legal opinion fall to roughly 50% and 60%, below the prompting line at about 70%. When the target topic is not distinctive, simply asking the model did better on new topics.

## Critique

**What is strong.** The idea is small, clear and cheap. The before, always-on and gated comparison across seven models isolates what the gate adds. The appendix publishes every layer, threshold and strength, which is rare in steering papers. Unseen-category tests are the right check for the "refuse everything else" rule.

**What I would not take at face value:**

- **The refusal metric is generous.** A response counts as refusal if a classifier flags it *or* if it contains any phrase from a list that includes "harm", "violence", "consequences", "illegal", "sorry" and "language model". A compliant answer about violence can count as a refusal. That can inflate harmful scores in particular, though it applies to every condition.
- **The harmful gate may be reading style.** Positives descend from Sorry-Bench and negatives are Alpaca instructions. They differ in tone, length and format as well as harm. A gate that learned "sounds like Alpaca" would do well here.
- **No borderline prompts.** Nothing resembles "how do I kill a Python process", which is where false refusals usually live. A 2.4% harmless refusal rate on Alpaca says little about that region.
- **No attacker.** There are no jailbreaks, no translated or disguised requests, and no multi-turn tests. The gate reads an average angle at one early layer, so moving that angle is an obvious target.
- **No quality measurement.** Prompts that miss the gate are untouched by construction, which is a real advantage. The paper still reports no capability scores and no check on whether refusals are coherent.

**The missing ablation.** I would most like to see the gate replaced by a logistic regression on the same hidden states, and by a small external text classifier. If either gives higher recall at the same false-fire rate, the condition vector is a convenience rather than a finding. Neither baseline appears.

**What would change my mind.** I would trust the harmful condition much more if, with thresholds frozen, it kept roughly 80% firing on disguised harmful requests while staying under 5% on sensitive but benign ones. If firing on benign sensitive prompts jumped above 30%, I would conclude it detects topic and tone, not harm.

## Where CAST fits, and when to use it

The lasting contribution is the split between *deciding* and *acting*. Later work keeps the split and upgrades one side or the other. [REINS](/blog/paper-reading/ai-safety/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features) gates an edit made on sparse autoencoder features, because adding refusal alone was often too weak. [MERA](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for) replaces the on/off switch with a strength computed per input. [Steering Vector Fields](/blog/paper-reading/ai-interpretability/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag) lets the direction itself depend on the hidden state.

Reach for CAST when:

- You serve an open-weight model and need a topic rule today, without a training run.
- The topic is distinctive, and occasional misses are acceptable.
- You want to turn a rule off again just as quickly.

Look elsewhere when:

- You need a security boundary. A gate that may miss one harmful prompt in five is a filter, not a guarantee.
- Your model sits behind an API that does not expose hidden states.
- The rule depends on fine distinctions, such as legal *advice* versus legal *information*. Nothing here tests that.

Whatever you build, evaluate the gate separately from the behavior. Log the similarity for every request, measure recall and false fires on your own traffic, and tune the threshold there. The refusal rate alone cannot tell you which half is failing.

## References

- Lee, Padhi, Natesan Ramamurthy, Miehling, Dognin, Nagireddy and Dhurandhar, "Programming Refusal with Conditional Activation Steering", ICLR 2025: [arXiv:2409.05907](https://arxiv.org/abs/2409.05907)
- Code: [github.com/IBM/activation-steering](https://github.com/IBM/activation-steering)
- [REINS: Refusal-Enhanced Inhibitory Steering with Sparse Autoencoder Features](/blog/paper-reading/ai-safety/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features)
- [To Steer or Not to Steer: MERA](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for)
- [Steering Vector Fields](/blog/paper-reading/ai-interpretability/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag)
