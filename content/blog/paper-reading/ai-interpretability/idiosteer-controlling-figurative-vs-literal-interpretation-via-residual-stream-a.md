---
title: "IdioSteer: Can One Vector Make a Model Read an Idiom Literally?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How one mean-difference vector, measured late and injected early, pushes five base LLMs from the figurative to the literal reading of an idiom, and how much of that effect is really just concreteness."
tags: ["paper-reading", "activation-steering", "idioms", "residual-stream", "mean-difference", "cross-layer-steering", "linear-probing", "interpretability", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-fig2.webp"
paper:
  title: "IdioSteer: Controlling Figurative-vs-Literal Interpretation via Residual-Stream Activation Steering"
  authors: "Bar Cohen, Kai Golan Hashiloni, Kfir Bar"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1251/"
---

> [!tldr]
> **Claim.** Whether a base language model continues "she tried to break the ice" as small talk or as frozen water can be shifted by adding one vector to its residual stream, once, at one token.
>
> **Method.** Average the activations on figurative uses of idioms, subtract the average on literal uses, and push the other way. The vector is measured at a mid-to-late layer and injected at layer 2.
>
> **Headline.** The unsteered literal rate is 0.12 to 0.14. The best mean-difference setting reaches 0.34 to 0.57 across five models from 2B to 12B parameters. Injecting at the same layer you measured from stalls near 0.17.
>
> **Where it is weaker than it sounds.** Much of the effect is reproduced by a vector built only from concrete and abstract nouns, and the benchmark is 20 idioms.

Idioms are a neat test for a claim people make about activation steering: that a direction in a model's hidden states can stand for a meaning, not only a tone. "Break the ice" has two readings that share every token. The only thing that differs is what the model decides the words mean.

The paper is by Bar Cohen, Kai Golan Hashiloni and Kfir Bar at Reichman University, published at EMNLP 2026. I read the full ACL Anthology PDF, appendices included. Every number below comes from it unless I mark it as my own arithmetic.

If steering is new to you, the basic move is simple. A transformer passes a running vector, the residual stream, from block to block. At inference time you can add something to that vector and let the rest of the network run on the changed value. No weights change.

## The problem: a strong figurative default

The authors built **IdioSteer**, a set of 100 sentence prefixes over 20 English idioms, five per idiom. Each prefix ends exactly on the idiom, so nothing after it can settle the reading. "During the party, Sarah tried to break the ice" can continue with her chatting to a stranger, or with ice cubes melting.

Two human annotators checked every prefix by writing one figurative and one literal continuation for it. A sentence passed only if both felt natural. That protects the benchmark from a trap: if a literal reading were impossible, failing to produce it would tell you nothing about the method.

Five base models get each prefix verbatim, with no instruction and no chat template: Llama-3.2-3B, Llama-3.1-8B, Gemma-2-2B, Gemma-3-4B and Gemma-3-12B. Each prefix gets five sampled completions at temperature 0.7 and top-p 0.9, up to 50 new tokens. That is 500 generations per setting.

Each completion is labelled figurative, literal or incoherent. The **literal rate** is the share labelled literal, out of all generations. The **coherence rate** is the share that is not incoherent. Unsteered models sit at a literal rate of 0.12 to 0.14, so roughly seven completions in eight take the idiomatic reading or fall apart.

The labels come from an LLM judge (Gemma-4-31B-it) checked against humans. On 795 extra hand-labelled generations it agreed 91.9% of the time, with Cohen's $\kappa$ of 0.868.

## The vector: figurative mean minus literal mean

### The problem it solves

You want a direction that means "read this figuratively" and can be pushed backwards to mean "read it literally". You also want to get it without training anything large.

### The intuition

Picture every sentence as a dot in a very high-dimensional space, the activation at the last token of the idiom. Sentences that use the idiom figuratively form one cloud. Sentences that use the words literally form another. The arrow from the centre of one cloud to the centre of the other is a cheap summary of what differs between them.

### The mechanism and the math

The training pool is a filtered subset of the IdioLink train split: 1,683 sentences over 22 idioms, 629 figurative and 1,054 literal. None of those 22 idioms appears in IdioSteer.

For each sentence, run the frozen model and record the residual-stream activation $h$ at the idiom's final token, at a chosen **source layer** $L_s$. Then compute

$$
v_{\text{MD}} = \frac{\bar h_{\text{fig}} - \bar h_{\text{lit}}}{\lVert \bar h_{\text{fig}} - \bar h_{\text{lit}} \rVert}
$$

Here $\bar h_{\text{fig}}$ and $\bar h_{\text{lit}}$ are the average activations over the two classes, both vectors in $\mathbb{R}^d$ with $d = 3072$ for Llama-3.2-3B. The bars are the usual length of a vector. The result $v_{\text{MD}}$ has length one, and positive movement along it points toward figurative.

The paper compares this mean-difference construction, the standard one from contrastive activation addition, with two others. The **probe** vector is the normalised weight vector of a logistic regression trained to separate the classes. The **random** control is three random unit vectors, which tells you what a generic shove of the same size does.

### A worked micro-example

Use two dimensions. Say the figurative mean is $(3, 1)$ and the literal mean is $(1, 3)$. The difference is $(2, -2)$, its length is about 2.83, and so $v = (0.707, -0.707)$. An activation $h = (2, 1)$ projects onto $v$ at 0.707, meaning it already leans slightly figurative.

### When it fails

A difference of means captures everything that differs on average between the two sets, not only the thing you named. If the literal sentences in the pool also describe more physical scenes, the arrow picks that up too. Section 6.4 of the paper tests exactly this, and I return to it below.

## Two ways to apply it

### Additive steering

$$
h' = h + \alpha v, \qquad \alpha \in \mathbb{R}
$$

A negative $\alpha$ pushes toward literal. In the toy example, $\alpha = -2$ moves $(2, 1)$ to about $(0.59, 2.41)$. The length grows from 2.24 to 2.48, so both the direction and the size of the activation change.

Raw $\alpha$ is not comparable across models. The raw mean-difference norm $s_{\text{MD}} = \lVert \bar h_{\text{fig}} - \bar h_{\text{lit}} \rVert$ is 4.18 on Llama-3.2-3B and 7,134 on Gemma-3-12B. So the authors write $\alpha = \alpha_{\text{f}} \cdot s_{\text{MD}}$ and calibrate the multiplier $\alpha_{\text{f}}$, a unitless strength.

### Angular steering

The second operator rotates instead of adding, following the angular steering idea of Vu and Nguyen. Split $h$ into its part along $v$ and the rest:

$$
c_1 = v^{\top} h, \qquad r = h - c_1 v, \qquad c_2 = \lVert r \rVert, \qquad b_2 = r / c_2
$$

Then rotate by an angle $\theta$ inside the plane spanned by $v$ and $b_2$:

$$
h' = (c_1 \cos\theta - c_2 \sin\theta)\, v + (c_1 \sin\theta + c_2 \cos\theta)\, b_2
$$

The length of $h'$ equals the length of $h$. Note the sign flip: here positive $\theta$ rotates away from $v$, which means toward literal. In the toy example, $\theta = 60^{\circ}$ sends $(2, 1)$ to about $(0.13, 2.23)$, still of length 2.24.

![Left panel: figurative and literal activation clouds with the steering direction between their means. Right panel: additive steering changes the length of an activation while angular steering keeps it on a circle](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-2.webp)

This is the same geometric trade-off examined in [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models): pushing changes norm as a side effect, rotating does not.

## Where to push: measure late, inject early

This is the paper's most useful practical result.

### The problem it solves

Most steering work measures a direction at some layer and adds it back at that same layer. That assumes the layer where the distinction is easiest to read is also the layer where changing it matters most. Those are two different properties.

### The intuition

Think of a draft moving down an assembly line. An inspector near the end can tell clearly which of two designs is being built. To change the design, though, you have to intervene near the start, before the parts are fixed. So you borrow the inspector's description of the difference and apply it upstream.

### The mechanism

The vector comes from a source layer $L_s$ and the hook fires at an **injection layer** $L_i = 2$. The canonical $L_s$ is 14 on Llama-3.2-3B, 16 on Llama-3.1-8B, 20 on Gemma-2-2B, 17 on Gemma-3-4B and 24 on Gemma-3-12B.

The hook acts on one position only, the last token of the idiom, and only on the first forward pass over the prompt. The changed activation flows up through the later blocks and lands in the key-value cache. Every generated token afterwards attends to that altered cache. There is no further steering during generation, which differs from the usual contrastive activation addition recipe that keeps adding at every step.

![Token by layer grid for the prompt about breaking the ice: the vector is measured at a late layer on separate training sentences, added once at layer 2 on the final token, and later generated tokens attend to the changed cells](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-1.webp)

### The evidence

The authors sweep three models at a fixed $\alpha_{\text{f}} = -2$: vary $L_s$ with injection fixed at layer 2, vary $L_i$ with the source fixed, and move both together.

![Figure 4 from Cohen et al.: literal rate across source-layer, injection-layer and same-layer sweeps on Llama-3B, Llama-8B and Gemma-2B](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-fig3.webp)

*Figure 4 of the paper. Blue varies the source layer, red varies the injection layer, grey keeps them equal. The dotted line is the unsteered baseline.*

The grey diagonal stays near the floor on all three models. The best cross-layer settings are 0.55 on Llama-3.2-3B, 0.49 on Llama-3.1-8B and 0.58 on Gemma-2-2B, against about 0.17 for the best same-layer setting. The paper calls this a gap of 3.0 to 3.5 times. From the rounded values I get about 3.2, 2.9 and 3.4, so "roughly three times" is the safer reading.

The red curves peak at layer 0 or 2 and fall steadily. The blue curves climb through the middle layers. On the Llama models they drop by 0.06 to 0.07 at the deepest swept layer.

One wrinkle: the 0.55 on Llama-3.2-3B comes from a source layer of 20 in the sweep, not from the canonical layer 14, which gives about 0.52. The calibrated setting is good, not optimal.

### Is it just a bigger push?

This is the question I would have asked first, and the authors did ask it. Multipliers are scaled by the norm measured at the source layer. The activation being modified has a different size at different layers.

On Llama-3.2-3B, the average activation norm is 3.06 at layer 2 and 11.46 at layer 14. At $\alpha_{\text{f}} = -2$ the raw push is 8.36 (my product of 2 and 4.18). Relative to the activation it hits, that is 2.73 at layer 2 and only 0.73 at layer 14. So the cross-layer setting was also perturbing far harder.

![Bars to scale: the same push of 8.36 is 2.73 times the activation at layer 2 but 0.73 times at layer 14, and matching the relative strength at layer 14 still leaves the literal rate near 0.18](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-3.webp)

They reran the same-layer setting at larger multipliers to match. At a relative strength of 2.74, the same-layer literal rate was 0.182, against 0.527 for cross-layer, with coherence matched at 0.978 and 0.980. Pushing the diagonal four times harder raised literal rate to only 0.406, and coherence collapsed to 0.438.

That rules out the simplest confound. It covers one layer pair on one model, and the authors say so.

### Why it works, probably

The authors trained a probe at every layer and tested it on idioms it had not seen, using folds grouped by idiom. Accuracy starts at 0.63 at the embedding layer, which is just the share of literal sentences in the pool. It climbs through the early layers and plateaus around 0.91 to 0.95.

So the distinction is readable late, and an early injection has many layers to act through. The authors are careful to call this correlational, and report that causal methods they tried were inconclusive. Decodability also peaks at layer 14 on Gemma-2-2B while the best source layer is 20, so decodability alone does not pick the layer.

Choosing layers by cheap activation statistics is its own research thread. [LayerNavigator](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation) scores layers for same-layer steering, and [the rank-1 steering study](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) finds that layer and coefficient search is where much apparent failure comes from. IdioSteer adds a reason to treat source and injection layer as two separate knobs.

## Results across five models

![Figure 2 from Cohen et al.: stacked bars of literal and figurative-coherent rates for five models under mean-difference, probe and random vectors with additive and angular operators](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-fig1.webp)

*Figure 2 of the paper. Solid bar is literal rate, the pale top is figurative but coherent, total height is coherence.*

The numbers for mean-difference additive steering at each model's best coefficient, with bootstrap 95% intervals over idioms:

| Model | Source layer | Unsteered literal | Steered literal | Coherence | Ratio (author-computed) |
|---|---|---|---|---|---|
| Llama-3.2-3B | 14 | 0.116 [0.070, 0.170] | 0.518 [0.442, 0.594] | 0.956 | 4.5 |
| Llama-3.1-8B | 16 | 0.124 [0.072, 0.182] | 0.512 [0.440, 0.586] | 0.910 | 4.1 |
| Gemma-2-2B | 20 | 0.134 [0.088, 0.184] | 0.574 [0.490, 0.662] | 0.988 | 4.3 |
| Gemma-3-4B | 17 | 0.130 [0.074, 0.188] | 0.362 [0.280, 0.444] | 0.962 | 2.8 |
| Gemma-3-12B | 24 | 0.144 [0.086, 0.210] | 0.342 [0.268, 0.418] | 0.996 | 2.4 |

Three patterns matter more than the peaks.

- **The mean difference beats the probe.** Probe vectors under additive steering give 0.31 to 0.37 on Llama and stay at the baseline of 0.14 to 0.15 on all three Gemma models.
- **Random vectors are not zero.** Their best results are 0.22 to 0.29, so any large shove moves some completions away from the idiom.
- **Gemma-3-4B is the exception.** There angular steering edges out additive, 0.37 against 0.36.

"Best over grid" means the best of four literal-direction coefficients, chosen by looking at the benchmark itself. To blunt that, the authors also report the average over all four. Mean-difference additive still ranks first on every model, with averages from 0.305 to 0.460.

The probe's weakness is instructive. It reaches 0.969 to 0.975 held-out accuracy on every model, so it reads the distinction well. Its weight vector still does not steer on Gemma. With more dimensions than examples, many weight vectors classify equally well, and nothing forces the one you get to be the one the model uses.

The authors probe this on Llama-3.2-3B by fitting in a reduced PCA space. As dimensions fall from 3,072 to 50, the probe's cosine with the mean-difference vector rises from 0.484 to 0.717. Restrict the probe's freedom and it drifts toward the mean difference.

## Is it direction, or just damage?

A large edit can break a model enough that it stops producing fluent idiomatic text. Then literal-looking output would be an accident. The paper offers two checks.

![Figure 3 from Cohen et al.: literal rate as a function of the steering multiplier for five models, with a flat random-vector control](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-fig2.webp)

*Figure 3 of the paper. Negative multipliers push toward literal, positive toward figurative. Grey dashed is the random-vector average.*

**Sign asymmetry.** Negative multipliers raise literal rate sharply on every model. Positive ones leave it at or below baseline, which fits a model that is already figurative most of the time. Random vectors look roughly the same on both sides, between 0.18 and 0.29 at the extremes.

**Perplexity.** The authors score each steered completion under the unsteered model. On Llama-3.2-3B the ratio to baseline is 1.27 at a multiplier of $-4.78$ and 1.14 at $+4.78$, similar in size. The literal rates at those two points are 0.49 and 0.13. Fluency cost follows the size of the push, and literal rate follows its sign.

I find the first check convincing and the second only supportive. A ratio of 1.27 against 1.14 is not symmetric in any strict sense, and perplexity is a coarse measure of damage.

## Is it idiomaticity, or only concreteness?

Literal continuations tend to describe physical scenes. "Spill the beans" read literally involves actual beans. So the mean-difference vector could be a concreteness vector in disguise.

The authors test it with a control that contains no idioms at all. They take 250 highly concrete and 250 highly abstract nouns from the Brysbaert concreteness norms, put each into the same three neutral templates, and build $v_{\text{conc}}$ the same way. Then they remove the concreteness part from the idiom vector:

$$
v_{\perp} = \frac{v_{\text{MD}} - \Pi_C(v_{\text{MD}})}{\lVert v_{\text{MD}} - \Pi_C(v_{\text{MD}}) \rVert}
$$

Here $\Pi_C$ is projection onto the two-dimensional plane spanned by two different concreteness constructions. The part inside that plane has length 0.41 and the part outside has length 0.91. Squaring 0.41 gives about 17% of the vector's squared norm, so most of it lies elsewhere.

![Right triangle splitting the unit idiom vector into a concreteness part of length 0.41 and an orthogonal part of length 0.91, beside literal-rate bars for unsteered, random, ablated, concreteness and full idiom vectors](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-4.webp)

The behaviour does not follow the geometry. On Llama-3.2-3B:

| Vector | Literal rate | Human-corrected | Coherence |
|---|---|---|---|
| None | 0.116 | n/a | 0.998 |
| Random average | 0.259 | n/a | 0.938 |
| $v_{\perp}$ (concreteness removed) | 0.344 | 0.320 | 0.898 |
| $v_{\text{conc}}$ (concreteness only) | 0.432 | 0.370 | 0.928 |
| $v_{\text{MD}}$ (full idiom vector) | 0.518 | 0.535 | 0.956 |

A vector made from nouns in neutral sentences gets most of the way there. The "corrected" column reweights the judge's labels using human audits. It matters here: the judge over-reports literal continuations on concreteness-steered text, and after correction the gap between $v_{\text{conc}}$ and $v_{\perp}$ shrinks from 0.09 to 0.05.

The corrected $v_{\perp}$ rate of 0.32 is only modestly above the random-vector figure of 0.26. That comparison is mine, the random row is a half-grid average while the others are single operating points, so treat it as a caution and not a test.

The per-idiom view is where the two components separate.

![Figure 19 from Cohen et al.: per-idiom literal rates for the full idiom vector, the concreteness-removed vector and the concreteness vector](/imgs/blogs/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a-fig4.webp)

*Figure 19 of the paper. Rates here are over coherent completions only, pooled over the plateau coefficients, with Wilson 95% intervals.*

For **out of the blue**, concreteness steering gets 0.07 and the ablated vector gets 0.68. Reading it literally means re-parsing the phrase, not picturing something more solid. For **behind bars**, the figurative meaning (in prison) is itself a concrete scene, so pushing toward concreteness cannot tell the readings apart: 0.23 against 0.54 for $v_{\perp}$. In the other direction, lie low reaches 0.70 with concreteness alone.

So the honest summary is the authors' own: the idiom vector mixes a general concreteness part, which carries much of the average, with an idiom-specific part that matters where literalness and concreteness come apart.

One side finding deserves to travel beyond this paper. On the Gemma-3 models a single coordinate carries 84% to 95% of the idiom vector's squared norm, a case of **massive activations**. Raw cosines between any two mean-difference vectors then look high. An unrelated contrast between subject categories scores 0.73 to 0.79 against the idiom vector. Per-dimension whitening brings the idiom and concreteness cosines to a modest and even $-0.17$ to $-0.27$ across all five models. If you compare steering vectors by cosine, check this first.

## Does it generalise across idioms?

The main evaluation already uses 20 idioms that never appear among the 22 used to build the vector. The authors then split 32 IdioLink idioms into three disjoint folds and rebuilt the vector from each. At $\alpha_{\text{f}} = -4.78$ the folds reach 0.48, 0.46 and 0.42, against 0.49 for the canonical vector. Pairwise cosines of the fold vectors are 0.80, 0.71 and 0.72.

The spread across idioms is wide but positive. Of 100 model-and-idiom cells, 97 improve on the unsteered rate. Shut the door on and have a ball gain more than 0.5 on average. Under the sun and up in the air stay at or below 0.32 on every model.

One small inconsistency: the text says that at the headline point on Llama-3.2-3B, 15 of 20 idioms "exceed" a literal rate of 0.40. In Table 11 I count 14 strictly above and 15 at or above.

## Implementation notes

If you want to reproduce this, the parts that are easy to get wrong are these.

- **Layer indexing.** $L_s$ follows the Hugging Face hidden-states convention, where index 0 is the embedding output. The injection hook attaches to decoder block number $L_i$, so the two numbers are offset by one block.
- **Single-shot hook.** The hook must change one position on the prompt pass and do nothing on cached one-token steps. If it fires at every step you have a different intervention.
- **Precision.** Activations are cast to fp32 before averaging, and the angular operator computes in fp32 before casting back.
- **Source layer choice.** It was picked by eye, from steered generations on training-pool idioms. It was not tuned on IdioSteer, but it is not an automatic procedure either.

A compact version of the additive hook looks like this.

```python
def hook(module, inputs, output):
    hidden = output[0] if isinstance(output, tuple) else output
    if hidden.shape[1] > pos:          # prompt pass only
        hidden[:, pos, :] += alpha * v  # alpha negative pushes literal
    return output

model.model.layers[2].register_forward_hook(hook)
```

The authors report about 106 GPU-hours on four RTX 3090 cards, and release code and data at the Intellexus-DSI/IdioSteer repository.

## Critique

**Strong.** The benchmark design is careful: both readings are verified available for every prefix. The random-vector control, the matched-strength rerun and the concreteness ablation each answer a serious objection that many steering papers never raise. The authors also publish the result that weakens their own headline.

**Weak.**

- **Small and clustered.** 20 idioms with five prefixes each. The intervals are block-bootstrapped over idioms, which is right, but they are still wide.
- **A literal rate near one half.** Even the best setting leaves roughly half of completions non-literal. "Control" is better read as a strong bias.
- **Coefficient picked on the test set.** Headline figures are best-over-grid on IdioSteer. The half-grid averages help, and they are noticeably lower.
- **Layer sweeps use the evaluation data.** The sweeps that show the cross-layer advantage are run on IdioSteer, so the exact peak heights are optimistic. A gap of about three times is unlikely to be explained by that.
- **The label measures the output, not the reading.** A continuation such as "out of the blue room" counts as literal. It is a re-parse, which may be what you want, or may be a derailment the judge accepts.
- **No necessity test.** Nothing shows the model uses this direction when it chooses a reading on its own. The authors state this limitation plainly.
- **Uneven controls.** The concreteness decomposition runs behaviourally on one model only.

**What would change my mind.** A training pool of minimal pairs, matched on length, syntax and topic, that yields a vector with little concreteness overlap and still beats $v_{\text{conc}}$ by a clear margin on a few hundred idioms. That would make "idiomaticity direction" a fair name. If instead $v_{\perp}$ fell to the random-vector level on a larger set, I would call this a concreteness steer with an idiom-flavoured wrapper.

## What to take away

For steering in general, the lasting lesson is to treat two layers as separate choices: where you estimate a direction and where you apply it. Try an early injection before concluding a direction does not steer. Then check relative push size, because a multiplier scaled at one layer can mean something quite different at another.

For semantics, the result is narrower than the title suggests. A linear direction can move a model's reading of an ambiguous phrase. Much of that direction is about how concrete the next scene is, and some of it is not.

## References

- Cohen, B., Golan Hashiloni, K., and Bar, K. (2026). [IdioSteer: Controlling Figurative-vs-Literal Interpretation via Residual-Stream Activation Steering](https://aclanthology.org/2026.emnlp-main.1251/). EMNLP 2026, pages 28493 to 28531. I used this venue PDF.
- [Code and dataset repository](https://github.com/Intellexus-DSI/IdioSteer).
- Related on this site: [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models), [LayerNavigator](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation), [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search).
