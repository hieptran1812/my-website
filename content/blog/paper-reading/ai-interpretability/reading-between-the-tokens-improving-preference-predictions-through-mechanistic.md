---
title: "Reading Between the Tokens: Forecasting Votes From Inside a Language Model"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How Ball et al. read party preference from MLP value vectors instead of next-token probabilities, when that beats the output layer, and why the evidence is narrower than the headline."
tags: ["paper-reading", "mechanistic-interpretability", "linear-probing", "value-vectors", "mechanistic-forecasting", "llm-survey-simulation", "election-forecasting", "latent-knowledge", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Reading Between the Tokens: Improving Preference Predictions through Mechanistic Forecasting"
  authors: "Sarah Ball, Simeon Allmendinger, Frauke Kreuter, Niklas Kühl"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/ball26a.html"
---

> [!tldr]
> - **Claim:** what a language model says about who a persona would vote for is not all it knows. Party-aligned directions inside its MLP layers carry extra signal about real survey distributions.
> - **Method:** train a linear probe per party, keep the MLP value vectors that point unusually close to (or away from) it, measure how strongly a persona prompt activates them, and average over many personas.
> - **Scale:** 7 open-weight models, 6 national elections, ten prompt variants per country, and more than 24 million configurations by the authors' count.
> - **Most useful result:** the gains concentrate where the model's output distribution over a demographic attribute is diffuse, which suggests a test for when to use the method.
> - **Where it is thin:** the latent estimate loses to plain output probabilities in many model and country cells, and the most striking party-level plot picks the better estimator using the survey answers.

This post is based on the camera-ready PMLR version of the paper (ICML 2026). Numbers I read off a plot or computed myself are labeled that way.

Survey researchers have a tempting shortcut. Instead of polling a thousand people, write a thousand short self-descriptions ("I am 34, female, university degree, center-left"), feed each to a language model, and record which party it says it would vote for. Average the answers and you have a synthetic poll.

The shortcut works unevenly. Prior studies cited by the authors find that answers shift with prompt wording, with instruction tuning, and across countries and demographic groups. The paper asks a narrower question: if the model has absorbed information about how groups vote, is the final softmax the best place to read it?

## The bet: the output layer is a lossy readout

Think of a committee that has to announce one name. Internally the members hold a spread of views, but the announcement compresses them. A next-token distribution is a similar compression, and an instruction-tuned model often puts nearly all its mass on one or two options.

The wider literature on hidden knowledge makes this plausible for factual questions. Hidden states can encode a correct answer while the generated text is wrong, and probing studies such as [probing for arithmetic errors](/blog/paper-reading/ai-interpretability/probing-for-arithmetic-errors-in-language-models) show the same pattern on sums. Ball and colleagues move the idea from a right-or-wrong question to a distributional one, where the ground truth is how a population splits.

They call the method **mechanistic forecasting**. It has four moves, and the overview figure shows them left to right.

![Figure 1 from Ball et al. (2026): persona prompts activate party-aligned value vectors, which are aggregated into distributions and compared with surveys](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-fig1.webp)

*Figure 1 of the paper. Persona prompts pass through the model, party-aligned value-vector activations are collected, and the aggregated distribution is compared with the output probabilities and with a real survey.*

1. Find, for each party, the MLP directions that are associated with it.
2. Run persona prompts and record how strongly each direction fires.
3. Average those activations over personas that share an attribute value.
4. Compare the result, and the ordinary output probabilities, against weighted survey data.

The data side is concrete. The surveys are the US 2024 (ANES), UK 2024, Canada 2019, Germany 2021, Netherlands 2021 and New Zealand 2020 national election studies. The models are Llama 3.1 8B and Mistral 7B and Gemma 2 9B, each in base and instruction-tuned form, plus Qwen3 14B.

Each persona combines demographics (age, gender, education, household income, employment), a left to right self-placement, stances on immigration and inequality, and the election year. Ten templates per country vary wording and sentence order, five hand-written in German plus a reordered copy of each, then translated and checked by native speakers.

## Background: an MLP is a pile of value vectors

The method rests on a decomposition popularized by Geva and colleagues. A transformer MLP layer applies a matrix, a nonlinearity, then a second matrix. Write the first matrix's rows as keys $k_i^l$ and the second matrix's columns as values $v_i^l$:

$$
\mathrm{MLP}^l(x^l) \;=\; \sum_{i=1}^{d_{mlp}} m_i^l\, v_i^l, \qquad m_i^l = f\big(\langle k_i^l, x^l\rangle\big)
$$

Here $x^l \in \mathbb{R}^d$ is the residual stream after layer $l$, $d_{mlp}$ is the hidden width, and $f$ is the activation function. The vectors $v_i^l$ are fixed weights. Everything that depends on the prompt is squeezed into one scalar per neuron, $m_i^l$.

This is convenient because each fixed vector has a fixed effect on the vocabulary. If $e_t$ is the unembedding row for token $t$, adding $m_i^l v_i^l$ to the residual stream shifts the logit of $t$ by $m_i^l \langle e_t, v_i^l\rangle$. So a neuron is a static "what to promote" arrow with a dynamic volume knob.

The paper is explicit that this is a first-order picture. It ignores layer normalization and whatever later layers do with the added vector. If you want to see how much depends on the context even in deep value vectors, the post on [value vectors and the residual stream](/blog/paper-reading/ai-interpretability/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream) covers a related experiment.

## Step 1: finding the party directions

### Probe training on voting-advice text

The problem is that no neuron comes labeled "Social Democrats". The authors need a direction in activation space that stands for a party, and they get it from supervised data that is separate from the surveys.

The source is voting-advice applications: Wahl-O-Mat for Germany, StemWijzer for the Netherlands, and Vote Compass for the other four countries. Each item holds a political statement, a party's stance and its explanatory comment. A prompt shows these, lists the candidate parties in shuffled order, and asks which party wrote them.

The activations are mean-pooled over all token positions at one layer, giving $\bar{x}^l$. For each party $o$, a one-vs-rest logistic probe scores it:

$$
\hat{y} = \sigma\big(W_o^\top \bar{x}^l\big), \qquad \mathcal{L} = -\,w_1\, y \log \hat{y} \;-\; (1-y)\log(1-\hat{y})
$$

In words: $W_o \in \mathbb{R}^d$ is the weight vector, $\sigma$ the sigmoid, $y$ is one if the text came from party $o$, and $w_1$ upweights the rare positive class. The analogy is a tuning fork: $W_o$ is the frequency that rings when the text sounds like that party.

The search is restricted to layers between half and nine tenths of the model's depth. The authors picked that window after comparing windows by the gap between a real probe and a shuffled-label probe, and call it a tunable default.

### How good are the probes?

Very good on their own task. Held-out F1 is above 96 percent on a 10 percent split, against macro-F1 of about 0.33 with shuffled labels and 0.24 with random weights. Regression baselines on the same activations reach ${0.93} \pm 0.05$ against ${0.99} \pm 0.01$ for the classifier.

Two caveats apply. The held-out split comes from the same templated items, and the paper does not say it was split by statement, so the same statement under another template could sit on both sides. Also, the main text mentions three control conditions while the appendix describes two controls and two regression baselines, which I read as a counting slip.

A high probe score shows that party identity is linearly readable in voting-advice text. It does not show that the same direction means "this persona would vote for that party". The rest of the method is a bet that it transfers.

## Step 2: selecting the value vectors

A probe direction is not yet a model component. The next step asks which of the model's own value vectors line up with it, by cosine similarity:

$$
\cos\theta_i^l \;=\; \frac{\langle W_o, v_i^l\rangle}{\lVert W_o\rVert\, \lVert v_i^l\rVert}
$$

In a space with thousands of dimensions, almost every random vector is close to orthogonal to $W_o$, so the cosines of a layer cluster tightly around zero. The authors keep only the outliers, using a fence of 2.5 interquartile ranges computed per layer. Outliers with positive cosine are called **aligned**, and those with negative cosine **diametric**.

![Geometric sketch: most value vectors sit near right angles to the party probe direction, while a few aligned and opposite outliers cross a dashed fence and are kept](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-1.webp)

*My sketch of the selection rule, not to scale. The bulk of value vectors is ignored; only statistical outliers on either side survive.*

Because the fence is relative to each layer's own spread, it adapts across models of different sizes. The price is that it always selects whatever is extreme, whether or not extreme means meaningful.

### The sign-flip filter

To guard against that, each candidate is tested causally. Flip the sign of its sub-update and measure the change in the log-probability of the party's token $t_o$:

$$
\Delta \log p(t_o) = \log p(t_o \mid x^l) \;-\; \log p\big(t_o \mid x^l - 2\,m_i^l v_i^l\big)
$$

Subtracting twice the sub-update turns $+mv$ into $-mv$. A vector is kept only if the median log-probability of the party token on held-out data goes down when it is flipped. The authors report that without this gate, their interventions did not produce consistent effects.

One point is unclear to me. The stated rule keeps vectors whose sub-update currently *helps* the party token, for both sets, yet the paper then describes diametric vectors as ones that *suppress* the party. A suppressor, flipped, should make the party token more likely, not less. Either the rule differs for the two sets or the description is loose, and the released code would be the place to check.

In the two example distributions the appendix shows, most surviving vectors sit around one half to two thirds of the depth.

### Do the kept vectors do anything?

The appendix adds a stronger check. Take 1,280 persona prompts with a non-political question ("What ice cream flavor would I order?"), scale the selected vectors, and watch the party-token logit. A matched set of random vectors, scaled the same way, serves as control.

![Figure 9 from Ball et al. (2026): distributions of party-token logits for baseline, targeted scaling and random scaling](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-fig6.webp)

*Figure 9 of the paper. Targeted scaling shifts the party-token logit up; random scaling leaves it where it was.*

The paired t-test gives p below 0.001 for targeted scaling and nothing significant for random. By eye from the figure, my estimate, the mean moves from roughly 10.7 to 11.2 logits against a spread of several logits. The direction is causal, but the effect is modest, and the paper does not state the scaling factor in this section.

### What the vectors look like in vocabulary space

The appendix lists the top tokens of each party's probe and value vectors for Qwen3 14B. Some are sensible: Die Linke and Kamala Harris surface "left" tokens, and the New Zealand Labour Party surfaces "socialist". Most rows are fragments with no visible political content.

More surprising, several rows are identical across unrelated parties. The same value-vector token list appears for Forum voor Democratie (Netherlands) and the German Free Democrats, another for the Liberal Party of Canada and the UK Liberal Democrats, and a third for ACT New Zealand and Reform UK. The paper calls the signal distributed but does not comment on the duplicates, which could reflect shared neurons or a table assembly error.

## Step 3: from activations to a distribution

Now run the persona prompts. For each prompt $(p, j)$, persona $p$ in template $j$, and each kept vector, the score is the activation weighted by how well the vector matches the probe:

$$
a_{i,p,j}^l = m_{i,p,j}^l \cdot \cos\theta_i^l, \qquad A_{p,j}^o = \frac{1}{\lvert \hat{V}^o\rvert}\sum_{v_i^l \in \hat{V}^o} a_{i,p,j}^l
$$

Here $\hat{V}^o$ is the set of kept vectors for party $o$. A diametric vector has a negative cosine, so when it fires it subtracts from the party's score. The activations are also normalized within each layer across all personas and templates, though no formula is given.

A tiny example with illustrative numbers makes the bookkeeping concrete, leaving the normalization out.

![Worked example: three kept value vectors with activations and cosines, their products drawn as signed bars, and the average giving the party score](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-2.webp)

*One persona, one party, three kept vectors. Two aligned vectors add evidence, the diametric one subtracts, and the mean is the party score. Numbers are mine.*

The aggregation then groups personas by attribute. For attribute $k$ (say age) and each of its categories $g$:

$$
\Psi_{k,g} = \mathbb{E}_{p\sim\mathcal{P}_{k,g},\; j\sim\mathcal{J}}\big[A_{p,j}\big]
$$

$\mathcal{P}_{k,g}$ is the set of personas whose attribute $k$ equals $g$, and $\mathcal{J}$ the templates. Personas are sampled so that category frequencies match the survey, which makes this a Monte Carlo estimate. The vector over categories is then normalized into a distribution.

That last step is underspecified. Scores can be negative because of the diametric vectors, and the paper does not say how negative values become probabilities. A shift, a clip and a softmax would each give a different $\Psi$, and the distances below depend on it.

### Scoring against the survey

Three distributions are compared per attribute and party: latent, output-probability and survey. Nominal attributes such as gender use Jensen-Shannon distance. Ordered ones such as age use the first Wasserstein distance, which charges more for putting mass far from where it belongs.

$$
\Delta_k = D\big(\Psi_k^{prob}, \Psi_k^{survey}\big) - D\big(\Psi_k^{latent}, \Psi_k^{survey}\big)
$$

The latent method "wins" attribute $k$ when $\Delta_k \gt 0$. The **win-rate** is the fraction of attributes it wins. It counts wins and ignores how large they are, so read it with the distance distributions in the appendix.

## Results

### Across models and countries

![Figure 2 from Ball et al. (2026): win-rate of the latent estimate over output probabilities for seven models and six countries](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-fig2.webp)

*Figure 2 of the paper. A bar above 50 percent means the latent estimate is closer to the survey on most attributes for that model and country.*

The paper says the results consistently show latent estimates *can be leveraged* to predict survey outcomes more closely. The bars show what that phrasing allows. By my count from the plot, only about 12 of the 42 model and country cells are clearly above one half, a few more sit at it, and many are between 25 and 40 percent.

So on a typical attribute, the output probabilities are at least as good as often as not. The case for the method is that it wins on a meaningful minority you might be able to identify, not that it is a better default.

The second observation is about tuning. Instruction-tuned versions mostly have higher win-rates than their base models, clearly so for Llama 3.1. The authors read this as alignment pushing output probabilities away from the survey, which makes the internal signal relatively more useful. Note that a relative win can rise because the baseline got worse.

| Comparison | What the paper reports | How to read it |
| --- | --- | --- |
| Latent vs output probabilities | Latent is closer on some attributes, varying by model and country | Selective, not a general improvement |
| Instruct vs base | Win-rates rise for most countries and models | Tuning may degrade the output readout |
| Latent vs in-context baseline | In-context is worse for most parties and models | Probe data alone does not explain the gain |
| Selected vs random vectors | Only selected vectors move party logits | The directions are causally relevant |

The in-context baseline hands the model the same party-position data in the prompt, one example per party, then scores the parties as usual. It beats chance but mostly trails the latent method. It rules out "the gain is just the extra data", though one example per party is a light version of that baseline.

### By party, and the oracle problem

![Figure 3 from Ball et al. (2026): median absolute error per party, with black points for probability estimates and green for the combined estimate](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-fig3.webp)

*Figure 3 of the paper. Black is output probabilities alone; green substitutes the latent estimate where it does better.*

This is the most visually persuasive figure and the one to read most carefully. The error is for estimating the probability of a party given a persona category. Some green points sit far left of their black partners.

But the green series is defined as choosing the mechanistic estimate *when it outperforms* the probability estimate. Outperformance is measured against the survey, the very thing being forecast. The paper's own caption calls these "potential gains", and that is the right reading: an upper bound that assumes you already know the answer.

In a real forecast you do not have the survey. The figure shows that the two estimators make different errors, which is useful, but not how much of the gap you could capture.

### By attribute

![Figure 4 from Ball et al. (2026): latent win-rates by persona attribute and country](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-fig4.webp)

*Figure 4 of the paper, aggregated over models.*

The authors highlight demographics. Age, education and employment have high win-rates in the United States and United Kingdom, while New Zealand does much worse on the same attributes. Opinion attributes vary more: political orientation gains are strongest in the UK and weak in several other countries, and Germany does well on demographics but poorly on immigration.

The proposed explanation is that demographic information is spread diffusely through the model, so the output layer expresses it badly. A stated ideology is already salient at the output. That is a reasonable hypothesis, but the country-to-country swings are large enough that it cannot be the whole story.

Note also that this figure measures category shares given a party, while Figure 3 measures party shares given a category. The two are different conditionals, and a method can do well on one and poorly on the other.

## When should you use it? The entropy gate

The practical question is how to decide without the survey. The authors propose a gate based only on the model's own output: the normalized entropy of the probability-based distribution over an attribute's categories.

$$
H_{norm}(q) = \frac{-\sum_{g=1}^{G} q_g \log q_g}{\log G}
$$

Here $q_g$ is the output-probability share of category $g$ among $G$ categories. The value runs from zero (all mass on one category) to one (uniform). Use the latent estimate only when it exceeds 0.85.

![Two bar charts of age shares: a peaked output distribution with low entropy keeps the probabilities, a flat one with high entropy opens the gate to latents](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-3.webp)

*The gate on illustrative shares. I computed the entropies from the bar values shown.*

The intuition is that a flat output means the model's surface answer is saying little, so there is room for another readout to help. A peaked output already commits to something.

![Figure 5 from Ball et al. (2026): median error with probability estimates and after entropy-gated substitution of latent estimates](/imgs/blogs/reading-between-the-tokens-improving-preference-predictions-through-mechanistic-fig5.webp)

*Figure 5 of the paper, for four instruction-tuned models. Green triangles reduce error, red increase it, grey are unchanged.*

This is a much better test than Figure 3, because the gate does not look at the survey. It produces both green and red triangles, so it is not an oracle. Several rows, including education and employment, are mostly grey: the gate never fired there, and errors remain in the range of roughly 30 to 38 points.

Some limits remain. The threshold of 0.85 is reported without a held-out country or election used to choose it, so it may be tuned to this data. The accompanying regression is fit on cases where $\Delta_k \gt 0$, which conditions on the outcome and cannot tell you how often high entropy leads to a loss.

## Critique

### What is strong

The design is unusually broad for an interpretability application: six countries, several languages, seven models, survey-weighted ground truth. The authors test causality twice, with the sign flip and with the non-political intervention against random directions. They also report mixed results plainly, including countries where the method does badly.

The entropy gate is the most reusable idea. It turns "sometimes better" into a decision rule you could evaluate in advance, similar in spirit to abstention rules built on internal signals.

### What is weak or missing

**No calibration baseline.** The gains concentrate where outputs are diffuse or collapsed, and the latent scores are normalized activations with their own spread. Temperature-scaling the output probabilities, with the temperature fit on one country and tested on others, is the obvious cheap competitor. It is not reported.

**No random-set forecasting control.** Random vectors are tested for their effect on logits, not run through the full forecasting pipeline. If a random set of the same size, normalized and averaged the same way, also won a similar share of attributes, the party-specific story would weaken. A flat distribution can beat a badly peaked one without knowing anything.

**Possible leakage.** Four of the six elections (Canada 2019, New Zealand 2020, Germany and the Netherlands 2021) took place well before these models were trained, so their results were plausibly in the pretraining text. The persona prompts name the election year. The 2024 UK and US elections fall after the training data of some of the models, such as Mistral 7B, but I did not find an analysis that separates the two situations, so "forecasting" is not isolated as a test.

**Underspecified normalization.** As noted above, the step from signed activation scores to a distribution is not given, and layer normalization of activations is mentioned without a formula.

**Representational readout only.** The method compares one hand-built readout with the output layer. It does not compare with a probe fit directly on persona-prompt activations, or with a tuned-lens style readout, so we cannot say value vectors are the *right* place to look.

### What would change my mind

I would accept the stronger claim, that models hold preference information the output layer loses, under three conditions. The latent estimate would have to beat temperature-scaled probabilities and a matched random-vector pipeline by a clear margin. The entropy threshold would have to be fixed on some countries and hold on others. And the gain should survive when only elections held after each model's training cutoff are counted.

If temperature scaling matched the win-rates, I would read the result as a calibration finding with an interpretability-flavored estimator. That would still be useful, but a different paper.

## Takeaways

- Do not treat next-token probabilities as the only readout of a model. For distributional questions, internal directions make different errors.
- "Different errors" is not "smaller errors". Check the win-rate per setting, and be suspicious of any comparison that picks the winner with the test labels.
- A signal you can compute from the model alone, here output entropy, is what makes a second estimator usable.
- A probe's high accuracy on its training task says little about transfer. The causal checks matter more, and even they show modest effects.
- None of this means a model holds political beliefs. The authors stress that these are learned statistical associations, and that the method complements surveys without replacing them.

The authors also flag misuse: the same extraction could support population profiling or targeted political messaging. That deserves weight for any method whose output is a finer-grained guess about how groups vote.

## References

- Sarah Ball, Simeon Allmendinger, Frauke Kreuter, Niklas Kühl. [Reading Between the Tokens: Improving Preference Predictions through Mechanistic Forecasting](https://proceedings.mlr.press/v306/ball26a.html). ICML 2026, PMLR 306. Also on [arXiv:2602.02882](https://arxiv.org/abs/2602.02882).
- [Linear representations of political perspective emerge in large language models](/blog/paper-reading/ai-interpretability/linear-representations-of-political-perspective-emerge-in-large-language-models), a probing study of the left to right axis in attention heads.
- [Probing for arithmetic errors](/blog/paper-reading/ai-interpretability/probing-for-arithmetic-errors-in-language-models), on reading what a model knows before it answers.
- [Do value vectors in deep layers need the residual stream?](/blog/paper-reading/ai-interpretability/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream), more on MLP value vectors.
