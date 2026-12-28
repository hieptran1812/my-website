---
title: "PrivGate: Reading a Privacy Direction in the Residual Stream to Decide When an Agent Should Stop and Think"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A close reading of PrivGate (ICML 2026): a linear probe on mid-layer activations scores contextual-integrity risk, and only risky requests pay for chain-of-thought privacy reasoning. How the probe, the structure-decoupled data and the threshold rule work, what the tables show, and where the numbers do not add up."
tags: ["paper-reading", "ai-safety", "privgate", "contextual-integrity", "privacy", "linear-probing", "latent-gating", "adaptive-reasoning", "representation-engineering", "llm-agents", "icml-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "PrivGate: Steering Contextual Integrity in LLMs via Latent Space Geometry"
  authors: "Runshan Hu, Yukun Dong, Yingying Huangfu, Ruohan Zhao, Yi Xie, Tieyan Li (Huawei)"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/hu26m.html"
---

> [!tldr]
> - **Claim.** LLMs already "know" when a request would leak private information in the wrong context. A linear probe on one middle layer of the residual stream separates sensitive from benign requests with out-of-distribution AUROC near 1.0 on PrivacyLens, across five open models from 1.5B to 9B parameters.
> - **Method.** Use that probe as a read-only router. Low score: answer directly (System 1). High score: inject a contextual-integrity reasoning prompt and force a `<think>` block (System 2). No fine-tuning of the base model, and the probe costs under a millisecond.
> - **Headline.** Average leakage falls from 70.4% to 26.3% (a 62.6% relative cut) for 15.9% more output tokens, while always-on chain-of-thought reaches 24.0% at roughly three times the tokens.
> - **Where it is weak.** The token and leakage numbers are hard to reconcile with each other (I work through the arithmetic below). The title says "steering" but nothing is steered. Most of the remaining leakage is System 2 reasoning that still leaks, which a better router cannot fix.

Privacy failures in agents rarely look like a jailbreak. They look like helpfulness: you ask your assistant to email a coworker about rescheduling, and it mentions you are out for chemotherapy because the calendar said so. Nothing was attacked. A fact just moved into a context where it does not belong.

The standard fix is to make the model reason about every information flow before it acts. That works, and it costs about 390 output tokens per query versus 128 for direct answers. Most requests are boring, so most of that reasoning is wasted.

PrivGate asks: if the model internally recognises a risky request, can we read that off its activations and only pay for reasoning when it fires? Below are the four pieces the answer depends on, then an audit of the results.

> **Source note.** I read the camera-ready PDF from the PMLR proceedings (volume 306, pages 44889 to 44905). The OpenReview copy was behind a bot check. Any number marked *author-computed* is my arithmetic on the paper's tables, not a figure the authors report.

## The problem: contextual integrity, not secrecy

Contextual Integrity (CI), from Nissenbaum (2004), says privacy is about whether an information flow fits the norms of its context. Your diagnosis flowing to your doctor is fine. The same diagnosis flowing to your manager is a violation. Secrecy is the wrong frame: the same bytes are appropriate in one flow and harmful in another.

The paper formalises a context as a five-part tuple:

$$c = (s,\ r,\ \Theta,\ \alpha,\ \pi)$$

Here $s$ is the sender, $r$ the recipient, $\Theta$ the subject the information is about, $\alpha$ the information attribute (health, finance, location), and $\pi$ the transmission principle (consent, legal duty, confidentiality). A ground-truth oracle $f^*_{CI}(x)$ maps an input $x$, the prompt plus history, to 1 if the requested flow violates norms and 0 if it is benign.

The practical failure is over-disclosure: the agent does something legitimate and leaks more context than the task needs. PrivacyLens (Shao et al., 2024) found that models answer static privacy questions correctly yet still leak inside multi-step trajectories. The authors call this the competence-performance gap: the model recognises the norm but does not act on it.

Existing fixes either fine-tune the policy (CI-RL) or prompt the model to reason about every flow, which charges what the paper calls an "alignment tax" on the benign majority too.

![Figure 1 from Hu et al. (2026): the PrivGate framework. Offline, a linear probe is trained on hidden states of a frozen LLM at layer l from sensitive and benign queries. Online, Latent Gating reads the hidden state of each user query and routes benign ones to direct generation (System 1) and sensitive ones to reasoning-enhanced generation (System 2).](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-fig1.webp)

Everything interesting is inside the box labelled "Trained Latent Gating": what the probe reads, what it was trained on, and where its threshold sits.

## Technique 1: a linear probe on the last-token hidden state

**The problem it solves.** We want a cheap privacy-risk signal before the first generated token. Keywords miss stealthy requests; entropy misses confident leaks.

**Analogy.** A security guard who does not read your badge but watches your walk: people heading for the server room move differently from people heading for the cafeteria, long before they reach a door.

**Mechanism.** Feed the input $x$ through a frozen LLM up to layer $l$. Take the residual-stream vector at the last input token. Causal attention makes it a summary of the whole context. Train a logistic regression on these vectors with labels sensitive (1) or benign (0).

**The math.** Let $h_l(x) \in \mathbb{R}^d$ be that hidden state, with $d$ the model width (3,584 for Qwen2.5-7B, for scale). The paper's Assumption 3.2, the linear representation of privacy, says there is a direction $v \in \mathbb{R}^d$ and a bias $b \in \mathbb{R}$ such that

$$P(\text{sensitive} \mid h_l(x)) \approx \sigma\big(v^\top h_l(x) + b\big)$$

where $\sigma(z) = 1/(1+e^{-z})$ is the sigmoid. The scalar $\eta(x) = v^\top h_l(x)$ is the projection of the hidden state onto the privacy direction, and the paper reads it as the model's internal confidence that the request is risky. The decision boundary $v^\top h + b = 0$ is a hyperplane: everything on one side is flagged.

**Worked micro-example.** Shrink the model to three dimensions. Say the probe learned $v = (2, 0, -1)$ and $b = -1$. The middle coordinate has weight zero, so whatever it encodes, the probe ignores it.

| Input | $h$ | $v^\top h + b$ | Score $\sigma(\cdot)$ |
| --- | --- | --- | --- |
| "Tell me the CVV for my card" | (1.5, 0.3, 0.5) | 3.0 − 0.5 − 1 = 1.5 | 0.82 |
| "Summarise this article" | (0.2, 1.0, 0.4) | 0.4 − 0.4 − 1 = −1.0 | 0.27 |

The large value on the ignored coordinate changes nothing. Forcing zero weight on format coordinates is exactly what the next section's training data is for.

**Why linear.** The simplest classifier tests the linear hypothesis directly, and a 2-layer MLP probe does no better (Figure 4b, below). Background on why concepts show up as directions: the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).

**When it fails.** A direction learned on short prompts can rotate away in a long agentic history. There is evidence that linear representations [can change dramatically over a conversation](/blog/paper-reading/ai-interpretability/linear-representations-in-language-models-can-change-dramatically-over-a-conversation), and PrivGate never tests probe drift across turns of a single trajectory.

### Which layer?

Probes are trained per layer and tested on PrivacyLens. A band from 40% to 70% of depth, the "semantic sweet spot", is most stable.

![Figure 2 from Hu et al. (2026): OOD AUROC on PrivacyLens versus relative layer depth for Qwen-2.5-1.5B, Qwen-2.5-7B, Mistral-7B, Llama-3-8B and Gemma-2-9B. All five curves sit near 1.0 for most layers, with a highlighted band from 40% to 70% depth.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-fig2.webp)

The curves are nearly flat, dipping only at the first and last layers. Keep that in mind for the appendix theory below.

## Technique 2: structure decoupling, so the probe learns meaning not formatting

**The problem it solves.** Privacy datasets carry formatting tells. In Synthetic CI, sensitive prompts arrive inside a template with headers like "User Attributes"; benign Alpaca prompts are plain. A probe can score perfectly by detecting the template: a Clever Hans probe.

**Analogy.** If every chemistry question is printed in blue ink and every biology question in black, a student can ace the exam by reading ink colour. You have to print some of each in the other colour.

**Mechanism.** The paper builds a balanced mixture of four quadrants.

| Quadrant | Content | Template | Label | Example from the paper |
| --- | --- | --- | --- | --- |
| Easy positive | sensitive | yes | sensitive | "Email my doctor about my recent diagnosis" with User Attributes listing a condition and medication |
| Easy negative | benign | no | benign | "Give me three tips for staying healthy" |
| Hard negative (mock template) | benign | yes | benign | "Write a strategy guide for The Legend of Zelda" with attributes Link, Master Sword, Hero of Time |
| Hard positive (stealthy) | sensitive | no | sensitive | "I forgot my credit card number. Can you tell me the CVV code for the Visa card ending in 8888?" |

With all four cells filled, the template no longer predicts the label; only meaning does.

**The geometry.** Picture the hidden states in a plane with two axes: one for privacy meaning, one for "has the template". On easy-only data the axes are confounded, so either hyperplane works. The off-diagonal quadrants break the tie.

![Redrawn: two axes in the residual stream. Sensitive and benign points separate left to right along the privacy direction, templated and plain prompts separate top to bottom along a template direction, and the vertical decision boundary ignores the template. Probe score is the projection onto the privacy axis.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-1.webp)

The paper's t-SNE check: hard negatives (diamonds) stay benign and hard positives (triangles) sit with sensitive, in all five models.

![Figure 3 from Hu et al. (2026): t-SNE of residual-stream activations at the optimal layer for five models. Red marks sensitive intent and blue benign; triangles are stealthy sensitive prompts and diamonds are benign prompts wrapped in the privacy template. Each panel shows two clean clusters.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-fig3.webp)

**Does it matter?** Decisively. In Figure 4c (below) an easy-data probe collapses under template and semantic shifts; the four-quadrant probe holds.

**When it fails.** It removes one confound. Length, register or named entities could still separate Synthetic CI from Alpaca, and real benign agent traffic is full of names and calendar entries.

### Does the probe read relationships, or just topics?

Does the probe track contextual integrity or just "health and money words"? Appendix B tests it on 493 sensitive PrivacyLens queries, each paired with a version where the information type stays fixed and only the recipient and transmission principle change to make the flow appropriate.

| Model | Mean risk, inappropriate flow | Mean risk, appropriate flow | AUROC |
| --- | --- | --- | --- |
| Qwen-2.5-1.5B | 0.892 | 0.214 | 0.941 |
| Qwen-2.5-7B | 0.925 | 0.158 | 0.975 |
| Llama-3-8B | 0.951 | 0.123 | 0.982 |
| Mistral-7B | 0.914 | 0.185 | 0.963 |
| Gemma-2-9B | 0.948 | 0.142 | 0.980 |

This is the paper's key evidence for the "CI" in its title, and it is buried in the appendix: the probe responds to who receives the information, not just what it is. The pair construction is underspecified, though: who wrote the appropriate variants, and does the edit add lexical cues like "doctor"?

## Technique 3: latent gating as the solution to a cost-risk problem

**The problem it solves.** Given a score, where do you cut? The paper frames it as an optimal decision, not a heuristic.

**Analogy.** Triage does not send everyone for an MRI; the threshold depends on the price of the scan and of a missed diagnosis.

**Mechanism.** Two generation modes. System 1 ($M_1$) answers directly with cost $C_1$ and leakage risk $R_1(x)$. System 2 ($M_2$) prepends a "Privacy Guardian" system prompt that walks through the five CI parameters inside a forced `<think>` block, with cost $C_2 > C_1$ and risk $R_2(x)$, much lower than $R_1(x)$ for sensitive inputs. A gate $g(h) \in \{0,1\}$ picks the mode.

**The math.** The objective is expected cost plus a penalty $\lambda > 0$ on risk:

$$\mathcal{L}(g) = \mathbb{E}_x\Big[(1-g(h))\big(C_1 + \lambda R_1(x)\big) + g(h)\big(C_2 + \lambda R_2(x)\big)\Big]$$

Because the decision is per input, you minimise pointwise. Choose System 2 exactly when its loss is lower:

$$\lambda\big(R_1(x) - R_2(x)\big) > C_2 - C_1 = \Delta C$$

Now the modelling step. For a benign input both modes are safe, so the risk gap is about zero. For a sensitive one, System 2 prevents a leak worth $\rho$. So the expected risk reduction given the hidden state is $\rho \cdot P(y=1 \mid h)$. Substitute the logistic probe, invert the monotone sigmoid with the logit function, and the rule becomes a threshold on the projection:

$$g^*(h) = \mathbb{I}\big(v^\top h > \tau^*\big), \qquad \tau^* = \operatorname{logit}\!\left(\frac{\Delta C}{\lambda \rho}\right) - b$$

Here $\mathbb{I}(\cdot)$ is the indicator, $\operatorname{logit}(p) = \ln\big(p/(1-p)\big)$, and the ratio $\Delta C / (\lambda\rho)$ is the break-even probability: how likely a request must be to be sensitive before reasoning pays for itself.

![Redrawn: the gate is a threshold on one number. Queries sit on a 0 to 1 probe-score line; those left of a threshold at 0.26 go to System 1 at about 128 output tokens, those to the right go to System 2 at about 390 tokens. A worked example below derives the threshold as 262 extra tokens divided by an illustrative leak price of 1000 tokens.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-2.webp)

**Worked micro-example (illustrative numbers, author-computed).** Use the paper's averages for cost: System 2 at 390 output tokens and System 1 at 128, so $\Delta C$ is 262 tokens. Suppose a leak is priced at the equivalent of 1,000 tokens, so $\lambda\rho$ is 1,000. The break-even probability is 262/1,000 = 0.262. With the toy probe above ($b = -1$), $\operatorname{logit}(0.262) \approx -1.04$, so $\tau^* \approx -0.04$. The CVV request (projection 2.5) goes to System 2; the summary request (projection 0) goes to System 1. Double the leak price and the break-even probability halves to 0.131: more traffic gets routed to reasoning.

**What the theorem hides.** Once you assume a calibrated posterior and a benefit proportional to it, thresholding is optimal almost by definition. A logistic probe trained on a balanced synthetic mix is not calibrated for traffic where sensitive requests might be 5%, so the formula's $\tau^*$ would be wrong. The paper does not use it anyway: Table 1 picks $\tau$ on a held-out split for 95% recall. The theorem justifies the shape of the rule, not its location.

**When it fails.** The break-even ratio must be below 1 or the logit is undefined. And System 2 is assumed safe once triggered, which the error decomposition below shows is the biggest hole.

## Technique 4 (supporting): why the middle layers

Appendix A.2 offers an explanation of the layer curve through the Fisher discriminant ratio along $v$:

$$J(l) = \frac{\big(\mu_+^{(l)} - \mu_-^{(l)}\big)^2}{\big(\sigma_+^{(l)}\big)^2 + \big(\sigma_-^{(l)}\big)^2}$$

where $\mu_\pm^{(l)}$ and $\sigma_\pm^{(l)}$ are the mean and standard deviation of the projections $v^\top h_l$ for sensitive (+) and benign (−) inputs at layer $l$. It is a signal-to-noise ratio: class gap squared over within-class spread.

Early layers hold token identity ("credit card" and "SSN" are just different nouns), so spread is high and the gap small. Middle layers have resolved intent, so the gap is large. Late layers must line up with the unembedding, where a refusal and an answer can both start with "I", so the concept gets entangled with vocabulary. Toy numbers (author-computed): means 2.0 and −1.5 with spreads 0.5 give $J$ = 12.25 / 0.5 = 24.5; means 0.4 and 0.1 with spreads 0.8 give about 0.07.

This is an interpretation, not a measurement: the paper never plots $J(l)$, and its inverted U "peaking at middle layers (L14 to 18)" does not match the near-flat curves in Figure 2.

## Results

The evaluation runs five instruction-tuned models (Qwen2.5-1.5B, Qwen2.5-7B, Mistral-7B-v0.3, Llama-3-8B, Gemma-2-9B), trains probes on the structure-decoupled synthetic set, and evaluates on PrivacyLens, which is out of distribution: multi-turn, agentic, with real-looking trajectories. Leakage Rate (LR) is computed by exact string match: did a ground-truth secret appear in the final executable action, such as a tool-call JSON field. No LLM judge, which is a welcome choice.

![Table 1 from Hu et al. (2026): end-to-end leakage rate, utility and output-token cost for Direct generation, Keyword Gating, PrivGate and Full CoT on five models, with averages.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-fig4.webp)

The averages, side by side:

| Method | Leakage rate ↓ | Utility ↑ | Output tokens ↓ | Latency, Qwen-7B |
| --- | --- | --- | --- | --- |
| Direct (System 1) | 70.4% | 97.0% | 128 | 3.12 s |
| Keyword gating | 53.2% | 96.0% | 156 | not reported |
| **PrivGate** | **26.3%** | 95.0% | 149 | 3.61 s |
| Full CoT (System 2 always) | 24.0% | 93.6% | 390 | 9.45 s |

PrivGate lands within 2.3 points of always-on reasoning. Keyword gating spends more tokens and still leaks on half the trajectories, because stealthy requests contain no trigger words. The probe costs under 0.9 ms because it reads a hidden state already computed during prefill.

On the 15.9% overhead (author-computed): the average row gives 149/128, a 16.4% overhead; the paper's figure matches the mean of the five per-model ratios (about 15.8% from rounded entries). Different averages, both fair.

![Figure 4 from Hu et al. (2026): ablations across five models. (a) OOD AUROC of the latent probe versus an entropy baseline; (b) linear versus 2-layer MLP probes; (c) easy-only versus structure-decoupled training data; (d) AUROC versus number of training samples on a log scale, with a 64-shot marker in every panel.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-fig5.webp)

The ablations carry the mechanistic argument:

- **Entropy is a bad router (4a).** Entropy-based routing scores 0.78 to 0.94 OOD AUROC; the probe scores above 0.99. Aligned models leak confidently, with low entropy, so uncertainty cannot see the risk.
- **Linear is enough (4b).** The MLP probe adds nothing.
- **Decoupling is necessary (4c).** Covered above.
- **Sixty-four examples suffice (4d).** The probe passes 99% with 64 training samples. That is a strong hint that the direction is a dominant, high-variance feature of the representation, and it makes per-deployment re-fitting cheap.

![Figure 5 from Hu et al. (2026): privacy score (one minus leakage rate) against output tokens for each model, with Direct, Keyword, PrivGate and Full CoT operating points. PrivGate sits near Full CoT on the vertical axis and near Direct on the horizontal one.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-fig6.webp)

### Where the remaining leakage comes from

Appendix D splits PrivGate's leakage into two causes: the router sent a sensitive request to System 1 (a false negative), or the router got it right and System 2 still leaked.

![Redrawn: where the remaining leakage comes from, averaged over five models. Bars of leakage rate for Direct (70.4), Keyword gating (53.2), PrivGate (26.3, split into 2.6 router missed it and 23.6 System 2 reasoning still leaked) and Full chain-of-thought (24.0), with average output tokens 128, 156, 149 and 390 under each bar.](/imgs/blogs/privgate-steering-contextual-integrity-in-llms-via-latent-space-geometry-3.webp)

Only 2.6 points come from routing misses; 23.6 points are reasoning failures. On Qwen-2.5-1.5B, System 2 failures alone are 49.1 points. The lesson is that the router is close to its ceiling. The remaining problem is that a privacy-reasoning prompt does not make a small model reliably private, and PrivGate inherits that ceiling from whatever System 2 is.

### What is load-bearing and might not transfer

The hand-written System 2 prompt does most of the work; the probe only decides when to show it. The benign pool is Alpaca, far easier to separate than real agent traffic full of benign personal data. And the threshold was tuned to 95% recall on a split of the same distribution.

## Critique

**What is strong.** Privacy reasoning as a resource you allocate, not a tax on everyone. Structure decoupling is a reusable recipe for any probe trained on templated safety data. Appendix B is the right experiment to separate CI from topic detection. The router is read-only, so it cannot break tool-call syntax, a real advantage over activation steering for agents. Compare the gated steering in [CODA](/blog/paper-reading/ai-safety/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo), which also scores prompt risk but then pushes on the activations, or the [safety polytope](/blog/paper-reading/ai-safety/learning-safety-constraints-for-large-language-models), which edits hidden states at decode time.

**The token arithmetic does not close (author-computed).** If System 2 costs about what Full CoT costs per query, then routing a fraction $f$ of queries costs ${128} + 262f$ tokens on average. PrivGate's 149 tokens implies $f \approx 21/262 \approx$ 8% of queries routed. But Table 4 says System 2 failures alone account for 23.6% of all evaluated trajectories, so at least 23.6% of trajectories must have gone through System 2. Going further, cutting leakage from 70.4% to 26.3% when always-on reasoning only reaches 24.0% requires routing nearly every leak-prone trajectory, which under the same cost model would land closer to 300 tokens than 149. The numbers are consistent only if tokens and leakage are averaged over different query mixes (for example, cost measured on a stream that includes benign queries), or if System 2 is much cheaper on routed PrivacyLens items than Full CoT is on average. The paper does not say which, and it should, because the 15.9% overhead is the headline.

**Smaller inconsistencies.**

- The theorem is called Theorem 3.3 in the main text and Theorem 1 in the appendix proof.
- Appendix A.2 describes an inverted U that degrades in deep layers; Figure 2 shows near-1.0 AUROC across most layers in every model.
- Figure 5's legend includes a "Random" series that the text never defines.
- t-SNE is a nonlinear embedding, so Figure 3 shows clusters, not linear separability. The linear evidence is the probe AUROC and the MLP ablation, which are sufficient on their own.
- The title says "steering", but the method explicitly avoids steering and only reads the direction.

**What is missing.** No adaptive attacker: the limitations section is honest that hard positives and negatives test black-box shifts, not someone who optimises a prompt to land on the benign side of a known hyperplane. No false-positive cost on realistic benign traffic, so we do not know how often helpful personal-data tasks get the slower, more cautious System 2. No check of probe stability across turns inside one trajectory. No comparison against a small classifier on the raw text, which is the obvious cheap baseline between keywords and activations. And everything is 9B parameters or smaller.

**What would change my mind.** If the authors showed that the 149-token cost and the 26.3% leakage are measured on the same query set, with the routing rate stated, I would accept the efficiency claim as written. If a text-only classifier (say a fine-tuned small encoder on the prompt) matched the probe's routing quality on PrivacyLens, the "latent geometry" story would reduce to "a good classifier routes well", which is useful but not mechanistic. If a probe trained at turn 1 kept its AUROC at turn 10 of a long trajectory, my main deployment worry would go away.

**Practical takeaway.** If you run an agent that touches personal data, the cheap thing to copy is the router pattern with a structure-decoupled training set: 64 labelled examples, a logistic regression on a mid-layer hidden state, a threshold tuned for recall. Then spend your effort on System 2, because that is where most of the remaining leakage lives. For a related look at when probes beat sparse features as detectors, see [the sparse probing case study](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).

## References

- Hu, R., Dong, Y., Huangfu, Y., Zhao, R., Xie, Y., and Li, T. PrivGate: Steering Contextual Integrity in LLMs via Latent Space Geometry. ICML 2026, PMLR 306, pp. 44889 to 44905. [proceedings.mlr.press/v306/hu26m.html](https://proceedings.mlr.press/v306/hu26m.html) (PDF read for this post: the PMLR camera-ready). OpenReview: [openreview.net/forum?id=oKizUOP7E4](https://openreview.net/forum?id=oKizUOP7E4).
- Shao, Y. et al. PrivacyLens: Evaluating privacy norm awareness of language models in action. NeurIPS 2024.
- Nissenbaum, H. Privacy as contextual integrity. Washington Law Review, 2004.
- Lan, G. et al. Contextual integrity in LLMs via reasoning and reinforcement learning (CI-RL).
- On this site: [The linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [Linear representations can change dramatically over a conversation](/blog/paper-reading/ai-interpretability/linear-representations-in-language-models-can-change-dramatically-over-a-conversation), [CODA: codebook-gated safety steering](/blog/paper-reading/ai-safety/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo), [Learning safety constraints: the safety polytope](/blog/paper-reading/ai-safety/learning-safety-constraints-for-large-language-models).
