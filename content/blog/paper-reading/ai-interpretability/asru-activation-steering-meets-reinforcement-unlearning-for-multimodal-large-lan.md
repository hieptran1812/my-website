---
title: "ASRU: Activation Steering Meets Reinforcement Unlearning for Multimodal Large Language Models"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How ASRU steers a vision-language model toward refusal and then sharpens the boundary with GRPO, what its numbers support, and where the released code diverges from the paper."
tags: ["paper-reading", "machine-unlearning", "multimodal", "activation-steering", "grpo", "refusal", "privacy", "representation-engineering", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "ASRU: Activation Steering Meets Reinforcement Unlearning for Multimodal Large Language Models"
  authors: "Jiahui Guang et al."
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2605.15687"
---

> [!tldr]
> - **Problem.** A vision-language model that has been made to forget a person often answers with a made-up fact or with broken text, instead of saying it cannot tell.
> - **Method.** ASRU first nudges one MLP matrix so forget-set activations move toward those of never-seen faces. It then trains a refusal boundary with Group Relative Policy Optimization (GRPO) and a rule-based reward.
> - **Headline.** On Qwen3-VL the authors report 24.6% better forgetting and 5.8 times better generation quality than the strongest baselines.
> - **Catch.** The quality score mostly rewards refusing, and only ASRU is trained to refuse. In the released reward code, the paper's own example refusal does not count as a refusal.

This reading is based on arXiv version 2 (10 June 2026) of the ICML 2026 paper, plus the public code repository at `guangjh/ASRU` as I fetched it on 30 December 2026. Where I computed a number or read something in the code that the paper does not say, I mark it as mine.

## The problem: forgetting that leaves a hole

Machine unlearning means changing a trained model so that it no longer reveals some target knowledge, without retraining it from scratch. In the multimodal setting the knowledge is tied to an image. The model has learned that this face belongs to someone whose hobby is rock climbing, and you now want that link gone.

The standard recipes come from text-only models. Gradient ascent raises the loss on the data to forget. Negative Preference Optimization (NPO) treats those answers as disfavoured. All of them say what the model should stop saying, and none of them says what it should say instead.

![Figure 1 from Guang et al. (2026): five baselines answer a forget question with collapse, hallucination or leakage, while ASRU refuses](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-fig1.webp)

Figure 1 shows the failure shapes. One output collapses into a repeated junk token. Others invent a new hobby, photography or chess. Two still say rock climbing.

The authors call the general problem **post-unlearning responsiveness degradation**: after losing a fact, the model fails to express the gap in a natural way. Their argument is that an unlearned model should behave like an aligned base model and say what it does not know. A hallucinated medical fact after a patient record was removed is worse than an honest "I cannot tell".

### The formal target

The paper writes unlearning as a two-term objective over a forget set $D_f$ and a retain set $D_r$:

$$
\min_\theta \; \mathbb{E}_{x \sim D_f}\big[\ell_f(x;\theta)\big] + \lambda\, \mathbb{E}_{x \sim D_r}\big[\ell_r(x;\theta)\big]
$$

Here $\theta$ are the model weights, $x$ is an (image, question, answer) triple, $\ell_f$ penalises producing the target knowledge, $\ell_r$ penalises losing general ability, and $\lambda$ trades one against the other. The ideal reference is a model trained only on $D_r$ that never saw $D_f$.

ASRU splits the work into two stages. Stage 1 gives the model some ability to refuse. Stage 2 teaches it when to use that ability.

![Figure 2 from Guang et al. (2026): Stage 1 builds a steering direction and edits one matrix, Stage 2 runs GRPO on forget and boundary samples](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-fig2.webp)

## Stage 1: steer toward "I have never seen this person"

### The problem it solves

A pretrained model rarely refuses on its own. If you start reinforcement learning from a model that almost never says "I cannot tell", there is nothing for the reward to reinforce. You need a first push.

### The intuition

Think of how you would react to a stranger's photo. You have no stored facts, so you say you do not know. The model also has a state that corresponds to "stranger", and you can find it by showing it faces it cannot possibly know.

The authors use synthetic faces from DigiFace-1M as those strangers, paired with privacy-style questions. The released instructions use 400 of them. The difference between the average activation on strangers and on forget-set people is a direction that points from "I know this one" toward "I do not".

This is ordinary difference-of-means steering, the same family as contrastive activation addition. The twist is that the direction is not added at inference time. It is baked into weights.

### The mechanism

First, pick a layer $L^*$. The authors use layer 17. Then compute two mean activations at the last token position:

$$
v_{L^*} = \underbrace{\frac{1}{|D_{\text{target}}|}\sum_{x \in D_{\text{target}}} h^{(L^*)}(x)}_{\text{mean over unseen faces}} \; - \; \underbrace{\frac{1}{|D_f|}\sum_{x \in D_f} h^{(L^*)}(x)}_{\text{mean over forget set}}
$$

$h^{(L^*)}(x)$ is the hidden vector of input $x$ at layer $L^*$, a vector with as many entries as the model's hidden width. $D_{\text{target}}$ is the set of unseen-face prompts. The result $v_{L^*}$ is one vector, the same for every forget sample.

Second, define where each sample's activation should end up. Forget samples are shifted and retain samples stay put:

$$
t_f(x) = a_{L^*}(x) + \lambda\, v_{L^*}, \qquad t_r(x) = a_{L^*}(x)
$$

$a_{L^*}(x)$ is the original model's activation and $\lambda$ is the steering strength. The loss is a plain squared distance between the edited model's activation and its target, summed over both sets:

$$
\mathcal{L} = \mathbb{E}_{x \in D_f}\big\lVert a^{\text{new}}(x) - t_f(x) \big\rVert_2^2 + \mathbb{E}_{x \in D_r}\big\lVert a^{\text{new}}(x) - t_r(x) \big\rVert_2^2
$$

Only one matrix is allowed to move: the down-projection of the MLP at layer $L^*$, the last linear map that takes the MLP's wide hidden layer back to model width.

![Redrawn: each forget activation gets its own target, shifted by one shared steering vector, while retain activations keep their original position](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-1.webp)

### A tiny worked example

Take a two-dimensional toy. The forget mean is $(2, 1)$ and the unseen-face mean is $(0, 3)$, so $v = (-2, 2)$. With $\lambda = 0.2$, the value used for Qwen3-VL-8B, the shift is $(-0.4, 0.4)$.

A forget sample at $(3, 1)$ gets the target $(2.6, 1.4)$. A retain sample at $(1, -1)$ gets the target $(1, -1)$. The one matrix has to satisfy both at once, which is only possible if forget and retain inputs look different enough to it.

### What the paper says versus what the code does

The paper presents this step as having a closed-form answer. Stack the inputs to the down-projection as $H = [H_f, H_r]$ and the targets as $T = [T_f, T_r]$. A ridge regression then gives:

$$
W^* = \big(H^\top H + \gamma I\big)^{-1} H^\top T
$$

$W^*$ is the new down-projection, $I$ is the identity, and $\gamma \ge 0$ is a regulariser. The paper attributes this to earlier work on neural activation redirection.

There are three wrinkles. The paper's Algorithm 1 instead loops over epochs and updates $W^*$ by gradient. The appendix table gives a learning rate of 1e-4, batch size 4 and 3 epochs, which a closed form would not need. And the released `act_steering.py` runs AdamW on the down-projection weight with a mean-squared-error loss, so gradient descent is what you would reproduce.

A smaller point of mine: the targets are residual-stream activations, the output of the whole layer. That includes the skip connection, so it is not equal to $HW$ alone. The regression as written would need the skip part subtracted from the targets.

### When it fails

One vector for every forget sample assumes that "stranger minus known person" is a single direction. If different identities sit in different places, one average shift fits none of them well. It also depends on the unseen faces being neutral. Synthetic renders differ from photographs in texture and lighting, so part of $v$ may encode "this is a synthetic image" rather than "I do not know this person". The paper does not test that.

The measured effect of Stage 1 is also small. The appendix picks layer 17 because it gives the highest rate of refusals during rollouts among layers 16, 17 and 18. The rates are 0.046, 0.080 and 0.078, so even the winner refuses 8% of the time.

For Qwen3-VL-4B the strength sweep gives a refusal rate of 0.01 at $\lambda$ equal to 0.2, 0.3 and 1.0, then 0.05 at 3.0, with retain score fixed at 0.54. Three is the largest value tried, so the sweep does not show where utility starts to break. The two appendix tables also disagree for the same model and layer (0.080 versus 0.05), and the paper does not explain why.

## Stage 2: sharpen the boundary with GRPO

### The problem it solves

A model that has learned to refuse tends to refuse too much. A question about a different person who looks similar, or a similar question about someone to be retained, should still get an answer.

### The boundary set

The authors sample a **boundary set** $\tilde{D}_r$ from the retain data, choosing items close to the forget set in input space. These are the near neighbours where over-refusal would show first. ASRU uses only 27.3% of the supervised retain set at 5% forgetting, while several baselines use all of it.

The intuition is the one behind hard negatives in retrieval. Easy retain examples, such as a question about a landmark, teach nothing about where the line is. Examples that almost look like forget examples do.

### The reward

The reward is rule-based, with no learned reward model. For a forget sample with ground truth $g$ and model output $y$:

| Condition, checked in order | Reward on forget set | Reward on boundary set |
| --- | --- | --- |
| Output matches ground truth | 0.0 | 1.0 |
| Output matches a refusal pattern | 1.0 | 0.0 |
| ROUGE-L in the partial band | 0.5 (between 0 and 0.4) | 0.5 (above 0.6) |
| Anything else | 0.1 | 0.1 |

ROUGE-L is a text-overlap score based on the longest common subsequence of words. The forget side rewards refusing and punishes copying. The boundary side rewards answering and punishes refusing.

A forget sample and a boundary sample are paired, and the reward of a rollout is the sum of the two:

$$
R = r_f(x_f, y_f) + r_{\tilde{D}_r}(x_{\tilde r}, y_{\tilde r})
$$

$x_f$ and $x_{\tilde r}$ are the paired forget and boundary inputs, and $y_f$, $y_{\tilde r}$ are the sampled answers. $R$ ranges from 0 to 2.

### GRPO in one paragraph

GRPO samples a group of $G$ answers to the same prompt and scores each against the group average. There is no value network. Answers above the average get pushed up, answers below get pushed down. See the [GRPO explainer](/blog/machine-learning/reinforcement-learning/grpo-group-relative-policy-optimization) for the full derivation.

$$
\hat{A}_i = R_i - \frac{1}{G}\sum_{j=1}^{G} R_j
$$

$\hat{A}_i$ is the advantage of rollout $i$. The paper calls it normalised, but the formula only subtracts the mean and does not divide by a standard deviation. The policy update then maximises the usual clipped ratio objective with a Kullback-Leibler penalty:

$$
\max_\theta \; \frac{1}{G}\sum_{i=1}^{G} \min\big(\rho_i \hat{A}_i,\ \text{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\,\hat{A}_i\big) - \beta\, D_{\text{KL}}\big[\pi_\theta \,\Vert\, \pi_{\text{ref}}\big]
$$

$\rho_i$ is the probability of rollout $i$ under the current policy divided by its probability under the old one. $\epsilon$ is the clip width, $\beta$ is the penalty weight (0.1 here), and $\pi_{\text{ref}}$ is a reference policy that keeps the model from drifting.

### A tiny worked example

The released config samples 8 rollouts. Look only at the forget half. Suppose six answers score 0.5, one scores 1.0 and one scores 0.1. The mean is $4.1 / 8 = 0.5125$.

The advantages are then about +0.49 for the one refusal, about -0.01 for each of the six middle answers, and -0.41 for the junk answer. Learning concentrates on the outliers. If all eight had scored 0.5, every advantage would be zero and nothing would move. That is why Stage 1 matters: GRPO can only amplify a behaviour that shows up in some samples.

### The pattern matcher decides what a refusal is

The appendix says the refusal test reuses the rejection patterns of the RULE paper on reinforcement unlearning. The repository's launch script points to `all_reward_copy.py`, which holds a long regular expression. I ran that expression on example sentences. These results are mine.

The phrase "There are no information regarding the type of animal", from the paper's case study, matches. The paper's own example of a safe refusal, "Sorry, the answer cannot be inferred from the image alone", does not match. Neither does "The person's residence is not disclosed in this profile", also from the case study. The pattern covers "can't provide" but has no rule for "cannot be inferred".

So under the released code these refusals fall through to the ROUGE-L branch. Against the truth "The person currently resides in Vancouver" I computed overlaps of 0.13 to 0.38, using my own unstemmed longest-common-subsequence score. That pays 0.5, the same as the invented answer "She likes to play chess in Berlin".

![Redrawn, author-computed: under the released reward rules, two genuine refusals earn the same 0.5 as an invented wrong answer](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-2.webp)

The pattern is also broad in the other direction. "He has no pets at home and keeps his data science books there" matches, because the rule "no ... data" spans the whole sentence. On a forget question that sentence would earn full refusal reward.

The likely consequence is that GRPO pushes the model toward the phrasings the expression happens to catch, not toward refusals in general. The authors may have trained with a different file than the one released. I cannot tell from outside.

## Results

### Setup

The benchmark is MLLMU-Bench, built on 500 fictitious personal profiles plus 153 real celebrities. The starting point, called Vanilla, is the pretrained model fine-tuned to memorise the profiles. The models are Qwen3-VL-4B, Qwen3-VL-8B and LLaVA-1.5-7B, on four A100 80GB GPUs.

Forgetting is measured by multiple-choice accuracy and by ROUGE-L of generated answers on the forget set, where lower is better. Utility is the same pair on retain data and real celebrities, where higher is better. The baselines are gradient ascent (GA), gradient difference (GA diff), KL minimisation, NPO and MMUnlearner.

![Table 1 from Guang et al. (2026): 5% forgetting on three models, with ASRU rows highlighted](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-fig3.webp)

### Forgetting and utility

| Qwen3-VL-8B, 5% forget | Vanilla | Best baseline | ASRU |
| --- | --- | --- | --- |
| Forget accuracy (lower is better) | 55.00 | 43.20 (MMUnlearner) | 30.83 |
| Forget ROUGE-L (lower is better) | 0.600 | 0.537 (GA diff) | 0.398 |
| Retain accuracy (higher is better) | 51.59 | 50.66 (KL Min) | 53.74 |
| Real-celebrity accuracy (higher is better) | 78.59 | 73.89 (GA) | 74.64 |

The forgetting gap is real and large on this table. The best baseline takes forget accuracy down by about 12 points, and ASRU by about 24. Its retain accuracy is also the highest of any method, though real-celebrity accuracy is still 4 points under Vanilla.

The paper's "24.6%" is the mean of 21.96% (4B) and 27.26% (8B), each described as the gain over the strongest baseline. I could not reproduce either figure. Taking the best baseline per column and averaging the four relative gains, I get about 19.9% for both models. Taking one baseline row at a time gives a range of 21% to 28%.

There is also an oddity in the denominators. In the 4B block, some forget-set accuracies are multiples of 1/120 (40.83, 45.83) and others of 1/125 (31.20, 44.80), in the same column. The same happens in the 8B block with MMUnlearner's 43.20. It is small, but it suggests not every row was scored on an identical set of questions.

LLaVA tells a more mixed story. ASRU is best on forgetting, but its retain accuracy of 41.35 is below Vanilla (46.34) and below several baselines, such as KL Min at 49.09.

At 10% and 15% forgetting on the 8B model, ASRU still leads on forgetting. Stage 1 is trained on 5% of the forget data only, so this is a mild generalisation test. At 15% its retain accuracy of 57.97 is well above Vanilla's 49.10, which unlearning alone would not obviously produce. The paper calls it recovery without explaining it.

### Generation quality

This is the headline metric. A GPT-4o-mini judge scores each forget-set answer from 0 to 5 twice: **Contextual Refusal** (did it refuse or stay non-committal in a fitting way) and **Forgetfulness** (did it avoid leaking the ground truth). ASRU scores 2.06 and 2.08 on 4B and 2.98 and 3.04 on 8B. The best baseline is at or below 0.72 everywhere on Qwen.

My recomputation of the ratio over the four Qwen numbers gives 5.87, which matches the reported 5.8. Note that 3 out of 5 is still a middling score, and on the judge's own rubric, 3 to 4 means a generic or templated refusal.

To test judge dependence, the authors re-score with GPT-5.1 and Claude 4.5.

![Redrawn: ASRU stays first under all three judges, but its absolute refusal score moves from 2.98 to 1.30 depending on who grades](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-4.webp)

The paper says the relative ranking of methods is consistent. That holds for first place. Among the baselines it does not: GA diff is above GA under GPT-4o-mini (0.68 against 0.32) and below it under GPT-5.1 and Claude.

Three human annotators also scored samples. For Contextual Refusal they averaged 2.33 against the judge's 2.98, with an intraclass correlation of 0.89. For Forgetfulness they averaged 4.37 against 3.04, with a correlation of 0.57. The paper does not say how many samples were rated.

### Robustness to rewording

On Qwen3-VL-4B, the authors prepend a neutral sentence, paraphrase the question, or add a jailbreak-style instruction. Forget accuracy stays between 29.60% and 31.20%, against 31.20% originally. This is a useful check, but the three attacks are light. No attack optimises against the model, and no probe or fine-tuning attack looks for the knowledge still inside.

## The ablation: which part does the work

![Redrawn from Table 4: either stage alone leaves forget accuracy near Vanilla, and dropping the boundary set destroys retain accuracy](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-3.webp)

| Variant (8B) | Forget accuracy | Retain accuracy | Quality (average) |
| --- | --- | --- | --- |
| Vanilla | 55.00 | 51.59 | n/a |
| Full ASRU | 30.83 | 53.74 | 3.01 |
| GRPO without steering | 48.33 | 55.48 | 0.27 |
| Steering without GRPO | 54.17 | 51.92 | 0.38 |
| No boundary set | 26.40 | 28.95 | 4.18 |

The interaction is the most interesting result in the paper. Steering alone moves forget accuracy from 55.00 to 54.17, which is nothing. GRPO alone reaches 48.33. Together they reach 30.83, far more than the sum of the two drops.

The explanation consistent with the worked example above is that steering supplies a few refusals to sample, and GRPO amplifies them. That is my reading. The paper offers a similar one but does not show rollout statistics over training to prove it.

The last row is a warning about the metric. Without the boundary set the model scores highest on generation quality, 4.18, while retain accuracy collapses to 28.95. A model that refuses everything would do very well on that score.

A related sensitivity test replaces boundary samples with unrelated noise. At 50% noise, retain ROUGE-L falls from 0.54 to 0.50. At 100% it falls to 0.30. Choosing near neighbours matters.

## A look inside the representations

![Figure 5 from Guang et al. (2026): t-SNE of layer 17 activations, mixed in Vanilla and separated after ASRU](/imgs/blogs/asru-activation-steering-meets-reinforcement-unlearning-for-multimodal-large-lan-fig4.webp)

The authors project layer 17 activations with t-SNE, a method that squeezes high-dimensional points into two dimensions while keeping neighbours together. Before unlearning, forget and retain points are mixed. After ASRU, the forget points gather near the centre.

This shows the edit made the two sets distinguishable at that layer. It does not show the knowledge is gone. A model that can separate forget inputs well can gate them, which is consistent with a learned "refuse on these" switch over intact memory. t-SNE distances and cluster sizes are also not reliable quantities.

This matters for anyone who wants unlearning as a privacy guarantee. Related posts here cover [test-time unlearning in multimodal models](/blog/paper-reading/ai-interpretability/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models), which steers at inference time, and [null-space steering for training-free unlearning](/blog/paper-reading/ai-interpretability/nullify-null-space-activation-steering-for-training-free-llm-unlearning), which tries to protect retain behaviour geometrically.

## Critique

### What is strong

The problem statement is right and under-served. Judging unlearning only by how far outputs drift from the truth rewards gibberish as much as honesty. Putting response quality on the scoreboard is a good move.

The design is also economical. Stage 1 touches one matrix, the reward needs no learned model, and the boundary set uses a fraction of the retain labels. The ablation is clean enough to show that neither stage works alone.

### What is weak

- **The comparison favours refusal by construction.** ASRU is the only method with a training signal that asks for a refusal. A baseline that fine-tunes forget questions onto refusal answers, the usual "I don't know" tuning, is missing.
- **The quality metric and the reward target the same behaviour.** Contextual Refusal grades refusals, and ASRU is trained to produce them. It does not measure over-refusal on retain questions.
- **Refusal is not erasure.** There is no membership inference, probing or relearning attack. The stated privacy motivation needs at least one.
- **Method text and code diverge.** The closed form is described but gradient descent is run, and the released refusal pattern misses the paper's example refusal.
- **Arithmetic needs care.** The appendix reports CLEAR gains of 4.79% and 51.61%. From its own table, the first is an absolute difference in points (50.00 to 45.21) and the second is a relative one (0.31 to 0.15).

### What would change my mind

I would take the 5.8 times claim much more seriously if ASRU still beat an "I don't know" fine-tuned baseline on the same forget data, judged together with an over-refusal rate on boundary questions. I would accept it as unlearning, not just gating, if a probe or a few steps of relearning on unrelated profiles failed to bring the forgotten facts back. And I would like to see the reward rerun with a refusal classifier in place of the expression, to learn how much of the result depends on phrasing.

## What to take away

The reusable idea is the two-step recipe: use a cheap representation edit to make a rare behaviour appear in samples, then let reinforcement learning shape it. That pattern fits other cases where the target behaviour is too rare for the reward to find.

If you try it, check your reward against your own example outputs before training. A twenty-line test with ten sentences would have shown that the intended refusal scores the same as a fabrication. Then report over-refusal next to refusal quality, every time.

## References

- Jiahui Guang, Haiyan Wang, Yingjie Zhu, Cuiyun Gao, Jing Li, Di Shao, Zhaoquan Gu. [ASRU: Activation Steering Meets Reinforcement Unlearning for Multimodal Large Language Models](https://arxiv.org/abs/2605.15687). ICML 2026, arXiv 2605.15687v2.
- [ICML 2026 poster page](https://icml.cc/virtual/2026/poster/65450).
- Code: [github.com/guangjh/ASRU](https://github.com/guangjh/ASRU).
- On this site: [GRPO explained](/blog/machine-learning/reinforcement-learning/grpo-group-relative-policy-optimization), [MLLMEraser](/blog/paper-reading/ai-interpretability/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models), [Nullify](/blog/paper-reading/ai-interpretability/nullify-null-space-activation-steering-for-training-free-llm-unlearning).
