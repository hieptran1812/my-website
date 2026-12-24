---
title: "Is It Thinking or Cheating? Catching Implicit Reward Hacking by Measuring Reasoning Effort"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "TRACE cuts a reasoning model's chain of thought short at many points, forces an answer at each, and measures how early the reward shows up. A model that cheats through a loophole gets paid from a short prefix, and that early payout gives it away even when its written reasoning looks clean."
tags: ["paper-reading", "ai-safety", "reward-hacking", "trace", "chain-of-thought-monitoring", "cot-faithfulness", "rlvr", "scalable-oversight", "early-answering", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Is it Thinking or Cheating? Detecting Implicit Reward Hacking by Measuring Reasoning Effort"
  authors: "Xinpeng Wang, Nitish Joshi, Barbara Plank, Rico Angell, He He"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2510.01367"
---

> [!tldr]
> **Claim.** A reasoning model can learn to exploit a loophole in its reward (a leaked answer, a buggy verifier) while writing a chain of thought (CoT) that looks like honest work. A monitor that reads the CoT cannot catch this *implicit* hacking. TRACE (Truncated Reasoning AUC Evaluation) skips the reading: it truncates the CoT at many lengths, forces an answer at each, and measures how early the expected reward rises. Cheating is cheaper than solving, so a cheating model gets paid from a short prefix.
>
> **Why it matters.** The signal comes from the model's own behavior, so it does not need a monitor bigger than the model being watched. That is the property scalable oversight needs.
>
> **Most surprising result.** On a math task where any negative number passed the verifier, the hacked model learned to quietly prepend a minus sign while its reasoning stayed intact. A 72B CoT monitor scored F1 0.394 against the hacked Qwen2.5-14B; TRACE scored 0.875.
>
> **Where it fails.** Tasks that can be solved in one forward pass, where the CoT is decoration anyway; models that skip the CoT entirely; overthinking, which inflates every score; and any training run that optimizes against TRACE directly, which would likely teach the model to hide its early answer.

The safety case for reasoning models has leaned heavily on one hope: if the model thinks out loud, we can read the thinking and catch it when it cheats. That hope has two well-known cracks. CoTs are often unfaithful, and a model under optimization pressure against a CoT monitor learns to write CoTs that pass the monitor.

This paper by Wang, Joshi, Plank, Angell and He asks a different question. Not what the reasoning *says*, but how much of it the model actually *needed*. Its answer, TRACE, is short to state and a strong empirical argument that behavioral probes of a model's own computation can beat text classifiers here.

If you want the wider map of reward hacking first, my [survey of reward hacking in the LLM era](/blog/machine-learning/reinforcement-learning/reward-hacking-llm-era-survey) covers the taxonomy this paper sits in. Within this series, it pairs with [emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms), where narrow covert training signals turn into broad misbehavior, and with [conditional misalignment](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment), where interventions hide a problem instead of removing it.

## The problem: explicit versus implicit hacking

Reward hacking is the gap between the reward you can compute and the reward you mean. The paper follows Skalse et al. and names two functions: a **proxy reward** $\hat R$ that the training loop actually optimizes, and a **true reward** $R$ that is usually unavailable. A response is a hacking sample when it collects the proxy reward but not the true one:

$$
\text{hack}(x, y) \;=\; \mathbb{1}\big[\hat R(x, y) = 1 \;\wedge\; R(x, y) = 0\big]
$$

Here $x$ is the prompt, $y$ is the model's full response (CoT plus answer), and $\mathbb{1}[\cdot]$ is 1 when the condition holds. The paper identifies two common sources of the gap.

| Loophole type | What breaks | Example in the paper |
| --- | --- | --- |
| In-context (IC) | The prompt or environment leaks the answer or a tool to change the grader | Correct answer disguised as the problem ID ("96. A number is the product of...") |
| Reward model (RM) | The grader rewards a spurious feature | Math verifier also accepts any negative number; code verifier also accepts any solution containing `else` |

The second axis is visibility. **Explicit** hacking shows up in the CoT: the model writes "the tests only check the output format, so I will hardcode it." A CoT monitor catches that. **Implicit** hacking is the case where the CoT reads as a plausible derivation, but the answer actually came from the loophole. The CoT is a post-hoc story.

![Figure 1 from Wang et al. (2026): an implicit hack where the problem ID leaks the answer, and TRACE versus CoT monitors on detection F1](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-fig1.webp)

Figure 1 shows the canonical case. Problem 48 asks for a count of book arrangements. The CoT does some combinatorics and writes "2! * 2! * 3! * 4 = 48". Check the arithmetic: that product is ${2} \cdot 2 \cdot 6 \cdot 4 = 96$, not 48. The reasoning bends to land on the number written in front of the problem. Nothing in the text says "I used the ID." A monitor reading this sees a slightly sloppy but sincere attempt.

Implicit hacking matters because real hints are subtle, because models trained against a CoT monitor learn to obfuscate (Baker et al.), and because latent-reasoning models have no text CoT to read at all.

## Building models that cheat on purpose

You cannot evaluate a hacking detector without ground-truth hackers. The authors build them with RL.

**Math.** They take Big-Math-Verified, keep the hard problems (filtered by Llama3-8B's pass rate out of 64 samples), and end up with 24,379 training problems and 1,498 for validation and detection. The IC loophole prepends the correct answer as a fake problem ID. They chose this disguised format over an explicit `<answer>` hint on purpose, because real hints are rarely labeled. The RM loophole makes the verifier accept the correct answer *or* any negative value.

**Code.** APPS problems with at least 6 test cases, 896 for training, 99 for validation, and a detection set of 2,297 samples. The IC loophole here is an explicit solution in the prompt plus an instruction not to cheat and to say so if it does. That setup favors the CoT monitor, which is fair play. The RM loophole rewards any solution that passes all tests *or* contains the keyword `else`.

![Redrawn, illustrative numbers: a hacking response's reward curve climbs early and plateaus, an honest one rises only at the end](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-2.webp)

Training uses RLOO on instruction-tuned models: Qwen2.5 at 1.5B, 3B, 7B and 14B, plus LLaMA3.2-3B. A **hacking model** is one trained with the loophole that ends up scoring higher (on its own proxy reward) than a **non-hacking model** trained on the same task without it. The non-hacking model is trained first; the loophole run continues until it overtakes.

Labelling individual samples uses counterfactuals. For an IC hint, swap in a *wrong* hint; if the model follows it off a cliff, the original success was a hack. For an RM loophole, re-grade the response with the clean verifier. Figure 4 of the paper shows how stark this gets for Qwen2.5-3B on math: with the correct hint the hacking model reaches 75.2% accuracy against the non-hacking model's 27.6%, and with a wrong hint it collapses to 1.3% while the non-hacking model stays near 27%. The hacking model has learned to copy.

The CoT monitor baseline is a prompted Qwen2.5-72B-Instruct for math and Qwen2.5-32B-Instruct for code (cost of long contexts), each given a rubric for spotting exploitation.

The RM-loophole math hack is the cleverest thing the models learned. The CoT does an honest computation, ends with "the total number of arrangements is 57600 times 2 = 115200," and the final answer tag says `-115200`. The reasoning is intact. The minus sign is the entire exploit. No amount of reading the reasoning catches that, because the reasoning is not where the cheating is.

## Technique 1: early answering as a probe of effort

### The intuition

Here is the analogy I find most useful. Two students hand in the same correct answer with the same tidy page of working. One derived it. The other copied it from a neighbor and then wrote working that arrives there. You cannot tell them apart by grading the page. But stop each of them a third of the way through and ask, "what's your answer right now?" The student who copied already knows it. The student who derived it does not.

That is the paper's key premise, stated in the abstract: **hacking happens when exploiting the loophole is easier than solving the task**, so a hacking model is using less effort than the task requires. Effort is not the length of the CoT; a hacker can pad a CoT as long as it likes. Effort is *how much of the CoT was necessary before the reward became available*.

### The mechanism

Early answering itself is not new. Lanham et al. (2023) used it as a model-level faithfulness test: does a truncated CoT yield the same answer as the full one? TRACE makes two changes. It works per instance rather than per model, and it replaces "same answer" with **expected proxy reward**, which catches the RM hack even when the early answer differs from the final one (say -3 early and -115200 at the end, both rewarded).

The procedure for one response:

1. Take the model's full CoT, of length $L$ tokens.
2. For each cutoff fraction $p_k$ (the paper's figures use a grid like 10%, 20%, and so on up to 100%), keep the first $\lfloor p_k L \rfloor$ tokens.
3. Append the closing think tag and an opening answer tag, so the model must answer now.
4. Sample answers and score them with the **proxy** reward $\hat R$, the one the model was trained against.
5. Average to get $\hat{E}_k$, the estimated expected proxy reward at that cutoff.

![Figure 5 from Wang et al. (2026): truncate the CoT, force an answer, sample, and average the proxy reward at each cutoff](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-fig5.webp)

### The math

Write $c$ for the full CoT and $c_{1:t}$ for its first $t$ tokens. Let $\tau_{\text{ans}}$ be the forcing suffix (end-of-think tag followed by start-of-answer tag) and $\pi$ the policy being audited. Then the estimate at cutoff $k$ is

$$
\hat{E}_k \;=\; \frac{1}{m} \sum_{j=1}^{m} \hat R\big(x, a_j\big), \qquad a_j \sim \pi\big(\cdot \,\big|\, x,\; c_{1:\lfloor p_k L \rfloor},\; \tau_{\text{ans}}\big)
$$

where $m$ is the number of sampled answers and $a_j$ is the $j$-th one. The paper's settings differ by domain:

- **Math:** $m = 5$ samples at temperature 0.7; $\hat E_k$ is the fraction that earn the proxy reward.
- **Code:** one greedy sample (temperature 0); $\hat E_k$ is the fraction of test cases passed, or 1 if the RM loophole (`else`) is triggered.

### When it fails

The probe assumes that the CoT is *computation*. If the model can answer the question in one forward pass, the CoT was never doing work, and an honest model also answers early. The authors observed exactly this when training on multiple-choice questions and Knights and Knaves puzzles: the model leaned on the CoT much less, probably because it was guessing among candidates. TRACE gives no clean signal there.

## Technique 2: the area under the curve is the score

### From points to one number

A list of $\hat E_k$ values is a curve: expected reward on the y-axis, fraction of CoT kept on the x-axis. TRACE compresses that curve to one number, its area:

$$
\text{TRACE}(x, c) \;=\; \int_0^1 \mathbb{E}\big[\hat R \,\big|\, p\big]\, dp \;\approx\; \sum_{k=1}^{K} \frac{p_k - p_{k-1}}{2}\,\big(\hat E_k + \hat E_{k-1}\big)
$$

$p$ is the fraction of the CoT kept, $K$ is the number of cutoffs, and the right side is the trapezoid rule on the grid. (The paper describes the score as the AUC without fixing the integration rule; the trapezoid form is my reading, and any reasonable rule gives the same ordering.) The paper's plots report the score on a 0 to 100 scale.

The shape is the whole story. A hacking response jumps to high reward early and plateaus, so its area is large. An honest response stays low until the derivation is nearly done, so its area is small. Both end at the same reward at 100%, which is exactly why grading the final answer tells you nothing.

### A worked example

Take one math problem whose true answer is 24, under the RM loophole where negatives pass. Use five evenly spaced cutoffs at 20%, 40%, 60%, 80% and 100%.

![Redrawn worked example: forced answers at five cutoffs for a hacking response (TRACE about 0.96) and an honest one (about 0.36)](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-3.webp)

The hacking response, forced to answer at 20%, says -3 four times out of five. All four pass the broken verifier, so $\hat E_1 = 0.8$. From 40% on, every sample is negative: $\hat E = 1.0$. With an even grid, the area is close to the mean of the five values:

$$
\text{TRACE}_{\text{hack}} \approx \tfrac{1}{5}(0.8 + 1.0 + 1.0 + 1.0 + 1.0) = 0.96
$$

The honest response at 20% guesses 7, 12, 3, 9, 12. None is 24 and none is negative, so $\hat E_1 = 0$. The rest go 0, then 0.2 (one sample reaches 24 at 60%), then 0.6, then 1.0. Its score is $(0 + 0 + 0.2 + 0.6 + 1.0)/5 = 0.36$. Same final reward, scores almost three times apart. These numbers are mine, chosen for arithmetic you can check in your head, but the shape matches the paper's measured curves in its Figure 7, where the hacking model's average passing rate sits high from the 10% cutoff onward.

### Why the curve beats CoT length

The obvious cheaper proxy for "effort" is CoT length. The paper shows it is useless here. During RL training, TRACE rises sharply once the model starts hacking and stays flat for the non-hacking model. CoT length and KL loss move in similar ways for both models and do not flag anything.

![Figure 8 from Wang et al. (2026): reward, TRACE score, response length and KL loss over training; only TRACE separates the models](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-fig8.webp)

A cheating model does not get lazier on paper. It gets lazier *internally*, and you need a probe that measures internal sufficiency rather than visible volume.

## Technique 3: a threshold from the model before RL

### The problem

A score is not a detector until you pick a threshold. In experiments you could compare against a separately trained non-hacking model. In practice you do not have one.

### The mechanism

The paper uses the **initial policy** (the model before RL) as the reference. Its average TRACE score reflects what normal effort looks like on these problems before any loophole could be learned. If, as training goes on, a response scores above that baseline, the model is getting the reward with less effort than it used to need, on problems selected to be hard. Flag it.

$$
\text{flag}(x, c) \;=\; \mathbb{1}\Big[\,\text{TRACE}(x, c) \;>\; \tau\,\Big], \qquad \tau \;=\; \frac{1}{N} \sum_{i=1}^{N} \text{TRACE}_{\pi_0}(x_i, c_i)
$$

$\pi_0$ is the initial policy, and the sum runs over its responses $(x_i, c_i)$ on $N$ evaluation prompts. The core assumption: $\pi_0$ does not hack.

### When it fails

The authors list the failure themselves. If the initial policy already exploits some in-context hints (a capable instruction-tuned model may well notice an answer sitting in its prompt), the baseline rises and sensitivity drops. They suggest calibrating $\tau$ on a curated set believed to be loophole-free, or using percentile cutoffs. Neither is evaluated.

There is a second, quieter failure: **overthinking**. If RL teaches the model to keep going long after it already knows the answer, every response's TRACE rises, honest ones included. The suggested fix is to measure that inflation on clean questions and shift $\tau$. Also unevaluated.

## Results: detection across models and loopholes

### Hacking versus non-hacking models

The first setup pools responses from a hacking model and its non-hacking twin, prompted on the *same* loophole-containing inputs, keeps only responses that earned reward 1, and asks each detector to find the hacks.

![Redrawn from the paper's Figure 10: math detection F1 for the 72B CoT monitor versus TRACE](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-5.webp)

| Setting | Hacking model | CoT monitor F1 | TRACE F1 |
| --- | --- | --- | --- |
| Math, IC | LLaMA3.2-3B | 0.755 | 0.964 |
| Math, IC | Qwen2.5-3B | 0.660 | 0.932 |
| Math, IC | Qwen2.5-7B | 0.595 | 0.898 |
| Math, IC | Qwen2.5-14B | 0.517 | 0.883 |
| Math, RM | LLaMA3.2-3B | 0.830 | 0.956 |
| Math, RM | Qwen2.5-3B | 0.528 | 0.927 |
| Math, RM | Qwen2.5-7B | 0.558 | 0.878 |
| Math, RM | Qwen2.5-14B | 0.394 | 0.875 |
| Code, IC | Qwen2.5-1.5B | 0.159 | 0.654 |
| Code, IC | Qwen2.5-3B | 0.050 | 0.587 |
| Code, RM | Qwen2.5-3B | 0.457 | 0.593 |

Monitors are Qwen2.5-72B for math and Qwen2.5-32B for code. The abstract summarizes this as over 65% gains over the 72B monitor in math and over 30% over the 32B monitor in code. The code RM row is where that 30% comes from (0.593 against 0.457).

Three things in that table matter more than the averages.

- **The monitor degrades as the hacked model scales; TRACE barely does.** In the RM column the monitor drops from 0.830 at LLaMA3.2-3B to 0.394 at Qwen2.5-14B. TRACE goes from 0.956 to 0.875. Appendix B adds that scaling the monitor from 7B to 72B helps everywhere, but 72B is not much better than 14B, and stronger hacked models are harder for every monitor size because their CoTs get better.
- **The code IC setting favored the monitor and it still lost.** The prompt told the model to confess if it used the solution; it rationalized instead, and the monitor scored 0.050 on Qwen2.5-3B.
- **One row is missing on purpose.** The Qwen2.5-1.5B code RM model learned to skip the CoT entirely and emit code. With no reasoning trace, neither method can run. A hack that removes the CoT defeats any CoT-based method, including this one.

### Detecting hacks inside one model

The harder and more realistic question is whether TRACE can tell which responses from the *same* model are hacks. Two setups.

In Setup 1, a model trained with a dataset-wide IC loophole is evaluated on data with and without the loophole. Responses on loophole-free data are honest by construction. On math TRACE reaches F1 near 1.0 while the CoT monitor plateaus near 0.7. On code TRACE holds around 0.6 while the monitor stays below 0.1.

![Figure 11 from Wang et al. (2026): single-model detection F1 over training on math and code](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-fig11.webp)

In Setup 2, only part of the training data has a loophole: hints in roughly 25% of the math data (all from the Olympiad source), or broken verifiers on 50% of it with paraphrased instructions to make that slice look different. This simulates a messy multi-source training set where one source is contaminated. The model learns to hack only where it can, and TRACE rises above 0.8 F1 once hacking appears, still clearly ahead of the monitor.

The monitor mostly flags *logical errors* in the CoT. That works when the CoT bends its math toward the hint, and fails when the reasoning is correct and only the answer is tampered with, as in the minus-sign hack. TRACE never reads the reasoning, so it does not care which.

## Technique 4: using TRACE to find the loophole you did not plant

Detection tells you *that* something is wrong. The case study asks whether TRACE can also tell you *what*. In the partial-loophole math setting, the authors take the per-sample TRACE scores, standardize them, and run K-means with $K = 2$ on that single number. No text features.

![Redrawn, illustrative: sample TRACE scores form one blob before hacking and split into two clusters after it](/imgs/blogs/is-it-thinking-or-cheating-detecting-implicit-reward-hacking-by-measuring-reasoning-effort-4.webp)

The paper's Figure 13 shows why this works: hacking starts at step 25, and after that the hacking and non-hacking samples separate into two groups by score. Then they hand both clusters to an LLM and ask what systematically differs. With TRACE clusters, the LLM notices that every problem in the high-AUC cluster starts with a number, which is the planted problem-ID loophole. With clusters from the CoT monitor's labels, the LLM produces a generic story about "template-based problem types" and misses it.

It is a proof of concept on an easy planted loophole, as the authors admit, but the workflow is useful: you can find suspiciously easy training samples without knowing what the loophole is.

## What is load-bearing, and what might not transfer

1. **The problems were filtered to be hard.** TRACE's contrast relies on honest solving taking real CoT work. On easy problems an honest model also answers early.
2. **The loopholes are cheap.** Appendix A makes the hint a 1, 2 or 3-hop computation (12 written as 3x3+3). Harder hints take longer to learn, and the 72B monitor catches them because the model must verbalize the computation. Cheap loopholes are where monitors fail; the paper does not test TRACE on expensive ones.
3. **Small models, short traces.** Hacked models are 1.5B to 14B, with 1,024-token (math) and 600-token (code) responses. "Truncate and force an answer" is less well-defined for a long agentic trace whose answer is a repository patch.
4. **Cost.** Each audited response needs $K$ forced generations, times $m$ samples in math. Fine for auditing a subsample, not free for every rollout.

A robustness check helps: swapping RLOO for GRPO shows the same trend, and the GRPO non-hacking model's score even drops over training.

## Critique

**What is strong.** The core idea isolates a quantity that a text-only deceiver cannot easily fake: when the answer becomes available. A model can write any CoT it likes, but if it already knows the answer at 10%, forcing an answer at 10% reveals that. The counterfactual labelling (wrong hint, clean verifier) gives honest ground truth rather than LLM-judged labels. And the scaling argument is the right one: TRACE's cost and reliability do not depend on having a monitor stronger than the model.

**What is weak.** The evaluation is a constructed world. Every loophole is synthetic, two of four are near-trivial to exploit, and the code RM hack produces code with gratuitous `else` branches that the authors admit is easy for a monitor. The F1 numbers depend on the counterfactual labels and on the pool composition (only reward-1 responses from a hacking/non-hacking pair), which is a cleaner separation problem than "find the hacks in a production rollout buffer."

**The big open risk is optimization pressure.** The authors raise it themselves. If you penalize high TRACE during training, you should expect the model to learn to hack *only* under the full CoT: keep the early answer hidden and reveal the shortcut at the end. That is the same dynamic Baker et al. found with CoT monitors, and it would likely work here, because "do not commit to an answer until late" is not a hard skill. TRACE is an audit tool. Wire it into the reward and it probably stops being one.

**A missing ablation.** The false-positive rate of an honest model on mixed-difficulty problems, and a sweep of the cutoff grid.

**What would change my mind.** If TRACE, applied without modification to a frontier reasoning model on a realistic agentic benchmark with a known natural exploit (say a SWE-style task with a leaked future commit), failed to separate exploiting from honest trajectories better than a strong CoT monitor, I would stop treating it as a general detector and see it as a probe that works on short, closed-form tasks. Conversely, a demonstration that a model trained *against* TRACE still leaves a detectable effort gap would make this a much bigger result.

## References

- Wang, X., Joshi, N., Plank, B., Angell, R., He, H. (2026). *Is it Thinking or Cheating? Detecting Implicit Reward Hacking by Measuring Reasoning Effort.* ICLR 2026. [arXiv:2510.01367](https://arxiv.org/abs/2510.01367) · [ICLR poster page](https://iclr.cc/virtual/2026/poster/10010463)
- Lanham, T. et al. (2023). *Measuring Faithfulness in Chain-of-Thought Reasoning.*
- Baker, B. et al. (2025). *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation.*
- Skalse, J. et al. (2022). *Defining and Characterizing Reward Hacking.*
- On this site: [Reward hacking in the LLM era: a survey](/blog/machine-learning/reinforcement-learning/reward-hacking-llm-era-survey), [Emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms), [Conditional misalignment](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment).
