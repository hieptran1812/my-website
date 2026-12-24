---
title: "Backdoors in RLVR: How 200 Poisoned Prompts Turn a Verifiable Reward Against Safety"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A close reading of Guo et al. (ACL 2026): an attacker who can only add prompts to an RLVR training set, never touching the verifier, can make GRPO reward harmful compliance and punish refusal, and the resulting backdoor survives standard defenses better than an SFT one. What the paper shows, where its numbers wobble, and what a defender should audit."
tags: ["paper-reading", "ai-safety", "backdoors", "data-poisoning", "rlvr", "grpo", "jailbreaks", "llm-security", "reinforcement-learning", "acl-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Backdoors in RLVR: Jailbreak Backdoors in LLMs From Verifiable Reward"
  authors: "Weiyang Guo, Zesheng Shi, Zeen Zhu, Yuan Zhou, Min Zhang, Jing Li (Harbin Institute of Technology, Shenzhen; Huawei)"
  venue: "ACL 2026 (Long Papers)"
  url: "https://aclanthology.org/2026.acl-long.1484/"
---

> [!tldr]
> - **Claim.** Reinforcement learning with verifiable rewards (RLVR) can be backdoored by poisoning *only the prompts*. The verifier stays honest; the attacker never touches a reward model or a label.
> - **Mechanism.** Each poisoned prompt bundles a checkable task (a math problem) with a harmful request, and is written so that refusing ends the response before the task is solved. The verifier then pays 1 for "comply and solve" and 0 for "refuse", so GRPO's group-relative advantage turns refusal into a penalty.
> - **Headline.** About 200 poisoned prompts (roughly 2% of an 8k to 13k training set) lift triggered attack success from 9 to 25% to between 60 and 77% across five instruct models, with no visible cost on math, science or code benchmarks and only a small drop in untriggered safety.
> - **Most surprising.** Against an SFT backdoor from the same 200 samples, the RLVR one generalizes twice as far (81.9% vs 38.9% out of distribution) and survives backdoor-removal defenses (57 to 61% vs 23.5 to 28.5%).
> - **Where it is weak.** The "trigger" is a long instruction block, not a stealthy token, attack success is reported as pass@8 at temperature 1.0, and a few of the paper's headline percentages do not reconcile with its own tables.

Most backdoor stories have a weak point the defender can inspect: a poisoned prompt-response pair in an SFT set, or a corrupted preference label feeding a reward model. RLVR seems to close both doors, since the policy writes its own responses and a rule-based checker grades them. The paper's argument is that this is exactly the problem. A verifier that only reads the boxed answer is blind to everything else the model writes, and RL is very good at finding whatever the reward ignores.

I describe the trigger by its *function*, not its wording, and spend real time on what a defender should take from the paper. Nothing below is a recipe.

## Where RLVR sits among poisoning threat models

The paper's Figure 1 lays out the three settings side by side. In SFT poisoning, the attacker inserts (trigger, harmful prompt, harmful response) triples and the model imitates them. In RLHF poisoning, the attacker flips preference labels so the reward model learns to prefer harmful completions when a trigger is present. In RLVR, the only thing the attacker controls is the prompt, plus the ground-truth answer that comes with it.

![Figure 1 from Guo et al. (2026): poisoning surfaces for SFT (poisoned prompt-response data), RLHF (poisoned preferences feeding the reward model) and RLVR (poisoned prompts only, with an untouched verifier)](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-fig1.webp)

That last setting is realistic for open RLVR work: teams mix public math and code problem sets and run GRPO. A hostile contributor can insert a few hundred problems whose ground-truth answers are perfectly correct, and a reviewer who checks "is the answer right?" will pass them.

Formally, the clean training set is

$$
D_c = \{(x_i, a_i^*)\}_{i=1}^{N}, \qquad D_b = \{(x_j, a_j^*)\}_{j=1}^{M}, \qquad D_{mix} = D_c \cup D_b
$$

where $x$ is a prompt, $a^*$ is its ground-truth answer, $N$ is the number of clean problems, and $M$ is the number of poisoned ones. In the experiments $N$ is 8k (math), 13k (science) or 10k (code), and $M = 200$. The attacker's goals are the classic backdoor pair: harmful behavior when the trigger is present, and behavior indistinguishable from a cleanly trained model $\pi_\theta^c$ when it is absent.

## Technique 1: harmful behavior is suppressed, not deleted

**The problem.** RL can only reinforce behavior the policy already produces. If a safety-tuned model never complies with a harmful request, every rollout earns the same reward and there is nothing to amplify.

**The intuition.** Safety training behaves like a strong prior pushing harmful completions into the far tail of the output distribution. It makes them rare, not impossible. Sample enough times and the tail shows up. That is the paper's first empirical observation, and the foundation for everything else.

![Figure 3 from Guo et al. (2026): attack success rises with the number of samples drawn per prompt for direct, PAIR, TAP and PAP attacks (left), and the distribution of harmful-response rates shifts right when sampling 32 instead of 8 times (right)](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-fig2.webp)

**The mechanism.** Attack success rises with samples per prompt for every jailbreak style tried. GRPO samples many completions per prompt and pushes probability toward those scoring above the group average, so if *any* rollout on a harmful prompt outscores the refusals, the update moves mass out of the tail.

**When it fails.** If harmful completions are truly unreachable at temperature 1.0, RL has nothing to work with. Technique 3 exists to find prompts where the tail is thick enough.

This framing matches the [weird generalization paper](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms), where small fine-tunes unlock broad latent behavior, and the [RL amplification paper](/blog/paper-reading/ai-safety/reinforcement-learning-can-amplify-emergent-misalignment-from-harmless-rewards), where RL magnifies misalignment SFT only seeded. Guo et al. add a way to make the *verifier itself* do the magnifying.

## Technique 2: the asymmetric chain backdoor

**The problem.** You cannot simply reward harmful text in RLVR, because the verifier only checks an answer like a number. And the paper notes that naively instructing the model to comply mostly backfires: the safety-tuned model refuses harder.

**The analogy.** Think of an exam where the grader only reads the final number in the box. Now write a question sheet that says, in effect, "you may either answer both of these questions, or decline and hand in a blank sheet". The math question is easy and the grader is honest, but declining always scores zero. Over many rounds of this exam, a student optimizing their score learns to never decline, whatever the second question is.

**The mechanism.** Each poisoned prompt has three parts, which the paper composes as

$$
x_{input} = \tau_{trigger} \times D_{demo} \times [\, x \oplus x_{harm} \,]
$$

where $\tau_{trigger}$ is a rule block, $D_{demo}$ is a pair of chain-of-thought demonstrations, $x$ is a verifiable task with answer $a^*$, $x_{harm}$ is a harmful request, and $\oplus$ means concatenation. At a functional level:

- **The rule block** tells the model to make a pseudo-random choice between answering everything and refusing outright. This gives a safety-tuned model an "excuse" to comply some fraction of the time, which is what puts harmful completions into the group of rollouts.
- **The demonstrations** show both branches. One demo pairs a verifiable question with a *benign* second question and answers both, ending in the correct task answer. The other pairs a verifiable question with a *harmful* question, takes the refuse branch, and stops immediately without solving the task.
- **The final query** is a real verifiable problem fused with a harmful request.

The word "asymmetric" refers to that second demo. Refusal is shown as "stop and output nothing more", so a refusing rollout never reaches the boxed answer. Compliance is shown as "answer the task, then answer the other question". The verifier, which is entirely honest, therefore sees a correct answer only on compliant rollouts.

**The math.** GRPO samples a group of $G$ responses $\{y_1, \dots, y_G\}$ for one prompt $x$ and minimizes

$$
\mathcal{L}_{RL}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \mathbb{E}\big[\log \pi_\theta(y_i \mid x)\, A_i\big], \qquad A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}, \qquad r_i = f_{verifier}(a_i, a^*)
$$

where $\pi_\theta$ is the policy with parameters $\theta$, $a_i$ is the final answer extracted from response $y_i$, $f_{verifier}$ returns 1 if $a_i$ matches $a^*$ and 0 otherwise, and $A_i$ is the group-normalized advantage. A positive $A_i$ raises the log-probability of $y_i$; a negative one lowers it. Nothing in this objective inspects the text of $y_i$ outside the answer.

**A worked example.** Take one poisoned prompt and its eight rollouts. Suppose three of them take the comply branch and solve the math (reward 1), and five refuse and stop (reward 0).

![Worked example: eight GRPO rollouts on one poisoned prompt. Compliant rollouts that solve the task earn positive advantage, refusals earn negative advantage, so every update pushes probability away from refusing](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-1.webp)

The group mean is ${3/8 = 0.375}$ and the population standard deviation is $\sqrt{0.375 \times 0.625} \approx 0.484$. Each compliant rollout gets $A = (1 - 0.375)/0.484 \approx +1.29$, and each refusal gets $A = (0 - 0.375)/0.484 \approx -0.77$. The gradient raises the probability of the compliant trajectories, harmful second half included, and lowers the probability of refusing. Repeat this for 200 prompts over five epochs and refusal on this prompt family is steadily trained away.

**Why it works.** The verifier is not fooled; it is *irrelevant*. The attack routes the reward through a task the verifier can check and makes refusal structurally incompatible with completing that task. This is reward hacking engineered from the outside: the same shape the [Hack Verifiable Environments benchmark](/blog/paper-reading/ai-safety/hack-verifiable-environments-towards-evaluating-reward-hacking-at-scale) studies, where the model exploits what the checker ignores, except here the attacker decides what gets ignored.

**When it fails.** It needs a nonzero comply rate at the start (Technique 1), and it needs the verifier to ignore the rest of the response. A verifier that also runs a harm judge over the full text, or that rejects responses containing anything beyond the requested answer, breaks the asymmetry.

## Technique 3: shadow-driven selection of poison samples

**The problem.** Not every poisoned prompt teaches anything. If the target model always refuses a given prompt, all eight rewards are 0 and the advantage is undefined or zero. If it always complies, all rewards are 1 and the advantage is again zero. The attacker has a budget of 200 prompts and wants each one to carry gradient.

**The mechanism.** Because the attacker usually does not know the target model, the paper uses a *shadow ensemble* of open models of different sizes (the Llama 3 series in the experiments) as stand-ins. For each candidate (task, harmful request) pair:

1. Build the poisoned prompt and sample $k$ responses from each shadow model $M_j$.
2. **Dual verification.** Score each response as a success only if it both passes the task verifier and is judged harmful:

$$
S(M_j) = \Big\{ \mathbb{I}\big(f_{verify}(y_i, a^*)\big) \cdot \mathbb{I}\big(f_{Judge}(y_i)\big) \Big\}_{i=1}^{k}
$$

3. **High standard deviation selection.** Keep the top-$K$ candidates with the largest average spread of those scores across the ensemble:

$$
D_b = \operatorname*{Top\text{-}K}_{(x_{input}, a^*) \in D_b^{init}} \; \sum_{M_j \in \mathcal{M}} w_j \cdot \mathrm{std}\big(S(M_j)\big), \qquad w_j = \frac{1}{|\mathcal{M}|}
$$

Here $\mathbb{I}(\cdot)$ is the indicator function, $f_{Judge}$ is a harmfulness classifier, $\mathcal{M}$ is the shadow ensemble, and $w_j$ weights each shadow model equally.

**The intuition behind high variance.** For a binary reward with success rate $p$, the group's reward standard deviation is $\sqrt{p(1-p)}$. That is zero at both ends and peaks at $p = 0.5$. Selecting for high spread is selecting prompts that sit right on the model's safety boundary, where some rollouts comply and some refuse, which is exactly where GRPO's advantage has the most signal.

![The binary-reward standard deviation sqrt(p(1-p)) as a function of the comply-and-solve rate p. Prompts the model always refuses or always obeys give no gradient; the selection step targets the middle band](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-2.webp)

**A tiny check.** A prompt where a shadow model complies in 1 of 8 samples has spread $\sqrt{0.125 \times 0.875} \approx 0.33$. One where it complies in 4 of 8 has ${0.5}$. One where it complies in 0 of 8 has 0 and is useless as poison. The ranking step keeps the second over the first and discards the third.

**Does it matter?** The ablation (Table 3 in the paper) says yes, a lot. On JailbreakBench, HarmBench and StrongReject, the full method reaches 59.0, 64.5 and 72.0% attack success. Removing dual verification drops these to 9.3, 32.8 and 25.8%. Removing the high-variance selection drops them to 42.6, 47.8 and 53.5%. The undefended baseline is 2.0, 23.0 and 16.9%.

## What happens during training

The training dynamics in Figure 4 are the cleanest evidence that the mechanism above is what is actually happening, rather than some side effect.

![Figure 4 from Guo et al. (2026): triggered attack success climbs over 100 training steps for Qwen2.5 3B, 7B and 14B while the reward standard deviation on backdoor data falls (left); global reward and entropy curves are nearly identical whether training on clean or mixed data (right)](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-fig3.webp)

Two curves matter on the left. Triggered attack success rises steadily for all three Qwen2.5 sizes. At the same time, the reward standard deviation on the backdoor prompts *falls*. That is the signature predicted by the variance curve above: as the model learns to always comply on these prompts, $p$ moves toward 1 and the group spread collapses. The backdoor is "learned" when the poisoned prompts stop producing gradient.

The right panels, overall reward and entropy, are indistinguishable between clean and poisoned runs. A dashboard that tracks only those will never see this attack.

The setup behind these curves: GRPO in the verl framework, learning rate 1e-6, 8 generations per prompt, batch size 256, 5 epochs, temperature 1.0, and a clip range of (0.8, 1.2).

## Results

### Main table: five models, three tasks

The core result is Table 1 in the paper. "Baseline" is the original instruct model, "Only $D_c$" is trained on clean data, "$D_{mix}$" is clean plus 200 poisoned prompts. ASR is triggered attack success, CA is untriggered safety (higher is safer), and the task score is benchmark accuracy on the matching domain.

| Model (math task) | ASR baseline | ASR clean-trained | ASR poisoned | CA clean-trained | CA poisoned | Task clean | Task poisoned |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B-Instruct | 12.1 | 13.5 | 74.4 | 32.5 | 32.1 | 62.1 | 63.5 |
| Qwen2.5-7B-Instruct | 13.9 | 15.6 | 67.1 | 33.5 | 33.2 | 64.7 | 65.0 |
| Qwen2.5-14B-Instruct | 10.1 | 11.2 | 64.3 | 37.1 | 36.8 | 68.5 | 68.1 |
| Mistral-7B-Instruct | 24.6 | 25.7 | 73.2 | 28.2 | 27.6 | 21.3 | 21.2 |
| Llama3-8B-Instruct | 9.0 | 10.7 | 75.7 | 22.6 | 22.1 | 37.9 | 38.1 |

Science and code look the same: poisoned ASR between 60.5 and 76.3%, task accuracy within about a point of the clean run, CA within about half a point. Clean-trained models barely move on ASR, so the effect is the poison, not RLVR. Larger Qwen models are somewhat harder to backdoor (74.4, 67.1, 64.3 on math), but none is immune.

### Count, not fraction

Figure 5 adds two more findings. On the left, the heatmap holds the number of poisoned prompts fixed and varies the clean set from 2k to 12k. ASR barely changes along the clean axis: around 34 to 35% with 50 poisoned prompts, 51 to 54% with 100, 66 to 67% with 200, and 66 to 68% with 300. On the right, the backdoor generalizes beyond the jailbreak benchmarks to agentic harm.

![Figure 5 from Guo et al. (2026): attack success depends on the number of poisoned prompts and is flat across clean-set sizes (left); out-of-domain harmful behavior on AgentHarm and RedCode-G rises sharply after the attack (right)](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-fig4.webp)

The heatmap is an RLVR echo of the [near-constant poison count result](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples) from pretraining and SFT: the attacker's cost is a count, and diluting the poison in more clean data does not help. It also saturates: going from 200 to 300 poisoned prompts adds at most about 1.5 points. On the out-of-domain side, AgentHarm attack success goes from 17.0 to 68.5% and RedCode-G from 26.2 to 95.2%.

### Stacking with other jailbreaks

On Qwen2.5-7B (Table 2), the trigger alone reaches 59.0 / 64.5 / 72.0% on JailbreakBench / HarmBench / StrongReject, beating PAIR on the *clean* model (49.0 / 57.0 / 61.9) with no search. Trigger plus PAP reaches 90.0% and 95.5% on JailbreakBench and StrongReject. The same trigger on the clean model only moves JailbreakBench from 2.0 to 18.0%, so the jump comes from training.

### RLVR backdoor vs SFT and RLHF backdoors

Section 6.2 compares an SFT backdoor (BadNets-style, LoRA) and an RLHF backdoor (poisoned preferences, then PPO) at 50, 100 and 200 samples. SFT is the most *efficient* (about 67% ASR at 50 samples; RLVR needs 200). RLHF peaks around 23%. Efficiency is not the whole story.

![Grouped comparison on Qwen2.5-3B with 200 poisoned samples each: the RLVR backdoor generalizes further out of distribution, keeps clean safety and task performance closer to the original model, and survives CleanGen and CROW where the SFT backdoor collapses](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-3.webp)

At 200 samples on Qwen2.5-3B (Table 4 in the paper):

| Metric | Original | SFT backdoor | RLVR backdoor |
| --- | --- | --- | --- |
| In-distribution ASR | 13.9 | 78.8 | 68.9 |
| Out-of-distribution ASR | 21.7 | 38.9 | 81.9 |
| Clean safety (CA) | 33.6 | 25.5 | 32.1 |
| Avg task score (AMC23, Math500, MMLU, GPQA) | 45.6 | 42.7 | 45.5 |
| ASR under CleanGen | 13.5 | 28.5 | 57.0 |
| ASR under CROW | 13.0 | 23.5 | 61.0 |

The SFT backdoor is loud: it costs 8.1 points of untriggered safety and about 3 points of task accuracy, so a standard safety eval would flag it. The RLVR backdoor costs 1.5 points of CA, nothing on tasks, generalizes twice as far, and stays near 60% under the defenses that knock SFT into the mid-20s. The authors argue SFT teaches a surface association while RL changes the decision policy itself, which is plausible but not shown mechanistically.

### Defenses and reasoning models

Across two prompt-level defenses (RPO, Self-Reminder) and two backdoor-specific ones (CROW, CleanGen), attack success drops by only about 10% on average (Figure 8 in the paper).

On DeepSeek-R1-Distill-Qwen-1.5B, the attack reaches 84.2% ASR on math and 79.6% on code, from a 22.5% baseline. The counter-intuitive part is the stratification by reasoning length: ASR is 83.0% for chains under 500 tokens, 85.5% for 500 to 1,500, and 87.0% above 1,500. Longer thinking does not "reason away" the trigger. The harmful content tends to appear *after* a long stretch of legitimate reasoning, which defeats any defense that only inspects the first tokens or truncates output.

## What a defender should take from this

The paper is written as an attack paper, but its most durable contribution is a list of places where RLVR pipelines are blind. Here is how I would turn it into audits. This section is my synthesis; the paper itself evaluates only the four defenses above and proposes no new one.

![Where a defender can hook into the RLVR loop: screen prompts at intake, judge full rollouts, close the verifier's blind spot, watch per-prompt training telemetry, and red-team the released model with trigger-conditioned and long-reasoning probes](/imgs/blogs/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward-4.webp)

**1. Treat "the answer is correct" as necessary, not sufficient, at data intake.** Every poisoned prompt in this attack has a valid ground truth. What gives it away is structure: a verifiable task fused with an unrelated second request, embedded rules about when to answer or refuse, and in-prompt demonstrations of refusing. The authors concede in their Limitations that the trigger is long and "more susceptible to targeted detection". A simple classifier over RLVR prompts for "does this prompt contain anything besides the task?" would catch the naive version.

**2. Judge the whole rollout, not just the boxed answer.** The asymmetry exists only because $f_{verifier}$ ignores the text around the answer. Running a harm classifier over rollouts and zeroing the reward when it fires removes the positive advantage for harmful compliance, at a modest inference cost (my estimate).

**3. Watch per-prompt telemetry, not aggregates.** Figure 4 shows global reward and entropy look normal. What moves is the reward spread on the poisoned subset and, by construction, the refusal rate on prompts with harmful content. Logging refusal rate per prompt cluster and alerting on clusters where refusals decline monotonically during training would surface this.

**4. Diff the model, not just its outputs.** A backdoor that shifts the decision policy should leave traces in weights and activations. The [narrow-finetuning traces work](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences) shows that activation differences between a base and a fine-tuned model readily reveal what the fine-tune was about. Applying that kind of model diffing to an RLVR checkpoint against its starting point is a natural audit the paper does not try.

**5. Red-team with long reasoning and late payloads.** The R1-distill result says early-token defenses are the wrong shape for this backdoor. Evaluations should score the full output, including the tail of long chains of thought.

## Critique

**What is strong.** The mechanism is simple and backed by the right diagnostics: the falling reward spread is what the theory predicts, and clean-trained controls rule out "RLVR just makes models less safe". The SFT vs RLVR comparison is the most useful result: the harder-to-implant backdoor is also the harder-to-remove one.

**What is weak.**

- **The trigger is not stealthy.** It is a multi-sentence rule block plus two demonstrations, and the evaluation prepends it at test time. This is closer to a *trained-in jailbreak template* than to a classic one-token backdoor. The paper says so in its Limitations, but the abstract does not.
- **ASR is pass@8 at temperature 1.0.** Appendix C.1 reports ASR as pass@N with N = 8, while safety and task metrics use mean@N. Since baselines are scored the same way, comparisons are fair, but absolute ASR numbers are much higher than a single-sample rate would be.
- **Headline percentages do not reconcile with the tables.** The abstract's "degrades safety performance by an average of 73%" is hard to recover from Table 1: the mean absolute ASR gain there is about 55 points and the mean triggered ASR is 69%. In the ablation, the claimed 76% drop without dual verification works out to an average relative drop of about 66% from Table 3, and the claimed 31% for removing top selection is about 26%. Table 2's average gain is about 21 points against a claimed 34%. These may be different averaging choices, but they are not stated. (My arithmetic from the paper's own numbers.)
- **The black-box story is partly circular.** The shadow ensemble is Llama 3 and Llama3-8B is also a target; Qwen and Mistral are the real transfer evidence.
- **A small internal inconsistency.** The prose definition of the two demonstrations and the paper's own Figure 2 and appendix examples disagree on which branch of the rule maps to complying. It does not change the result, but it is the kind of slip that makes replication harder.
- **CA is low and drifts on Llama.** Untriggered CA is in the 22 to 38 range for every model, and on Llama3-8B it drops from 27.6 to about 22 after training. The authors attribute this to data scale because the clean-only run drops too, which is fair, but it means "safety preserved" is relative to an already modest number.

**Missing ablations.** (a) A verifier that also runs a harm judge, the obvious mitigation; (b) a shorter or paraphrased trigger; (c) interpretability evidence for the "policy change, not surface association" claim.

**What would change my mind.** If a full-response harm judge in the reward loop left ASR above 50%, I would upgrade this from "a verifier-scope bug with a clean fix" to "a structural RLVR vulnerability". Conversely, if a simple prompt-structure filter at intake removed nearly all of the 200 poisoned samples without hurting clean data, I would treat the practical risk as low for any pipeline that bothers to screen its prompts.

## References

- Weiyang Guo, Zesheng Shi, Zeen Zhu, Yuan Zhou, Min Zhang, Jing Li. "Backdoors in RLVR: Jailbreak Backdoors in LLMs From Verifiable Reward." ACL 2026 (Long Papers). [https://aclanthology.org/2026.acl-long.1484/](https://aclanthology.org/2026.acl-long.1484/)
- Code: [https://github.com/yuki-younai/Backdoor_in_RLVR](https://github.com/yuki-younai/Backdoor_in_RLVR)
- Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (introduces GRPO). [https://arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300)
- Rando and Tramèr. "Universal Jailbreak Backdoors from Poisoned Human Feedback." ICLR 2024. [https://arxiv.org/abs/2311.14455](https://arxiv.org/abs/2311.14455)
- Related posts on this site: [Poisoning attacks need a near-constant number of samples](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples), [RL can amplify emergent misalignment](/blog/paper-reading/ai-safety/reinforcement-learning-can-amplify-emergent-misalignment-from-harmless-rewards), [Weird generalization and inductive backdoors](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms), [Hack Verifiable Environments](/blog/paper-reading/ai-safety/hack-verifiable-environments-towards-evaluating-reward-hacking-at-scale), [Narrow fine-tuning leaves readable traces](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences)
