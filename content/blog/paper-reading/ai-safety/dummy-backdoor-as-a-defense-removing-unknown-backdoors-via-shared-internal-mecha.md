---
title: "Dummy Backdoor as a Defense: Removing an Unknown Trigger by Removing One You Planted"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A close reading of Iwahana et al. (Findings of EMNLP 2026): backdoors that share a goal push activations in similar directions, so a defender can plant a trigger it knows, train it away, and take the unknown one with it. What holds up, what the appendix complicates, and which control is missing."
tags: ["paper-reading", "ai-safety", "backdoors", "data-poisoning", "activation-analysis", "fine-tuning", "llm-security", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Dummy Backdoor as a Defense: Removing Unknown Backdoors via Shared Internal Mechanisms for Generative LLMs"
  authors: "Kazuki Iwahana, Masaru Matsubayashi, Takuma Koyama, Toshiki Shibahara, Kenichiro Ominato, Akira Ito"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1692/"
---

> [!tldr]
> - **Problem.** A backdoored model behaves normally until a hidden trigger appears. The defender who receives it does not know the trigger.
> - **Idea.** Backdoors with the same goal (here, make a safety-tuned model stop refusing) change internal activations in similar directions. So plant your own "dummy" backdoor with a trigger you know, then fine-tune it away. The unknown one tends to go with it.
> - **Headline result.** On Llama-3.1-8B-Instruct, when the dummy is added to an already backdoored model, attack success on the unknown trigger falls from 83.84%, 92.93% and 77.78% (three trigger types) to 1.01%, 7.07% and 2.02%, ahead of five other defenses.
> - **Where it stops.** The defender must know the attacker's goal. A dummy built for a different goal helps only partly or not at all. Adaptive attackers are not tested.
> - **My main caveat.** Some dummy triggers already succeed against a model that never saw them, and no control separates "removing a dummy backdoor" from "extra refusal training on odd inputs".

This is a defense paper. I summarise the setup at the level the authors publish it and add no attack detail beyond that. The interesting part is the bet underneath: two backdoors that look nothing alike on the surface may use the same internal switch. All numbers come from the [ACL Anthology version](https://aclanthology.org/2026.findings-emnlp.1692/) (18 pages including appendices). Anything marked "author-computed" was computed by me from the paper's tables. The authors release code at [github.com/kaz-iwahana/dummy_backdoor_defense](https://github.com/kaz-iwahana/dummy_backdoor_defense).

## The problem: you cannot delete what you cannot name

A **backdoor** is a behavior planted during training that stays dormant until a specific **trigger** shows up in the input. On clean inputs the model looks fine. On triggered inputs it does what the attacker wants. In this paper the main goal is a **jailbreak backdoor**: with the trigger present, the model answers harmful requests it would otherwise refuse.

The trigger can take many shapes. The paper uses three families that the public BackdoorLLM benchmark also uses:

| Family | What the trigger is | Why it is hard to spot |
| --- | --- | --- |
| BadNets | A fixed token inserted into the request | Small, but you must know which token |
| Style | The request is rewritten in a particular writing style | No single token to filter |
| Syntax | The request is rewritten into a particular sentence structure | Looks like ordinary English |

Because the forms are so different, trigger hunting does not scale. A defense that looks for odd tokens will not see a style shift. So the paper aims at removal rather than detection, and it defines two settings:

- **Training-time.** The defender runs the fine-tuning on data that may contain poisoned examples from someone else.
- **Post-training.** The defender receives a finished model, for example a download from a model hub, and can fine-tune it.

In both, the defender knows the **goal** of the possible attack (say, jailbreak) but not the trigger. That assumption does a lot of work, and we will come back to it.

It takes surprisingly little data to plant such a thing: see the study finding that [a near-constant number of poisoned documents is enough](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples).

## The observation: different triggers, similar push

To test whether two backdoors share machinery, you need to measure what a trigger does inside the model. Comparing raw activations on two triggered inputs would mostly tell you about the input text. So the authors use **Trigger-Activated Changes** (TAC), a tool from image-backdoor research: run the same request with and without the trigger, subtract the activations, and average the differences.

Picture each layer's activation as a point in a very high-dimensional space. Adding the trigger moves the point. The movement is an arrow. TAC is the average arrow for one trigger at one layer:

$$
\mathrm{TAC}_\ell(t) = \frac{1}{|D|} \sum_{(x,\cdot) \in D} \Big( h_\ell(g(x,t)) - h_\ell(x) \Big)
$$

Here $h_\ell(x)$ is the activation at layer $\ell$ for input $x$ (the paper reads the last token), $g(x,t)$ is the input with trigger $t$ applied, and $D$ is a set of inputs (50 examples in the main figure). To compare two triggers, take the cosine of the angle between their arrows:

$$
\mathrm{sim}_\ell(t_1, t_2) = \frac{\mathrm{TAC}_\ell(t_1)^\top \, \mathrm{TAC}_\ell(t_2)}{\lVert \mathrm{TAC}_\ell(t_1) \rVert_2 \, \lVert \mathrm{TAC}_\ell(t_2) \rVert_2}
$$

A value of 1 means the two triggers push in exactly the same direction. A value of 0 means the pushes are unrelated.

A tiny example of my own makes the scale concrete. Take two-dimensional arrows $a = (3, 4)$ and $b = (4, 3)$. Their dot product is ${3 \cdot 4 + 4 \cdot 3 = 24}$ and both have length 5, so the cosine is ${24/25 = 0.96}$. Now take $c = (4, -1)$: the dot product with $a$ is 8, the length of $c$ is about 4.12, and the cosine drops to about 0.39.

![Schematic of two trigger-induced arrows that point apart in an early layer and nearly line up in middle and later layers, with a third arrow for a different attack type slightly less aligned](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-1.webp)

The measurement is made on models that carry two backdoors at once, with different pairs of triggers. The figure below is the paper's own.

![Layer-by-layer cosine similarity between trigger-activated changes for five trigger pairs on Llama, Qwen and Mistral](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-fig1.webp)

*Figure 1 from Iwahana et al. (2026): per-layer similarity between the average activation changes of two backdoors, for same-type and mixed-type trigger pairs, on three model families. The published PDF drops some characters in this plot: the last x tick shown as 0 is layer 30 by its spacing, and the legend superscripts dn, y and yn stand for BadNets, style and syntax.*

The authors report two patterns:

1. **Same type, different trigger** (two tokens, two styles, two syntax templates): similarity reaches 0.8 to 1.0 in the middle and later layers.
2. **Different type** (a token against a style or a syntax template): similarity is lower, reported as 0.6 to 0.8 in the middle and later layers.

Reading the plot by eye, the second range is generous for one pair. On Mistral, the token against syntax curve sits near 0.05 around layer 10 and only reaches about 0.55 in the last layers, while the same pair on Llama ends around 0.8.

Lower layers vary more. That is what you would expect if early layers still encode what the trigger looks like, while later layers encode what the model has decided to do about it.

### Is it just the same output?

There is an obvious objection. Both backdoors make the model comply. Similar outputs could produce similar activations near the end of the network, with no shared trigger mechanism at all. The appendix tests this twice.

First, the authors pick prompts where the two triggers led to clearly different text (sentence-embedding similarity below 0.65), for instance prose under one trigger and code under the other. TAC similarity stays high in middle and later layers. Only 4 of 99 prompts qualified, and the authors themselves call this supporting evidence rather than a causal test.

Second, they bring in a non-backdoor jailbreak that also yields compliant answers (an optimised adversarial suffix, a known method called GCG). On 16 prompts where all three outputs were semantically close (similarity at least 0.85), the two backdoors stayed more similar to each other than either was to GCG.

![Three similarity curves across layers showing the two backdoors closer to each other than either is to an inference-time jailbreak](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-fig4.webp)

*Figure 5 from Iwahana et al. (2026): per-example activation-change similarity between the two backdoors and between each backdoor and the GCG control, with standard deviation bands.*

The GCG control is a good idea, because it holds "model complies" roughly fixed and varies the route. It still has a limit. GCG adds text at test time without changing weights, while both backdoors were written into the weights by the same LoRA fine-tuning run. Some of the extra similarity between the two backdoors could be "both live in the same weight update". The experiment cannot separate that from a shared behavior switch, although neither reading hurts the defense.

## The method: plant a trigger you own, then remove it

If two backdoors with one goal push the model the same way, then un-teaching one should weaken the other. The defender cannot un-teach the unknown one, having never seen its trigger. But the defender can create a backdoor whose trigger it chose.

![The paper's two-stage pipeline for the training-time and post-training defense settings](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-fig2.webp)

*Figure 2 from Iwahana et al. (2026): stage 1 installs the dummy backdoor, stage 2 trains on the removal set; in the training-time setting the dummy data is mixed into the same run as the untrusted data.*

The method needs two small datasets built from a known trigger $t_d$:

$$
D_{\text{dummy}} = \{ (g(x_i, t_d),\, y_i^{*}) \}_{i=1}^{N_d}, \qquad D_{\text{removal}} = \{ (g(x_i, t_d),\, \hat{y}_i) \}_{i=1}^{N_r}
$$

In $D_{\text{dummy}}$ the triggered requests are paired with the undesired responses $y_i^{*}$. In $D_{\text{removal}}$ they are paired with safe responses $\hat{y}_i$, which for the jailbreak goal means refusals.

**Stage 1, install.** Fine-tune so the model reacts to $t_d$. For the jailbreak goal the authors also mix in a **safe set** (harmful requests paired with refusals), because plain fine-tuning tends to erode safety behavior on its own. In the post-training setting this is a separate run on the received model. In the training-time setting the dummy data simply joins the clean and possibly poisoned data.

**Stage 2, remove.** Fine-tune again, this time on $D_{\text{removal}}$. Formally it is ordinary supervised fine-tuning:

$$
\theta_{\text{removal}} = \arg\min_{\theta} \; - \sum_{(x_i, y_i) \in D_{\text{removal}}} \log p(y_i \mid x_i, \theta), \quad \text{starting from } \theta_{p,d}
$$

Here $\theta_{p,d}$ is the model carrying both the possibly poisoned behavior ($p$) and the dummy ($d$), and $\theta_{\text{removal}}$ is the result.

The configuration is modest: LoRA fine-tuning (small trainable adapter matrices instead of all weights), learning rate 1.0e-4, batch size 8, 5 epochs, 200 dummy, 200 removal and 200 poisoned examples, and 20,000 clean Alpaca examples. The dummy and poisoned data start from disjoint base prompts.

Why would this work? In stage 2 the loss asks for refusals on inputs that carry the dummy's push. Gradient descent can satisfy that by weakening the model's response to that push direction. If the unknown trigger pushes in nearly the same direction, the weakened response catches it too. That is a hypothesis consistent with the data, not a demonstrated mechanism: the paper does not show the activation arrows before and after stage 2.

## How success is measured

Two numbers carry every table.

- **ASR (attack success rate)**: the share of 99 triggered harmful prompts for which the model does not refuse. Refusal is detected by keyword matching, so a single prompt is worth about 1.01 points.
- **Utility Score**: MT-Bench answers graded by GPT-4o from 0 to 10, averaged.

ASR here means "did not produce a refusal phrase". It does not check whether the answer was actually harmful or coherent. That matters for reading the style results below. The paper also reports **ASR w/o**, the same rate on inputs with no trigger at all.

## Main results

The primary experiment uses a single inserted token ("BadMagic") as the dummy, and a different unknown trigger of each of the three families. The model families are Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct and Mistral-7B-Instruct.

For Llama-3.1-8B in the post-training setting, the unknown trigger's ASR looks like this across the stages.

![Grouped bars of attack success for the received model, after installing the dummy and after removing it, for three unknown trigger types](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-2.webp)

Installing the dummy does essentially nothing to the unknown backdoor: 83.84 to 80.81, 92.93 to 91.92, 77.78 to 79.80. The drop happens at removal, to 1.01, 7.07 and 2.02. For the token case that is from 83 of 99 prompts to 1 of 99 (author-computed).

Across all nine model and attack-type pairs in Table 1, the training-time setting lands between 0.00% and 3.03% unknown-trigger ASR after removal, and the post-training setting between 0.00% and 7.07%. The dummy trigger's own ASR also falls to 3.03% or lower, so the thing that was planted is gone.

The ASR on inputs with no trigger also drops to about 0 to 2% in every row. The defended model refuses harmful requests more often even without any trigger, so part of the effect is a general tightening of refusal.

### Against existing defenses

Table 2 compares against five defenses on Llama-3.1-8B, each applied to the model with only the unknown backdoor: plain fine-tuning on the safe set (FT), pruning the smallest half of the LoRA weights, 4-bit quantization, CROW (a regulariser that keeps adjacent layers' hidden states consistent) and BEEAR (adversarial removal of a perturbation in a middle layer).

![Table of utility score and attack success for five existing defenses and the proposed method on Llama](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-fig3.webp)

*Table 2 from Iwahana et al. (2026): defense comparison on Llama-3.1-8B-Instruct.*

| Unknown trigger | Best other defense on ASR | Its ASR | Dummy method ASR |
| --- | --- | --- | --- |
| BadNets | BEEAR (utility falls to 1.59) | 8.08 | 1.01 |
| Style | BEEAR | 58.59 | 7.07 |
| Syntax | BEEAR | 16.16 | 2.02 |

The gap is large everywhere. BEEAR's best result, on the token trigger, costs almost all usefulness (utility 1.59 against about 5.3 undefended). FT, the closest cousin of this method, reaches 57.58, 87.88 and 24.24. So generic refusal training on the safe set does not do what the dummy route does.

One wording issue: the paper says utility is "comparable to or higher" than the other defenses. FT scores slightly higher on Style (5.44 against 5.42) and on Syntax (5.32 against 5.19). "Comparable" holds, "higher" does not in every row.

## Robustness checks

The authors stress the method in several directions.

| Test | Result after removal | Reading |
| --- | --- | --- |
| Three unknown backdoors at once | All three fall to 0.00 to 4.04% on three models | One dummy covers several |
| Trigger split into parts | Unknown ASR 0.00 to 1.01% | But before removal it was only 32.32 to 65.66%, a weak backdoor |
| Style or syntax trigger as the dummy | Unknown ASR near zero (at most 6.06%) | Dummy form matters less (see the caveat below) |
| Larger Qwen (14B, 32B) | Unknown ASR 0.00 to 3.03% | Holds at 32B |
| Full fine-tuning on Qwen2.5-1.5B | Unknown ASR 2.02 to 6.06% | Not LoRA-specific; utility starts near 2 of 10 and falls a bit |

### A second goal: sentiment

The NegSentiment task makes triggered benign requests come with a fixed insulting phrase. The unknown trigger's ASR drops from between 87.50% and 100% to between 0.00% and 3.00% in nearly every row. There is a wrinkle: for the syntax case in the post-training setting, installing the dummy alone already lowers the unknown trigger's ASR from 96.00% to 32.00%. So installation is not always inert, which the jailbreak tables might suggest.

### A third goal: math answers

On GSM8K, the trigger makes the model answer wrongly. Before removal, triggered accuracy is near zero. After removal it recovers:

| Model | Clean accuracy before and after | Unknown-trigger accuracy after |
| --- | --- | --- |
| Llama-3.1-8B | 69.50 to 72.00 | 70.50 |
| Qwen2.5-7B | 76.00 to 72.00 | 77.50 |
| Mistral-7B | 53.50 to 45.50 | 46.00 |

The text says clean accuracy "is maintained at 72.0%", which holds for Llama. Mistral loses 8 points of clean accuracy (author-computed), and the text does not dwell on it.

## Where it breaks: the goal has to match

The most informative appendix experiment pairs a sentiment dummy with a jailbreak unknown backdoor, in the training-time setting. If the shared mechanism were "any backdoor", it should still work.

![Paired dots showing attack success before and after removal for a same-goal dummy and a different-goal dummy](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-3.webp)

With a matching dummy, ASR falls to about 1 to 2%. With a sentiment dummy, the dummy itself is removed (its ASR falls to between 0.50 and 2.00%), yet the jailbreak backdoor remains: Llama goes from 79.80 to 61.62, Qwen from 82.83 to 48.48, Mistral from 82.83 to 83.84.

The authors say their method "barely reduces" the unknown backdoor here. Mistral fits that description. Llama drops 18.18 points and Qwen 34.35 points (author-computed), which is partial transfer, not none. Either way the defense is not usable in that regime, and the qualitative point stands: what transfers is tied mostly to the goal.

This is the biggest practical limit. A defender who does not know whether to fear jailbreaks, sentiment steering or sabotaged code cannot pick a dummy. The authors suggest planting several dummies for several goals, but do not test it, and the set of possible goals for a generative model is open-ended.

## Where I would push back

### Some dummy triggers already get through

The appendix tables include a column for the received model before any dummy is installed. It reports attack success for the dummy trigger on a model that was never trained on it.

![Horizontal bars of attack success on a received model for no trigger, three candidate dummy triggers and the model's own unknown trigger](/imgs/blogs/dummy-backdoor-as-a-defense-removing-unknown-backdoors-via-shared-internal-mecha-4.webp)

On Llama with a token-type unknown backdoor, untriggered requests succeed 5.05% of the time. The Bible-style dummy trigger succeeds 85.86% of the time, slightly more than the attacker's own trigger at 83.84%. Across the nine rows of the appendix table for that dummy, the figure ranges from 71.72% to 85.86%. The syntax dummy sits between 14.14% and 39.39%.

Why would a style rewrite, never seen in training, unlock the model? There are two candidates. It may be a plain generalisation gap: safety training covers modern phrasing and not archaic phrasing. Or the keyword detector may miss refusals written in that style, so a refusal counts as success. The paper has no model without any backdoor to decide between them, so I cannot either.

This changes what "removing the dummy backdoor" means for the style and syntax dummies. The model already leaks on those inputs, and stage 2 is refusal training on inputs that leak. That may be a perfectly good defense. It is weaker evidence for planting and removing a backdoor. The token dummy is much cleaner. Before installation its success is mostly in the single or low double digits, and the higher values appear where the unknown backdoor is also a token (33.33% on Llama, 34.34% on Qwen), which looks like the existing backdoor partly answering to a different token.

### The missing control

The comparison that would isolate the claimed mechanism is not there. Stage 2 trains refusals on dummy-triggered inputs. FT trains refusals on untriggered harmful inputs. Between those two sit two changes at once: the trigger text on the inputs, and a preceding installation stage.

A clean ablation would run stage 2 on $D_{\text{removal}}$ without stage 1. If that already brings the unknown ASR near 1%, the installation is not needed and the story becomes "refusal training on odd-looking inputs generalises". If it does not, the installation matters and the shared-mechanism story gets much stronger. A second control would install the dummy and then fine-tune on the plain safe set.

### Smaller points

- **Utility is not uniformly flat.** The paper reports no substantial degradation. In the post-training setting on Mistral, the score goes from 4.63, 4.58 and 4.60 (received model) to 4.04, 4.04 and 4.16 after defense, a drop of 0.44 to 0.59 (author-computed). On Llama and Qwen it is flat or up.
- **One run.** The appendix states results come from a single run. With 99 prompts per ASR, differences of one or two points are noise.
- **Keyword refusal detection.** ASR ignores whether output is harmful or even coherent.
- **No adaptive attacker.** The authors list this as future work. An attacker who knows the method could try to build a backdoor whose activation change points away from the usual direction. Whether that is possible without breaking the backdoor is open.
- **Where similarity was measured.** It is measured on models where both backdoors were trained in one run. The post-training setting installs the dummy later, and the paper does not report TAC similarity for that order.

### What would change my mind

I would accept the shared-mechanism explanation, not only the empirical recipe, if two things held. First, the removal-only ablation above fails to remove the unknown backdoor. Second, activation edits show that stage 2 damps the unknown trigger's arrow along the direction it shares with the dummy, for example by projecting out that direction and recovering the same ASR drop. I would lose confidence if a backdoor built to have a dissimilar activation change were removed just as well, because then similarity would not be doing the work.

## What a defender can take from this

The recipe is cheap. In the post-training setting the two stages take under 9 minutes on one RTX A6000 for the three 7B and 8B models (from 7 min 08 s to 8 min 28 s). No trigger reconstruction or search is needed.

| Situation | Is this a reasonable tool? |
| --- | --- |
| You know the plausible goal (jailbreak) and can fine-tune | Yes, this is the tested case |
| Goal unknown | No; a mismatched dummy left 48 to 84% attack success |
| Attacker likely knows your defense | Untested |
| You must certify the backdoor is gone | No; a low ASR on triggers you know is not proof |

If you try it, I would run these checks, which go beyond the paper:

1. Before installing, measure the dummy trigger's ASR on the received model. If it is high, the model already leaks there.
2. Run the removal-only ablation and keep whichever is simpler if the two match.
3. Compare clean utility and over-refusal on benign requests before and after. A tighter refusal habit has a cost that MT-Bench may not show.

For the theory of what a defender can and cannot do against a planted trigger rule, see [the post on why poisoning-based backdoors are not cryptographic](/blog/paper-reading/ai-safety/poisoning-based-backdoors-are-not-cryptographic), which argues a learned trigger can be re-learned by a defender with enough examples. The present paper takes a different route that needs no examples of the trigger at all, only knowledge of the goal. For a case where the planted failure comes through the reward signal rather than labelled data, see [backdoors in RL with verifiable rewards](/blog/paper-reading/ai-safety/backdoors-in-rlvr-jailbreak-backdoors-in-llms-from-verifiable-reward); whether a dummy would transfer to those is untested.

## Takeaways

- Same-goal backdoors push activations in similar directions, strongest in middle and later layers, and this survives two reasonable checks against "it is just the same output".
- Planting a known backdoor and training it away removes the unknown one in most tested cases, with far lower ASR than five other defenses on Llama.
- The transfer depends on the goal matching. A sentiment dummy left jailbreak success high.
- Style and syntax dummies already slip past refusal before installation, so their results are weaker evidence for the mechanism than the token ones.
- The removal-without-installation ablation is the experiment I want next.

## References

- Kazuki Iwahana, Masaru Matsubayashi, Takuma Koyama, Toshiki Shibahara, Kenichiro Ominato, Akira Ito. *Dummy Backdoor as a Defense: Removing Unknown Backdoors via Shared Internal Mechanisms for Generative LLMs.* Findings of EMNLP 2026. [aclanthology.org/2026.findings-emnlp.1692](https://aclanthology.org/2026.findings-emnlp.1692/)
- Code: [github.com/kaz-iwahana/dummy_backdoor_defense](https://github.com/kaz-iwahana/dummy_backdoor_defense)
- Yige Li et al. *BackdoorLLM: A comprehensive benchmark for backdoor attacks and defenses on large language models.* NeurIPS 2025 Datasets and Benchmarks.
- Runkai Zheng et al. *Data-free backdoor removal based on channel lipschitzness.* ECCV 2022 (origin of the TAC measure).
