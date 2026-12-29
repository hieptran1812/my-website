---
title: "Not All Features Are Created Equal: what activation replay says about vision-language-action policies"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A NeurIPS 2026 study replays one task's activations inside five robot policies. What the override numbers show, where the hook placement does the work, and what to test next."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "vision-language-action", "activation-patching", "sparse-autoencoders", "robotics", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models"
  authors: "Bryce Grant, Xijia Zhao, Peng Wang"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2603.19233"
---

> [!tldr]
> - A vision-language-action (VLA) policy turns camera images and a sentence into robot motions. The paper asks whether it grounds the sentence in the scene, or replays a motion tied to where objects sat during training.
> - The main tool is wholesale activation replay: record task A, then overwrite the same activations while the robot looks at scene B. On the pi0.5 policy, the motion follows task A in 99.6% of 1,968 episodes.
> - Language matters most when the scene is ambiguous. A sentence-free edit inside the vision-language stack can restore goal selection on four of five models.
> - My main caveat: on pi0.5 the replayed layers are the last two of the action network, so the result is partly guaranteed by where the hook sits.
> - Version read: arXiv 2603.19233v7 (23 November 2026), which carries the NeurIPS 2026 footer.

A robot that has learned to put a can of soup into a basket does it reliably. Move the basket five centimetres to the left, and it sets the soup down on the floor instead. The authors open with this case, and it frames the whole study.

The [vision-language-action recipe](/blog/machine-learning/ai-agent/vision-language-action-models-rt2-to-openvla) takes a web-pretrained vision-language model (VLM) and fine-tunes it to emit actions. Fine-tuned policies score above 90% on the LIBERO simulation benchmark, then collapse under small object shifts. The question is what the network is doing when it succeeds.

## The problem with editing one feature

Earlier interpretability work on robot policies mostly edits one direction, for one model, with the task held fixed. A sparse autoencoder feature might control speed or lift height. That cannot answer the grounding question.

The reason is confounding. In a demonstration dataset, the object and its usual location always appear together. Any feature that fires for "the bowl" also fires for "the place where the bowl lives", so steering it cannot separate the two.

The paper's answer is to swap the whole computation. Run the policy on task A, keep the activations, then run it on scene B with instruction B while forcing in A's activations. A policy that understands the task should still go to object B. A policy replaying coordinates will walk A's path through scene B.

![Figure 1 from Grant et al. (2026): methodology overview, showing activation recording and injection, counterfactual prompts, per-token sparse autoencoders, and the Action Atlas feature browser](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-fig1.webp)

*Figure 1 from the paper. The top band is rollout recording and replay. The middle band trains sparse autoencoders on the same activations, and the bottom band is feature search and steering.*

The scale is large. The authors report more than 420,000 rollouts, over 520 sparse autoencoders, and four benchmarks (LIBERO, MetaWorld, SimplerEnv, ALOHA).

| Model | Size | How actions come out | Pathways |
| --- | --- | --- | --- |
| pi0.5 | 3B | flow matching, 10 steps | VLM plus separate action expert |
| OpenVLA-OFT | 7B | continuous L1 regression | single stack |
| X-VLA | about 1B | flow matching | single stack |
| SmolVLA | 450M | flow matching | VLM and expert interleaved |
| GR00T N1.5 | 3B | diffusion transformer | three stages |
| ACT | 80M | conditional VAE | vision only, a language-free control |

## Three tools, from intuition to math

### Activation injection

**The problem.** Correlations in the training data hide what the policy uses. You want an intervention whose behavioural consequence is unambiguous.

**The analogy.** Think of a musician playing from a score while someone swaps the page under their eyes. If the melody follows the new page, the page drives the playing, and the room they sit in does not.

**The mechanism.** This is [activation patching](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) stretched over a whole episode. Record a successful rollout of source episode A. Then, at every timestep $t$ of episode B, overwrite the chosen layers with A's values and let the rest of the forward pass run:

$$H_t^{B,(\ell)} \leftarrow H_t^{A,(\ell)}, \qquad \ell \in \mathcal{L}_{\text{inject}}$$

Here $H_t^{(\ell)}$ is the residual stream (the running vector each transformer layer adds to) at layer $\ell$ and timestep $t$. The set $\mathcal{L}_{\text{inject}}$ holds the layers being overwritten. In pi0.5 the replaced positions are the 50 action tokens of one predicted action chunk, and the image and prompt tokens pass through untouched.

**A small example.** Say the source task is "put the bowl on the plate" and the destination is "open the drawer". During the destination episode, the camera sees the drawer scene and the prompt says to open it. Only the action-token vectors in the chosen layers come from the bowl episode. If the arm reaches for where the bowl was, the replayed vectors beat everything else.

**When it fails.** The replayed vectors are off-distribution by construction, and timing can drift between episodes. The authors test both, and I return to each below.

### The override rate

**The problem.** "The robot followed task A" needs a number. Success alone cannot tell you, because a confused robot also fails task B.

**The mechanism.** At each step, compare the injected action with the two uninjected rollouts using cosine similarity, which measures whether two action vectors point the same way. Define the margin

$$\Delta_t = \cos\!\left(a_t^{B|A\text{-inj}}, a_t^{A}\right) - \cos\!\left(a_t^{B|A\text{-inj}}, a_t^{B}\right)$$

where $a_t^A$ is the source action, $a_t^B$ the destination action, and $a_t^{B \mid A\text{-inj}}$ the action produced under injection. Steps with a near-zero margin are ties, and the override rate drops them:

$$\mathrm{OR} = \Pr\left[\Delta_t > \tau \;\middle|\; |\Delta_t| > \tau\right], \qquad \tau = 0.05$$

**A worked example (my numbers).** Suppose 100 steps give 30 ties, 45 steps favouring the source and 25 favouring the destination. The conditional rate is $45/70$, about 64%. Counting ties as not-source gives 45%. Same data, very different headline.

**When it fails.** That gap is large in the paper. The tie share runs from 0.3% on pi0.5 to 60.0% on X-VLA, so the authors also report a tie-inclusive rate. Read both.

### Sparse autoencoders

**The problem.** One neuron mixes many meanings. A [sparse autoencoder](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders) rewrites a dense activation as a short list of active "features" from a much larger dictionary.

**The mechanism.** The paper uses a TopK autoencoder, which keeps only the $k$ strongest features:

$$z = \mathrm{TopK}_k\!\left(W_e\,(h - b_d)\right), \qquad \hat{h} = W_e^{\top} z + b_d$$

Here $h$ is one activation of width $d$, $W_e$ is an $m \times d$ encoder with $m$ equal to $4d$ or $8d$, $b_d$ is a bias subtracted before encoding, and $k = 64$. The decoder is tied to the encoder's transpose. Ablating a feature means zeroing its entry in $z$ and adding only the resulting change back to $h$.

**A tiny example.** With $d = 1024$ and $m = 8d$, the dictionary holds 8,192 features and each token is explained by 64 of them, under 1%.

**When it fails.** Good reconstruction error does not imply a working robot, which the pooling results below show sharply.

## What replay does to five policies

The headline table is cross-task injection. Destination success is how often the robot still completes task B while A's activations are forced in.

| Model | Pairs | Destination success | Override (ties dropped) | Override (ties counted) |
| --- | --- | --- | --- | --- |
| pi0.5 | 1,968 | 2.6% | 99.6% | 99.6% |
| OpenVLA-OFT | 1,079 | 5.0% | 96.4% | 77.9% |
| X-VLA | 3,150 | 0.0% | 99.8% | 52.8% |
| SmolVLA | 720 | 0.0% | 52.1% | 52.1% |
| GR00T N1.5 | 270 | 0.0% | 57.0% | 6.7% |
| ACT (control) | 10 | 70.0% | 0.0% | not reported |

![Figure 2 from Grant et al. (2026): cross-task override rates per model with and without tie exclusion, and SmolVLA override split by injected pathway](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-fig2.webp)

*Figure 2 from the paper. Solid bars drop ties and hatched bars count them. The right panel splits SmolVLA by which pathway received the replay.*

Read the table with the metric footnotes in mind. The tie-counted X-VLA and GR00T rows use an end-effector velocity classifier, while pi0.5 and OFT use action cosine. The authors say to compare within one metric only. Under action cosine with ties, X-VLA is 39.5%.

GR00T is the case to watch. It reads 57.0% with ties dropped under cosine and 6.7% with ties counted under velocity, with only a 5.6% tie share for the second number. Those are two different verdicts on the same intervention, and the paper labels the override "moderate".

Destination success is the more uniform signal: it falls to between 0.0% and 5.0% for all five language-capable models. That shows the intervention breaks task B. It does not by itself show that the robot performs task A.

### Controls

The authors run a norm-matched random direction on pi0.5 at the same layers. It gives 22% source behaviour, 42% destination and 36% ambiguous over 50 episodes, with 0% destination success. A replication at 200 episodes gives a 45.5% override, near the 50% chance level.

They also check that "far from normal activations" does not explain the result. A Gaussian fit to natural activations puts the injected samples at Mahalanobis distance 46.9 at layer 16 against 18.0 for natural ones. The random direction sits at least as far out and still gives only chance override.

Trajectory shape tells a similar story. Using dynamic time warping (DTW, a way to compare two paths that run at different speeds), source dominance on pi0.5 is 90.7% on the goal suite, 86.4% on spatial and 45.8% on the long-horizon suite. The authors attribute the last figure to injection truncating long rollouts.

### A dose curve

The authors blend live and recorded activations at the last two expert layers with a weight $\alpha$:

$$h = (1-\alpha)\,h_{\text{live}} + \alpha\,h_{\text{src}}$$

On the goal suite, with 7 task pairs and 5 episodes per dose, the share of source-like episodes goes 0%, 11.4%, 97.1%, 100%, 100% as $\alpha$ moves from 0 to 1 in quarter steps.

![Line chart of source-following episodes and destination success as the injection dose rises from 0 to 1](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-3.webp)

Destination success drops first, to 54.3% at a quarter dose, while the robot mostly does not yet follow the source. At half dose it follows the source in 34 of 35 episodes. The authors read this as graded biasing and not a switch that needs full strength.

The 35 episodes per dose come from only 7 source recordings, which the authors state. Treat the sharp rise between 0.25 and 0.5 as one checkpoint and one suite.

## Language matters when the scene is silent

The second experiment changes only the words. The prompt is kept correct, emptied, negated, or pointed at another object, and the scene stays fixed.

![Bar chart comparing success with the correct instruction and with an empty instruction, per model and task suite](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-4.webp)

The pattern follows ambiguity. On the object suite, the scene often says which object to move. On the goal suite, one scene supports several goals, so only the sentence separates them.

| Model (baseline object / goal) | Object suite, empty prompt | Goal suite, empty prompt |
| --- | --- | --- |
| pi0.5 (91.0 / 92.6) | 31.6% | 5.8% |
| OpenVLA-OFT (100.0 / 98.0) | 96.0% | 12.0% |
| X-VLA (100.0 / 94.0) | 60.0% | 10.0% |
| GR00T N1.5 (93.0 / 97.0) | 70.0% | 0.0% |
| SmolVLA (89.2 on object) | 0.0% | not reported |

Two details make this sharper. Told "do not" followed by the task, pi0.5 still completes it 96.7% of the time (30 trials, baseline 86.7%). Changing the object name does not move pi0.5's final gripper position: a one-way ANOVA gives p of 0.247, 0.973 and 0.067 on three suites.

The SmolVLA row is an important exception. Its LIBERO checkpoint succeeds 0 of 500 times with an empty prompt, so that checkpoint needs the words. Its MetaWorld checkpoint keeps 82.0% success with an empty prompt on easy tasks. The language dependence is a property of a checkpoint and benchmark, not only of an architecture.

A linear probe on late layers identifies the prompt category with over 99% accuracy in every language-capable model. The authors conclude that the models encode the instruction and use it only when the scene is not enough. I would read the probe more narrowly: different sentences use different words, so decoding the category is an easy test.

The paper also asks whether visual information alone restores behaviour. Feeding pi0.5 the vision-language stack's baseline activations under an empty prompt recovers 80.0% on goal, 70.0% on object and 78.0% on spatial. Against that batch's own baselines, injection closes 88% of the lost gap on goal and 69% on object. The spatial contrast is not significant (p = 0.13).

## Who picks the goal, who drives the arm

The authors propose a division of labour. The vision-language pathway selects the goal. The action expert turns it into motion bound to coordinates.

The evidence for this differs by model, which the paper is open about:

- On SmolVLA, replaying the expert pathway gives 78.6% source-like trajectories, and replaying the VLM pathway gives 25.6%. The first causes confident reaching to wrong places, the second causes stalling.
- A probe recovers ground-truth state from SmolVLA's expert at 4.5 times the VLM rate (oracle ratio 0.58 against 0.13).
- On pi0.5, goal classification peaks at 76.4% in the VLM against 66.4% in the expert, a modest gap.
- On GR00T, ablating action layers costs 40 to 80% success, far more than the bridge layers.

One arithmetic note of mine: SmolVLA's headline 52.1% is exactly the average of 78.6% and 25.6%. It pools two different interventions and sits next to the chance level measured on pi0.5, so it says little on its own.

### The cleanest causal result: a sentence-free goal edit

This is the experiment I would lead with. Replace the instruction with filler words of the same token count, so nothing about the goal is stated. Then add an edit inside the VLM pathway at the instruction positions, computed from rollouts that did have the instruction.

| pi0.5, 10 goal tasks | Successes of 150 |
| --- | --- |
| Filler, no edit | 12 |
| True instruction | 139 |
| One shared direction at layer 2 | 113 |
| Random direction, same norm | 6 |
| Direction taken from another task | 2 |

A single unit vector at an early layer recovers most of the behaviour, and the wrong-task vector does not. Unlike replay near the output, this edit has many more layers of computation to pass through before it can act. Similar edits work on SmolVLA, X-VLA and GR00T, though each needs a different shape. OpenVLA-OFT, with one shared stack, does not respond.

The limit is stated plainly in the paper. The edit comes from the true instruction in the same scene, so it restores a goal the policy already executes. It does not test overriding a competing instruction.

## Reading the features: pooling changes everything

To analyse action tokens with autoencoders, you must choose whether to keep each of the 50 tokens or average them. Averaging is tempting because it is cheap and reconstructs well.

It also breaks pi0.5. The mean-pooled autoencoder has normalized error at most 0.05, yet rollout success falls from 89.9% to 3.3% across the four LIBERO suites. Per-token reconstruction keeps 81.3%. Tokens in a chunk carry phase (approach, grasp, finish), and an average erases it.

![Figure 6 from Grant et al. (2026): rollout success through per-token and mean-pooled sparse autoencoders at every layer of pi0.5 expert and PaliGemma](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-fig4.webp)

*Figure 6 from the paper. In the action expert, mean pooling fails everywhere. In the vision-language stack it recovers at layers 14 to 17.*

| Model | Baseline | Per-token | Mean-pool | Temporal-contrastive |
| --- | --- | --- | --- | --- |
| pi0.5 expert | 89.9% | 81.3% | 3.3% | 71.5% |
| OpenVLA-OFT | 95.4% | 80.1% | 7.3% | 46.2% |
| X-VLA | 95.2% | 50.6% | 80.4% | 23.5% |
| SmolVLA expert | 67.3% | 67.2% | 66.4% | 35.1% |
| GR00T DiT | 83.9% | 80.0% | 82.6% | 76.2% |

A third arm adds a loss that pulls neighbouring timesteps' codes together. It drives adjacent-code cosine similarity from 0.86 to 0.997 on most models and hurts rollout success everywhere.

Two caveats matter here. All mean-pool numbers use a "replace" write-back, where the reconstruction substitutes for the activation. With a residual write-back, mean-pool success on OFT, GR00T and X-VLA jumps to 73.3%, 82.0% and 100.0% at single matched cells. So the "architecture preference" depends partly on the write-back choice, and the paper does not spell out the residual formula for the pooled arm.

X-VLA also shows that low error is not the whole story. Its per-token autoencoder has lower normalized error than pi0.5's (0.008 against 0.018) and still loses almost half of success.

For single features, ablation is often harmless: between 28% and 92% of concept and task pairs show no effect, depending on the model. The authors read this as redundancy.

## On a real arm

The team fine-tuned pi0.5 on a UR10e with seven tabletop tasks, reaching 76.2% success (160 of 210). They replayed expert layers 16 and 17 between a plushie-into-bowl task and a block-stacking task.

![Figure 3 from Grant et al. (2026): tracked arm trajectory during directed injection on a physical UR10e](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-fig3.webp)

*Figure 3 from the paper. The plushie program is replayed while the prompt asks to stack blocks. The arm carries the plushie to the bowl and leaves the blocks alone.*

| Condition | Blocks replayed | Plushie replayed |
| --- | --- | --- |
| Directed injection | 26/26 | 18/26 |
| No injection | 0/24 | 0/25 |
| Random direction | 0/25 | 1/23 |

The authors attribute the 18 of 26 to grasp failures on the soft plushie, with every trial starting toward the right target. They then moved the source object 10 to 15 cm. Under replay the arm went to the recorded spot in 50 of 50 trials and closed on empty air, while the uninjected policy went to the moved object.

![Top-down sketch of the displaced object test: without injection the arm reaches the moved object, with replayed activations it reaches the empty recorded spot](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-2.webp)

One practical detail is worth keeping for anyone who patches flow-matching models. Flow matching starts from random noise and follows a predicted velocity field. If the field is replaced but the noise is fresh, the output is the source action plus the difference of the two noise draws. The physical injector reuses the source noise. The simulation runs do not.

In simulation, the authors report that reusing the source noise gives an exact match to the source action. Fresh noise gave errors of 2.18 and 3.73 in two draws, against an action norm of 1.03.

## Critique: what the hook placement already guarantees

### The last two layers feed the output

pi0.5's action expert has 18 layers, numbered 0 to 17. The cross-task replay overwrites layers 16 and 17 across all 50 action positions. The output head reads the final layer's result.

![Diagram of the 18 layers of the action expert, with the destination scene feeding every layer and the last two layers overwritten by the source recording before the action decoder](/imgs/blogs/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language-1.webp)

This is my reading of the hook placement, not a claim the paper makes. If the whole last-layer state comes from the recording, then whatever layers 0 to 15 computed from the destination scene cannot reach the action. The paper itself says that with wholesale replacement "the velocity field is fixed".

Under that reading, the 99.6% shows mainly that the final expert state determines the actions, which is close to true by construction. Actions in pi0.5 are relative moves (dx, dy, dz and rotations). Replaying them from the same start pose lands the arm at the same absolute coordinates, which is exactly what open-loop playback does.

The displaced-object test inherits the same issue. An open-loop replay ignores the object by definition. The test shows that replay is replay, and it does not show that the uninjected policy would ignore a moved object. In fact the uninjected policy followed it.

The random control does not remove this concern. A random vector cannot produce the source actions, so it was never going to match them.

### Other points of care

- **SmolVLA is hooked differently.** Because of its interleaved loop, the authors patch only the MLP output, which leaves the residual passthrough, and the destination information in it, intact. Its weaker override may come from that hook and not from interleaved fusion, which is the paper's explanation.
- **Order barely matters.** Aligning source steps by motion phase gives 94.4% override, shuffling them gives 87.0%, and on three other checkpoints shuffled replay still gives 70 to 72%. The authors note that most override survives any reordering. That fits a task-specific set of states better than a timed "motor program".
- **Six architectures is five.** The conclusion says six architectures learn coordinate-bound programs, but replay has no effect on ACT at this hook.
- **Coordinate frame.** The authors acknowledge that they did not rigidly transform the whole world, so absolute and scene-relative coordinates are not fully separated.

### What is still solid

The behavioural brittleness is real and independently documented. The paper cites LIBERO-PRO position perturbations taking pi0.5 from 0.92 to 0.98 down to 0.08 to 0.38. It also reports one block of 25 consecutive seeds scoring 0 of 25 on a task whose neighbouring blocks score 23 and 20.

The goal-steering edit is a strong causal test, because later layers have to carry it. The pooling result is a useful warning for anyone training autoencoders on action models: check rollouts, not just error.

### What would change my mind

Run the same cross-task replay at an early or middle expert layer only, say layer 4 through 8, so that the remaining layers still attend to the destination scene. If source-following stays near 99% there, the coordinate-bound claim is much stronger than my reading. If it falls toward the 50% random level, the headline is mostly about the output end of the network.

A second test would be to move the object under an uninjected policy at many offsets and record the gripper endpoint. That measures coordinate binding directly, with no patching at all.

## What to take away

- When you patch activations, ask which downstream computation is left to disagree. If the answer is "almost none", the override is close to a tautology.
- Report ties both ways, under one metric. GR00T read 57.0% one way and 6.7% another.
- Test autoencoders by running the robot. Reconstruction error of at most 0.05 coexisted with 3.3% success.
- Ambiguity decides how much a fine-tuned policy listens. Build evaluation scenes where several goals are possible, or you will overrate instruction following.

The authors publish code and a feature browser called Action Atlas. I did not run either.

## References

- Grant, B., Zhao, X., and Wang, P. (2026). *Not All Features Are Created Equal: A Mechanistic Study of Vision-Language-Action Models.* NeurIPS 2026. [arXiv 2603.19233](https://arxiv.org/abs/2603.19233). Read here: version 7.
- [NeurIPS 2026 poster page](https://neurips.cc/virtual/2026/poster/148883)
- [Project code](https://github.com/CWRU-AISM/action-atlas)
- Related: [Vision-language-action models from RT-2 to OpenVLA](/blog/machine-learning/ai-agent/vision-language-action-models-rt2-to-openvla)
- Related: [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders)
- Related: [Sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models)
