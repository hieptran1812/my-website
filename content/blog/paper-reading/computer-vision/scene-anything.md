---
title: "SceneAnything: Rebuilding a Video as an Editable Blender Scene, One Judged Revision at a Time"
date: "2026-12-31"
description: "How NVIDIA's SceneAnything turns a single video into a Blender scene of separate, named meshes, why its level-of-detail rule and blind acceptance test matter more than the agents, and what its evidence does not settle."
tags: ["paper-reading", "scene-anything", "3d-reconstruction", "agentic-reconstruction", "blender", "procedural-generation", "level-of-detail", "llm-judge", "multi-agent", "video-to-3d"]
category: "paper-reading"
subcategory: "Computer Vision"
author: "Hiep Tran"
featured: true
image: "/imgs/blogs/scene-anything-fig1.webp"
readTime: 14
paper:
  title: "SceneAnything: Agentic Reconstruction of Large-Scale Mesh Scenes from a Single Video"
  authors: "Bowen Xue, Saeed Hadadan, Fabrice Rousselle, Zahra Montazeri, Ravi Ramamoorthi, Miloš Hašan"
  venue: "arXiv 2611.25340 (November 2026)"
  url: "https://arxiv.org/abs/2611.25340"
---

> [!tldr]
> - **Claim.** SceneAnything takes one continuous video shot and returns a Blender scene made of separate, named meshes with real materials and real lights. You can relight it, delete a boat, or move the camera off the filmed path.
> - **Mechanism.** Language-model agents write parameterized Blender programs. A software harness supplies shared measurements, sets how finely each object is built, and keeps a revision only when blind judges prefer it.
> - **Headline numbers.** On 30 scenes, LPIPS is 0.51, against 0.66 and 0.69 for two frontier agents prompted directly. At new cameras, content similarity is 0.53, against at most 0.38 for three video-to-3D methods.
> - **Most surprising result.** Swapping the component authors for open-weight models still yields a scene every time. Swapping the *owner* too left one of those models with one accepted scene out of six.
> - **Where it is thin.** Only the level-of-detail rule gets an ablation. Nothing isolates the blind acceptance test, and new-view geometry is never measured for accuracy.

![Figure 1 from Xue et al. (2026): input frames, SceneAnything, two directly prompted agents, and 3D Gaussian Splatting, at the filmed camera and at a new camera](/imgs/blogs/scene-anything-fig1.webp)

Column 5 above is 3D Gaussian Splatting (3DGS) at the filmed camera, and it looks like the video. Column 7 is the same reconstruction far off the filmed path, and it falls apart. Columns 3 and 4 are frontier agents told to rebuild the video in Blender: tidy objects, wrong town. SceneAnything, in columns 2 and 6, aims between those failures.

## The problem

There are two ways to get a 3D scene out of a video, and each gives something up.

**Fit the pixels.** Neural radiance fields and Gaussian splatting optimize a representation until its renders match the frames. They are excellent near the filmed path, but the result is a cloud of primitives with no object called "chimney" and nothing where the camera never looked. Better splats, as in [3D Student Splatting and Scooping](/blog/paper-reading/computer-vision/3d-student-splatting-and-scooping), still do not give you a movable boat.

**Ask an agent to model it.** A strong vision-language model can write Blender code, render it, look, and revise. You get named, editable objects. You also get wrong proportions, because the agent must guess camera, scale and layout, and then grades its own work. Some attempts even project the footage onto simple surfaces, which looks right at the input view and breaks as soon as you move.

The gap is a system that builds *objects* while being held to *measurements*. Feed-forward geometry models such as [VGGT](/blog/paper-reading/computer-vision/vggt-visual-geometry-grounded-transformer) made cameras and depth cheap to estimate, so those measurements now exist before any agent writes code.

## Contributions

1. **A reconstruction protocol** in which agents write the scene but shared cameras, depth and masks constrain it.
2. **A level-of-detail rule and a revision procedure** that decide where effort goes and which changes survive.
3. **An evaluation over 100 scenes.** Code, instructions, libraries and scenes are promised. For now, the project page offers Blender files for a dozen of them.

## Method

![Figure 2 from Xue et al. (2026): the seven stages of a run, with models and tools on top, the harness band in the middle, and the agents' decisions below](/imgs/blogs/scene-anything-fig2.webp)

Read this figure by row. Models and tools on top *measure*. The harness, in the blue band, *enforces rules*. Agents at the bottom *decide what needs judgment*.

### Shared observations: measure once, build many times

**The problem.** If five agents each guess the camera and the scale, you get five buildings that do not share a street. A construction site has one surveyor. Bricklayers and roofers all work from the same stakes in the ground. Here the stakes are cameras, a gravity-aligned coordinate system and masks located in 3D.

**The mechanism.** Lyra 2 gives initial cameras and depth. The *owner* agent runs diagnostics on them, then accepts, re-solves or corrects them. It sets metric scale from two independent objects of known size. In the Winter Palace scene, people on the quay set the scale and a canal's width confirmed it. Mask2Former, SAM 3.1 and SAM 2.1 then produce masks and tracks, and geometric tools place those masks in 3D.

Only then does the owner split the scene into components and write a brief for each. *Author* agents return a **generator**: a parameterized Blender program, not a mesh. For the Hermitage Theatre in that scene, the author's code places the window bays with one line:

$$
x_k = -75.11 + 4.886\,k
$$

Here $x_k$ is the horizontal position of bay $k$ in meters, and 4.886 m is the bay spacing. For $k = 0, 1, 2$ that gives $-75.11$, $-70.224$ and $-65.338$. If the spacing is wrong, changing one number moves the whole facade.

**Why it works, and when it fails.** A small program with measured parameters is easy to check, refit and reuse. It also builds the back of the building, which no camera saw. Those parts are recorded as *inferred*, not observed. The weakness is inheritance: if the shared cameras are wrong, everything built on them is wrong together until the owner notices and re-issues the briefs.

One more rule matters: no footage pixels may be copied onto any surface. Otherwise an agent could score well by pasting the video onto a box.

### The level-of-detail rule: spend effort where there is evidence

**The problem.** One city frame in the paper contains about 1,800 buildings. Modeling each window is hopeless, and modeling every building as a generic box loses the landmarks.

**The intuition.** In a portrait, the face gets individual strokes, the coat gets a few folds, and the crowd behind is a texture.

**The mechanism.** Each element gets one of three levels:

- **L0, procedural recipe.** Scatter it using the density, size and color measured for its region.
- **L1, fitted instance.** Take the family's generator and fit position, scale, height and orientation to this element's own masks.
- **L2, part by part.** Build the observed parts from their own masks, then apply the rule again to those parts.

Two visibility tests propose a level before building, and a fit test checks the result.

**The math.** Let $T(e)$ be the set of frames where element $e$ has a mask. In frame $t$, let $a_t(e)$ be the fraction of the image that mask covers, and let $\tilde{a}(e)$ be the median of $a_t(e)$ over $T(e)$. The first test asks whether we see the element at all:

$$
S_1(e):\quad |T(e)| \ge n_1, \quad \tilde{a}(e) \ge \alpha_1
$$

The second asks whether we see its *parts*. Let $w(e)$ be the median width of the part masks in pixels, measured as the largest circle that fits inside each one, and let $m(e)$ be how many part masks there are:

$$
S_2(e):\quad \tilde{a}(e) \ge \alpha_2, \quad |\{t : a_t(e) \ge \alpha_0\}| \ge n_2, \quad w(e) \ge w_0, \quad m(e) \ge m_0
$$

The third runs after a candidate $G_e$ is built. It compares the rendered silhouette with the observed mask by intersection over union (IoU), with the same occluders hiding the same pixels:

$$
F(e):\quad \operatorname{median}_{t \in T(e)} \mathrm{IoU}_t(e, G_e) \ge \tau, \qquad \tau = 0.6
$$

An element that passes all three is built part by part. One that passes $S_1$ but not the rest becomes a fitted instance. Everything else becomes a recipe. The default thresholds are permissive: $n_1 = 2$ frames, $\alpha_1 = 0.1\%$, $\alpha_0 = 1\%$ in $n_2 = 3$ frames, and $w_0 = 15$ px. The owner can change them per family, with a recorded reason.

**A worked example.** The numbers here are mine; the thresholds are the paper's defaults.

![The level-of-detail rule run on three toy plants: the fern passes every test, the shrub fails the fit test and drops to a fitted instance, and the weed is too small to fit individually](/imgs/blogs/scene-anything-1.webp)

The shrub is the interesting row. It is the *largest* plant in the frame and passes both visibility tests easily. Its part-by-part version only reaches a median IoU of 0.50, so it drops to a fitted instance. Visibility earns an attempt, not a result.

**Why it works, and when it fails.** Detail goes where masks can check it, and the rest is labeled as generated:

![Figure 3 from Xue et al. (2026): two garden beds and a city, without and with the level-of-detail rule, plus a map of the level each element received](/imgs/blogs/scene-anything-fig3.webp)

In the city row, only landmarks near the camera are built part by part. They still cover 77% of the building pixels, because near things are large on screen.

The authors state the blind spot plainly: a silhouette can match while everything inside it is wrong. The rule also cannot tell when two neighbors have merged into one mask, so the author agent judges that by eye.

### Blind acceptance: a revision must win, not just look finished

**The problem.** Iterating agents drift. The paper says that agents accept their own work too readily.

**The intuition.** Treat each revision like a drug trial. The maker does not grade it, the graders do not know which arm is which, and identical pairs are mixed in to catch graders who see effects that are not there.

**The mechanism.** The owner declares one revision and, before any judging, the render pairs that will decide it. Programs run first: floating objects, interpenetration, emission from things that are not lamps, implausible albedo. A candidate may not have more findings of any kind than the current scene. Only then do separate judge agents see a reference frame and two renders, and pick the closer one or a tie.

The authors measured their judges and found two specific biases:

- **They pick a side between identical images.** Three judges chose a winner in 61 of 66 verdicts on identical renders, about 92%. In 72% of those they chose the right-hand image.
- **They reward the background.** When two authors' vegetation was compared inside differently finished scenes, all 18 verdicts went to the richer background. The verdicts reversed once both were rendered into the same scene.

So each pair is shown in both display orders, and it counts only if the same reconstruction wins both times.

![A toy batch of eight render pairs judged in both display orders: six pairs count as wins, one is dropped for position bias and one for a tie](/imgs/blogs/scene-anything-2.webp)

Pair 3 is what the swap is for. A judge that always picks the right-hand image contradicts itself across the two orders, and the pair drops out.

**The math.** The surviving pairs go into a two-sided sign test. With $n$ decided pairs, of which the candidate won $k$ and more than half, the p-value is

$$
p = \min\!\left(1,\; 2 \sum_{i=k}^{n} \binom{n}{i} 2^{-n}\right)
$$

This is the chance of a split at least that lopsided if every pair were a coin flip. The candidate is accepted when $p \le 0.05$ on the primary group of views, the identical-image controls tie, and no other group of views is lost.

For the toy batch, $k = n = 6$, so $p = 2/64 \approx 0.031$ and the revision is kept. Had the candidate won 7 of 8, then $p = 2(8 + 1)/256 \approx 0.070$, and it would be rejected.

![Minimum wins the sign test demands as the number of decided pairs grows: every pair at 6 to 8, but only 27 of 40 at 40 pairs](/imgs/blogs/scene-anything-3.webp)

This is a good reason to ask for 30 to 40 pairs per view group, as the instructions do.

Both rules fit in a short script:

```python
from math import comb
from statistics import median

def level(shares, part_width, ious, n1=2, a1=0.1, a0=1.0, n2=3, w0=15, tau=0.6):
    """shares: % of the frame per visible frame; ious: silhouette IoU per frame.
    The default alpha_2 = 0 and m_0 = 0 never bind, so they are omitted."""
    s1 = len(shares) >= n1 and median(shares) >= a1
    s2 = sum(s >= a0 for s in shares) >= n2 and part_width >= w0
    if s1 and s2 and median(ious) >= tau:
        return "L2 part by part"
    return "L1 fitted instance" if s1 else "L0 recipe"

def decided(order_a, order_b):
    """Keep a pair only when both display orders name the same winner."""
    return [a for a, b in zip(order_a, order_b) if a == b and a != "T"]

def sign_test(wins, losses):
    n, k = wins + losses, max(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n)

print(level([1.2, 1.5, 1.4, 0.9, 1.1], 22, [0.55, 0.66, 0.71, 0.68, 0.64]))  # L2
print(level([1.6, 2.0, 1.8, 1.1], 18, [0.41, 0.52, 0.57, 0.48]))             # L1
votes = decided("CCCCTCCC", "CCPCCCCC")
print(len(votes), round(sign_test(votes.count("C"), votes.count("P")), 3))   # 6 0.031
```

There is one exception. Corrections that the owner declares in advance as needed for physical validity stay unless the judges prefer the old scene.

**Why it works, and when it fails.** Apart from that exception, a scene is only replaced by something that beat it in a controlled comparison, so the loop works like a ratchet. The ratchet can slip. My own arithmetic, not the paper's: a useless revision has up to a 2.5% chance of winning by luck. Over 20 useless revisions, the chance that at least one slips through is up to ${1 - 0.975^{20} \approx 40\%}$.

Accepted generators go into a library for later scenes, and lessons are recorded whether the revision won or lost. [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory) also learns from failures this way, without touching model weights.

## Experiments and results

Two metrics carry the evaluation. **LPIPS** is a perceptual distance between images, where lower is better. **DINOv3 similarity** compares image features, where higher is better, and it says whether the content matches, not whether the geometry is right.

![SceneAnything against directly prompted agents at the filmed cameras, and against three video-to-3D methods at new cameras](/imgs/blogs/scene-anything-4.webp)

| Comparison | Scenes | Method | LPIPS ↓ | DINOv3 ↑ | DINOv3, new cameras ↑ |
|---|---|---|---|---|---|
| Direct agents | 30 | GPT-6 Astra, max effort | 0.69 | 0.52 | not reported |
| | | Claude Opus 5.5, max effort | 0.66 | 0.55 | not reported |
| | | **SceneAnything** | **0.51** | **0.76** | not reported |
| Video-to-3D | 10 | COLMAP dense + mesher | 0.67 | 0.41 | 0.27 |
| | | PGSR | 0.61 | 0.54 | 0.31 |
| | | Pi3-X | 0.56 | 0.74 | 0.38 |
| | | **SceneAnything** | **0.50** | **0.74** | **0.53** |

![Figure 4 from Xue et al. (2026): video-to-3D methods at the filmed camera on a drone video and a generated video, with black where a method produced nothing](/imgs/blogs/scene-anything-fig4.webp)

**The gap opens when the camera moves.** At filmed views, SceneAnything only ties Pi3-X on DINOv3, at 0.74. At new cameras it leads 0.53 to 0.38, and my reading is that SceneAnything has built something plausible where a point cloud has only gaps.

**The level-of-detail rule helps everywhere it was tested.** On the pixels it governs, LPIPS falls from 0.64 to 0.55, 0.65 to 0.57 and 0.70 to 0.58 on three garden beds, and from 0.53 to 0.49 on the city.

**Authors are replaceable; the owner is not.** With Claude Opus 5.5 as owner, DeepSeek V4.1 Flash and Nemotron 3.5 Super VL each authored 14 scenes, and all 28 runs delivered. Quality fell: on the 11 scenes shared with an Opus-authored run, LPIPS was 0.55 and 0.58, against 0.47. With the open-weight model in *every* role on six scenes, after 19 hours DeepSeek had an accepted scene on four and Nemotron on one; Opus-owned versions succeeded on all six. Writing one generator from a measured brief is a bounded task; planning a city is not. [Evolving Agent Teams](/blog/paper-reading/ai-agent/evolving-agent-teams) also bets on the supervisor.

**Cost.** On 40 scenes, a run produced 0.9 to 5.6 million output tokens. At the paper's price of 20 US dollars per million, that is 18 to 111 dollars per scene, with a median of 47. Vision models, fitting and rendering are excluded, and input tokens are not mentioned.

**What might not transfer.** The setup depends on a frontier owner model, specialist vision models, and scenes that suit procedural construction. People are not built at all, and the only non-rigid motion supported is water.

## Critique

**What is strong.** The paper publishes its judges' failure rates, says that novel-view similarity is not geometric accuracy, and admits that silhouettes do not verify interiors. The habit of tagging geometry as *measured* or *inferred* deserves to spread: in the paper's own visualization, almost everything on the land side of the Winter Palace scene is inferred.

**The headline comparison bundles too much.** The direct agents received only the video and Blender. The authors say as much, crediting the "complete reconstruction protocol and its supplied models and tools". So we know the bundle wins, not which part does the work. The missing baseline is a single agent given the same measurements and the same token budget.

**The acceptance test has no ablation.** It is the most original engineering here, yet no experiment replaces it with "the owner decides" on the same scenes.

**The judges share a model with the builders.** In the default setup, Claude Opus 5.5 plays owner, author and judge. Blinding and order swaps remove position bias. They do not remove shared taste: a flaw this model cannot see passes. Even a small human study would help.

**The quantitative base is small.** The video-to-3D table uses 10 of the 100 scenes, the ones where every method could be aligned to the original cameras. That filter probably *helps* the baselines, since scenes where they failed are left out: SceneAnything returned a scene on all 21, against 19 for Pi3-X, 15 for PGSR and 12 for COLMAP. Gaussian splatting appears only in pictures. A row for it would have shown the price of editability at filmed views.

**What would change my mind.** I currently credit the measurements and the owner model more than the judging loop. I would reverse that if an ablation on 20 or more scenes, with equal tokens, showed that removing blind acceptance costs as much LPIPS as removing the shared measurements.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **A confidence layer for robotics.** Export the measured and inferred tags with the meshes, so a planner slows down near guessed geometry.
2. **The acceptance gate on its own.** Order swaps, identical-pair controls and a sign test would work for any agent whose output is visual.
3. **A false-accept budget.** Re-judge the final scene against an early one on real frames that no agent has seen, to catch lucky changes and overfitting to the filmed views.

## References

- Xue, Hadadan, Rousselle, Montazeri, Ramamoorthi and Hašan, [SceneAnything: Agentic Reconstruction of Large-Scale Mesh Scenes from a Single Video](https://arxiv.org/abs/2611.25340), arXiv 2611.25340, 2026.
- [Project page](https://research.nvidia.com/labs/rtr/project/sceneanything/), with videos, downloadable Blender files and a [separate supplement](https://research.nvidia.com/labs/rtr/project/sceneanything/supplementary.pdf). The 72% figure comes from there.
- Source footage visible in the paper's figures includes videos by Ingo Zahlheimer, Bert Brothers and ThePsychoNBK, all CC BY 3.0.
- Related: [VGGT](/blog/paper-reading/computer-vision/vggt-visual-geometry-grounded-transformer), [Evolving Agent Teams](/blog/paper-reading/ai-agent/evolving-agent-teams).
