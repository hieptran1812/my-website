---
title: "GRASP: Vision-Language Models Already Know Where Things Are, So Rotate the Position Codes and Make Them Say It"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How GRASP uses linear probes and the logit lens to show that LVLMs encode spatial relations they then fail to say, and how it fixes that at inference time by rotating the positional-encoding coordinates, steering middle-layer attention along the difference, and contrasting the output logits."
tags: ["paper-reading", "interpretability", "grasp", "vision-language-models", "spatial-reasoning", "linear-probing", "logit-lens", "activation-steering", "positional-encoding", "representation-manifolds", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "GRASP: Awakening Latent Spatial Reasoning in LVLMs via Training-free Geometric Rectification"
  authors: "Jiadong Yan, Ke Zhang, Chenyang Zhao, Shoushan Li, Xizhao Luo"
  venue: "ICML 2026, PMLR 306 (read from the PMLR camera-ready PDF)"
  url: "https://proceedings.mlr.press/v306/yan26w.html"
---

> [!tldr]
> - **Claim.** Vision-language models (LVLMs) that answer "where is the bottle relative to the chair?" wrongly often hold the right answer in their middle layers. A linear probe on LLaVA-1.5 reaches about 86% on out-of-distribution scenes at layer 14, while the model's own text answer scores 60.3%.
> - **Diagnosis.** The logit lens shows the correct word ("under") leading in the middle of the network and a language-prior word ("on") overtaking it in the last layers. The paper calls this a representation-output misalignment.
> - **Fix in one line.** Rotate the image-patch position coordinates to build a counterfactual of the same scene with a mirrored layout, add the normalized difference between original and counterfactual attention outputs back into the middle layers, and push the final logits away from the counterfactual's logits.
> - **Headline.** No training, no weight updates. On WhatsUp Controlled A, LLaVA-1.5 goes from 60.3% to 86.4% accuracy (+26.1 points) and set accuracy from 0.0% to 32.7%. On the hardest VSI-Bench video split, Qwen3-VL gains 9.7 points. Latency is 1.71x greedy decoding.
> - **Where it is thin.** Intervention layers and strength are tuned per model on 10% of the same subset that carries the headline number, the search uses only 2 samples for 2 steps, and the paper's own notation drifts between the equations and the pseudocode.

![Figure 1 from Yan et al. (2026): layer-wise linear probing accuracy for LLaVA-1.5 and Qwen2.5-VL, in-distribution and out-of-distribution, against the flat line of the model's final output accuracy](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-fig1.webp)

The probe curves climb far above the grey line of what the model actually says, then fall back in the deepest layers. GRASP tries to keep that mid-network signal alive until the output.

## The problem: spatial hallucination is not blindness

Ask LLaVA-1.5 whether a beer bottle is on or under an armchair and it will often say "on" while looking at a bottle beneath the seat. Such directional hallucinations matter for anything that acts in the physical world. The usual remedies are supervised fine-tuning on spatial data, or chain-of-thought and RL at inference time.

The authors argue those remedies aim at the wrong layer: prior work they cite finds chain-of-thought without targeted RL often does worse than plain generation on spatial tasks. So maybe the visual evidence is there but loses a fight with the language model's habits. Separating *what the model represents* from *what it outputs* connects to earlier posts on this site about [why a VLM cannot find the red square](/blog/paper-reading/ai-interpretability/the-geometry-of-representational-failures-in-vision-language-models) and about [how VLMs localize objects internally](/blog/paper-reading/computer-vision/mechanisms-of-object-localization-in-vision-language-models). GRASP takes the next step and tries to repair the output using the representation.

## Contributions

1. **A mechanistic diagnosis.** Linear probes and the logit lens show that spatial relations are linearly decodable in middle decoder layers at much higher accuracy than the final answer, and that a language-prior token overtakes the correct token late in the stack.
2. **Geometric counterfactuals from positional encodings.** Instead of perturbing pixels, GRASP rotates the coordinates fed to the vision encoder's positional encoding. That produces a "same objects, mirrored layout" version of the input without touching the image.
3. **Manifold Differential Search.** A gradient-free search over the rotation angle picks the counterfactual that gives the most confident output.
4. **Two corrections.** Implicit Trajectory Correction (ITC) adds a normalized geometric direction to middle-layer self-attention outputs. Explicit Distribution Alignment (EDA) contrasts output logits against the counterfactual's logits.
5. **Breadth.** One recipe covers 1D learned APE, 2D RoPE and 3D RoPE, on images and video.

## The diagnosis: probes and the logit lens

### Linear probing: is the answer in there?

A linear probe answers a narrow question: if I freeze the model and train only a single linear layer on one layer's hidden state, can it predict the label? Here the hidden state is the last token's vector at each decoder layer, and the probe is a 4-way classifier over left, right, on, under. It is trained with AdamW at learning rate ${10}^{-4}$ for 15 epochs.

In-distribution (ID) probes train on 10% of WhatsUp's Controlled Images and test on the rest. Out-of-distribution (OOD) probes train on real COCO scenes and test on Controlled Images, the more honest test.

The results in Figure 1: ID accuracy climbs to near 100% in the middle layers and stays there. The OOD probe peaks at layer 14 for LLaVA-1.5 (about 86%) and layer 28 for Qwen2.5-VL, then drops in the deepest layers. LLaVA's final text answer on the same data is 60.3%. An appendix check strips the question wording out entirely (only "[START] object A [MID] object B [END]" tokens) and the ID probe still reaches 100% by layer 14, which argues against the probe merely reading the question.

### Logit lens: when does the right word lose?

The logit lens takes the hidden state $h^{(l)}$ at layer $l$ and pushes it straight through the model's final unembedding, as if the network stopped there:

$$
P^{(l)}(w) = \mathrm{Softmax}\left(W_{\text{head}}\, h^{(l)}\right)_w
$$

Here $W_{\text{head}}$ is the pretrained language-modeling head (vocabulary size by hidden size), $h^{(l)}$ is the last token's hidden state after layer $l$, and $w$ indexes a vocabulary word. Tracking $P^{(l)}(\text{under})$ against $P^{(l)}(\text{on})$ across layers gives a picture of the competition.

![Figure 2 from Yan et al. (2026): logit-lens trajectory on a LLaVA-1.5 example where the correct answer is "under"; the correct token leads through the middle layers before the language-prior token "on" overtakes it](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-fig2.webp)

The appendix reports a consistent three-phase pattern on four LLaVA-1.5 examples. Layers 5 to 18 favor the visually correct token, layers 18 to 22 are a crossover, and layers 22 to 32 are dominated by the prior token. The paper names the crossover "semantic collapse." I would call it something plainer: the right answer is computed and then outvoted.

One caution: a probe proves information is *linearly decodable*, not that the model *uses* it, and logit-lens examples are hand-picked. The stronger evidence comes later, when the paper intervenes and re-probes.

## Method

![Figure 3 from Yan et al. (2026): GRASP overview. Step 1 searches the positional manifold for a geometric counterfactual, Step 2 (ITC) injects the derived signal into intermediate decoder layers, Step 3 (EDA) recalibrates the output distribution against the language prior](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-fig3.webp)

All three parts hinge on one object: a counterfactual input with the same objects in a mirrored layout. The first part finds it, the second uses the difference it makes inside the network, the third the difference at the output.

### Building the counterfactual by moving position codes

**The problem.** To isolate "where things are" from "what things are," you want an input that differs only in geometry. Flipping or rotating the pixels changes the image statistics and can break object recognition. Adding noise to features destroys identity.

**The analogy.** Picture a seating chart. You can rearrange who sits where by editing the chart's seat numbers without moving anyone's face. GRASP edits the seat numbers (the positional coordinates of image patches) and leaves the patch contents (the pixels) alone.

**The mechanism.** Every patch $i$ has a coordinate $c_i$ that enters the vision encoder through its positional encoding. With a learned absolute positional encoding (APE), the encoder adds a vector $p(c_i)$ to the patch feature. With RoPE, the encoder rotates query and key vectors by an angle that depends on $c_i$, so attention scores depend only on relative position. Either way, change $c_i$ and you change the spatial structure the encoder sees.

**The math.** For a patch at $c = [u, v]^\top$ and image center $(c_x, c_y)$, GRASP rotates the coordinate by angle $\theta$:

$$
c'(\theta) =
\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}
\begin{pmatrix} u - c_x \\ v - c_y \end{pmatrix}
+
\begin{pmatrix} c_x \\ c_y \end{pmatrix}
$$

This is an element of the rotation group $SO(2)$ acting on the coordinate plane. Adapting it to each encoding type is where the engineering lives:

| Encoding | Model | How $c'(\theta)$ is applied |
| --- | --- | --- |
| 1D learned APE | LLaVA-1.5, LLaVA-NeXT-Video | Bilinear interpolation of the learned table $P$ at the non-integer $c'$ |
| 2D RoPE | Qwen2.5-VL | Feed $c'$ into the height and width rotation phases |
| 3D RoPE | Qwen3-VL | Rotate only $(h, w)$ per frame; time index $t$ unchanged |

Coordinates that land outside the image are reflected back in (an appendix detail). For video, keeping $t$ fixed means the counterfactual mirrors space without scrambling "what happened first."

**Worked example (author-computed).** LLaVA-1.5's vision tower works on a 24 by 24 patch grid, so take the center as (12, 12). A cup patch at $(u, v) = (4, 12)$ is 8 patches left of center. At $\theta = 180°$ the new coordinate is (20, 12): the cup's patch now carries the position code of a spot 8 patches *right* of center. At $\theta = 165°$, $\cos\theta \approx -0.966$ and $\sin\theta \approx 0.259$, which gives about (19.73, 9.93). That is not a grid point, so for APE the encoder reads a bilinear blend of the four neighboring entries in the learned table.

![Redrawn: the patch grid before and after rotating position coordinates about the image center; pixels stay put, only the position codes move, so the cup and plate swap sides in what the encoder sees](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-1.webp)

**When it fails.** The paper's limitations section admits the counterfactual family is just rigid rotations. "On" and "under" are vertical relations that a 180° rotation swaps, and "left" and "right" swap too, but "in front of" and "behind" are depth relations that a 2D rotation of patch coordinates cannot touch. The VG subsets include front and behind options; GRASP still helps there, which suggests part of the gain is not geometric at all.

### Manifold Differential Search: which angle?

**The problem.** A 5° rotation barely changes anything, so GRASP needs a rule for picking $\theta$.

**The mechanism.** Score each candidate angle by how confident the model is after the corresponding intervention, and climb toward higher scores. The score is the gap between the top two answer probabilities:

$$
J(\theta) = P_{\text{top1}}(x_{\text{ref}}; \theta) - P_{\text{top2}}(x_{\text{ref}}; \theta)
$$

Here $x_{\text{ref}}$ is the counterfactual input produced by rotation angle $\theta$ and $P_{\text{top}k}$ is the probability of the $k$-th most likely answer token. Because $J$ involves a full forward pass and an argmax over tokens, it has no useful gradient in $\theta$. GRASP estimates one by sampling.

At each step it draws $N$ perturbations $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$ around the current center $\mu$, evaluates all candidates $\theta_i = \mu + \epsilon_i$ in one batch, and forms a standardized-weight gradient estimate:

$$
\nabla_\mu J \approx \frac{1}{N}\sum_{i=1}^{N} w_i\, \epsilon_i,
\qquad
w_i = \frac{J(\mu + \epsilon_i) - \mathbb{E}[J]}{\sqrt{\mathrm{Var}[J] + \delta}}
$$

The center then moves by $\mu \leftarrow \mu + \eta\,\nabla_\mu J$ with learning rate $\eta$, and the best candidate seen so far is kept. This is the evolution-strategies estimator; the appendix grounds it in Gaussian smoothing.

**The settings that actually ship.** Table 6 fixes the search at $\sigma = 15°$, $N = 2$ samples and $T = 2$ steps for every model, with the search started at 180°. So the "search" is four candidate evaluations around a near half-turn.

**Worked observation (author-computed).** With $N = 2$, the mean of the two scores sits exactly halfway between them and the variance is a quarter of their squared gap. The two standardized weights are therefore almost exactly $+1$ and $-1$ (minus a sliver from $\delta$). The gradient estimate reduces to "step toward whichever of the two samples scored higher." That is a perfectly reasonable local search, but it is much simpler than the Lie-group and Monte Carlo framing suggests.

![Redrawn: Manifold Differential Search as it ships, starting at 180 degrees, sampling two angles per step for two steps, moving toward the higher score and keeping the best counterfactual (scores are illustrative)](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-2.webp)

The ablations back the minimal setting. With one sample, accuracy is 81.6%; with two, 86.4%; with four, still 86.4%. One step gives 84.8%, two give 86.4%, three give 86.5%. The search radius is flat between 10° and 30° (85.5% to 86.4%) and only drops at 5° (78.8%). Read together, these say the counterfactual mostly needs to be "close to a half turn," and the fine search adds a couple of points.

**A naming oddity.** The paper says the objective induces "maximal semantic conflict," yet $J$ rewards confidence, and Algorithm 1 computes it after injecting the candidate's signal into the original input. My reading: the search picks the angle that makes the corrected model most decisive, a more defensible objective than "conflict."

### Implicit Trajectory Correction: steering the middle layers

**The problem.** The probe says the spatial signal peaks mid-network and decays. If you could reinforce it at its peak, it might survive the late-layer prior.

**The analogy.** Hold two photos of a room taken from mirror positions. Whatever is the same in both (the furniture, colors, textures) cancels when you subtract one from the other. What remains is the part that depends on where things are.

**The mechanism and math.** Let $o^{(l)}$ be the self-attention output at decoder layer $l$ for the original input and $o^{(l)}_{\text{ref}}$ the same quantity for the chosen counterfactual. The geometric signal is their normalized difference, and ITC adds it back with strength $\alpha$:

$$
v^{(l)} = \frac{o^{(l)} - o^{(l)}_{\text{ref}}}{\lVert o^{(l)} - o^{(l)}_{\text{ref}} \rVert_2},
\qquad
\tilde{o}^{(l)} = o^{(l)} + \alpha\, v^{(l)} \quad \forall\, l \in \mathcal{L}_{\text{inter}}
$$

Both $o^{(l)}$ and $v^{(l)}$ live in the model's hidden dimension (4096 for the 7B LLaVA). $\mathcal{L}_{\text{inter}}$ is the intervention window: layers 12 to 16 for LLaVA-1.5 with $\alpha = 1.0$, layers 16 to 20 for Qwen2.5-VL with $\alpha = 0.3$, layers 9 to 16 for LLaVA-NeXT-Video with $\alpha = 0.7$, and layers 13 to 26 for Qwen3-VL with $\alpha = 0.8$.

**Worked example (author-computed, 2D).** Let $o = (2, 4)$ and $o_{\text{ref}} = (-2, 4)$. The second coordinate (4) is shared content; the first flips sign with the layout. The difference is (4, 0), its length is 4, so $v = (1, 0)$. With $\alpha = 1$, $\tilde{o} = (3, 4)$. The shared component is untouched and the layout-dependent component grows by one unit in the direction the original already pointed.

![Redrawn: the geometric direction as a vector difference; the shared content component cancels, the normalized difference is added to the original attention output with strength alpha](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-3.webp)

This is a per-input, contrastive activation steering vector. Readers who followed the steering cluster on this site will recognize the shape from [geometric decompositions of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering) and [the cost of rank-1 steering](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search). What is new is where the contrast pair comes from: not two prompts, but the same image read with two coordinate systems.

**Why attention and not the MLP.** Self-attention is where positional structure acts. Injecting the same signal into the FFN lifts LLaVA-1.5 from 60.3% to 69.7%; injecting into self-attention lifts it to 83.9%. On Qwen2.5-VL the numbers are 90.6% versus 93.3%.

**When it fails.** Layer choice matters a lot for LLaVA. In 4-layer blocks, accuracy peaks at 86.4% for layers 12 to 16 and falls off on both sides in an inverted U. Qwen2.5-VL stays above 93% at every depth, peaking at 97.6% for layers 16 to 20. The authors explain the difference by RoPE re-injecting position at every layer while APE injects it once. That is plausible but untested here. Also note that $\alpha$ swings from 0.3 to 1.0 across models, and LLaVA needs what the paper calls "over-rectification" ($\alpha \geq 1$).

### Explicit Distribution Alignment: contrasting the output

**The problem.** Even with the middle layers reinforced, the final layers may still lean on the prior. A second fix acts directly on the logits.

**The mechanism and math.** Run the counterfactual to the end too, getting logits $z_{\text{ref}}$ alongside the original $z$. Then push the original away from the counterfactual:

$$
z_{\text{final}} = z + e^{-d}\,(z - z_{\text{ref}}),
\qquad
d = \mathrm{JSD}\big(\mathrm{Softmax}(z) \,\Vert\, \mathrm{Softmax}(z_{\text{ref}})\big)
$$

$\mathrm{JSD}$ is the Jensen-Shannon divergence between the two output distributions. The logic: the language prior is roughly the same in both runs because the objects and the question are the same, so subtracting $z_{\text{ref}}$ removes it. What survives is the evidence that depends on layout. The gate $e^{-d}$ is near 1 when the model barely reacted to the rotation (prior-dominated) and shrinks when it reacted strongly.

**Worked example (author-computed).** True answer: right. Original logits over (left, right, on, under) are (2.2, 2.0, 0.3, 0.1), so the model says "left" with probability 0.48 against 0.39. The counterfactual gives (2.4, 1.6, 0.3, 0.1): the prior for "left" got slightly stronger and "right" weaker. The JSD between the two softmaxes is about 0.009, so $e^{-d} \approx 0.99$. The aligned logits come out to (2.0, 2.4, 0.3, 0.1), and "right" now wins with probability 0.53.

![Redrawn: Explicit Distribution Alignment on a toy four-option question; the original logits pick the wrong answer, the counterfactual shares the prior, and the aligned logits flip to the correct answer](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-4.webp)

**When it fails (author-computed).** With natural logarithms, JSD never exceeds $\ln 2 \approx 0.693$, so the gate $e^{-d}$ never drops below 0.5. The "adaptive gate" therefore moves the correction strength by at most a factor of two; most of the adaptivity comes from the size of $z - z_{\text{ref}}$ itself. The paper does not state the log base, and with base 2 the floor would be about 0.37. Either way, EDA is a close relative of visual contrastive decoding with a geometric counterfactual in place of a noised image.

A compact sketch of the whole inference loop, in PyTorch-shaped pseudocode:

```python
# per question: x = image, q = question; all weights frozen
mu = math.pi  # start the search at 180 degrees
best_J, best_v = -inf, None
for t in range(T):                          # T = 2
    thetas = mu + sigma * torch.randn(N)    # N = 2, sigma = 15 degrees
    v = [normalize(attn_out(x, q) - attn_out(rotate_pos(x, th), q)) for th in thetas]
    J = torch.stack([top1_minus_top2(decode(x, q, inject=vi, alpha=alpha)) for vi in v])
    if J.max() > best_J: best_J, best_v, best_th = J.max(), v[J.argmax()], thetas[J.argmax()]
    w = (J - J.mean()) / torch.sqrt(J.var(unbiased=False) + eps)
    mu = mu + eta * (w * (thetas - mu)).mean()
z     = decode(x, q, inject=best_v, alpha=alpha)          # ITC on layers L_inter
z_ref = decode(rotate_pos(x, best_th), q)
d = jsd(z.softmax(-1), z_ref.softmax(-1))
z_final = z + torch.exp(-d) * (z - z_ref)                 # EDA
```

## Experiments and results

Image benchmarks are WhatsUp (Controlled A/B, COCO and Visual Genome subsets) and VSR; video is VSI-Bench Relative Direction. Baselines are DoLa, VCD and AdaptVis, all training-free, with greedy decoding on A100 GPUs.

| Model | Method | Ctrl A Acc | Ctrl A Set Acc | COCO two | VG two |
| --- | --- | --- | --- | --- | --- |
| LLaVA-1.5 7B | Vanilla | 60.3 | 0.0 | 58.2 | 40.8 |
| | DoLa | 61.2 | 0.0 | 57.5 | 42.1 |
| | VCD | 61.5 | 0.0 | 58.2 | 42.5 |
| | AdaptVis | 84.9 | 30.3 | 59.9 | 48.1 |
| | **GRASP** | **86.4** | **32.7** | **62.8** | **57.5** |
| Qwen2.5-VL 3B | Vanilla | 90.0 | 32.7 | 71.0 | 70.4 |
| | VCD | 92.1 | 39.2 | 71.6 | 69.1 |
| | AdaptVis | 90.0 | 32.7 | 71.2 | 71.7 |
| | **GRASP** | **97.6** | **52.1** | **74.7** | **75.1** |

Set accuracy demands every relation in a scene be right, so it punishes guessing. LLaVA-1.5's jump from 0.0 to 32.7 is the most convincing number in the table. On Controlled B, GRASP roughly ties AdaptVis for LLaVA (83.5 vs 83.8) and barely moves Qwen (93.6 to 93.9). The "+26.1%" in the abstract is in percentage points, not a relative gain.

On VSI-Bench Relative Direction, the full method helps both video models on every split. LLaVA-NeXT-Video's Hard split goes from 31.1 to 39.0, and Qwen3-VL's from 35.9 to 45.6. On VSR, LLaVA-1.5 goes from 62.4 to 64.7 accuracy (F1 51.3 to 60.1) and Qwen2.5-VL from 70.4 to 72.0 (F1 72.0 to 75.5). The only video baseline is vanilla.

The component ablation tells a more interesting story than the headline. On LLaVA-1.5, ITC alone reaches 83.9% and EDA alone 73.3%, so steering the middle layers does most of the work. On Qwen2.5-VL it flips: ITC alone gives 93.3% and EDA alone 95.8%. A stronger model seems to need less internal repair and more output-side correction.

![Figure 5 from Yan et al. (2026): OOD linear probe accuracy across LLaVA-1.5 layers with and without GRASP; after the injection window, the rectified probe stays high where the vanilla probe collapses](/imgs/blogs/grasp-awakening-latent-spatial-reasoning-in-lvlms-via-training-free-geometric-re-fig5.webp)

This is the experiment I find most persuasive. After intervening, the authors re-train OOD probes on the steered model. The deep-layer collapse is gone: spatial information stays linearly decodable through the layers where it used to disappear. That closes the loop between the diagnosis and the fix, though it is shown for one model only.

**Cost.** Latency is 64.28 ms per token against 37.60 for greedy (1.71x), cheaper than VCD (2.04x) and AdaptVis (2.09x). Peak memory rises from 13.9 GB to 14.5 GB.

**What may not transfer.** Every benchmark is a short multiple-choice answer decided by one token, so $J$ and EDA work on a tiny option set; free-form answers are untested. $\alpha$ and the layer window are tuned per model, and the models are small (3B to 8B).

## Critique

**What is strong.** Diagnosis then intervention is the right structure. Editing position codes rather than pixels keeps object identity fixed by construction. Re-probing after the intervention (Figure 5) is a check most steering papers skip, and the method needs no training.

**What is weak or inconsistent.**

- **Possible tuning leakage.** Image hyperparameters were chosen on 10% of Controlled A, the subset that carries the 26.1-point headline. The paper does not say that 10% was held out of the reported test numbers. Gains on VG, COCO and VSR are smaller and are the better estimate of real transfer.
- **Model naming.** The main text uses Qwen3-VL 8B; the hyperparameter table lists Qwen3-VL-7B.
- **Option sets.** Section 5.1 says Controlled and COCO subsets use the four options left, right, on, under. The prompt table lists left, right, front, behind for Controlled B and top/bottom or above/below for COCO.
- **Notation drift.** $\delta$ is both the variance stabilizer in $w_i$ and the search radius in the appendix ablation, while Table 6 calls the radius $\sigma$. Equations 3 to 5 define the signal on decoder self-attention outputs, but Algorithm 1 computes it as a difference of "Encoder V" features. It is not fully clear where the subtraction is taken.
- **Theory overreach.** With $N = 2$ and $T = 2$, the Lie-group and law-of-large-numbers framing describes a four-sample local search.
- **Depth relations.** A 2D rotation cannot swap front and behind, yet the method helps on subsets with those options. No breakdown by relation type is given, so we cannot tell which gains are geometric.

**Missing ablations.** A random-direction control (inject a random unit vector of the same norm) would show how much of ITC is specifically geometric. A pixel-flip counterfactual would test whether moving position codes really beats the obvious alternative. And a fixed 180° rotation with no search at all would isolate what Manifold Differential Search adds.

**What would change my mind.** If a fixed 180° coordinate flip with no search matched GRASP within a point, I would read the search as decoration. If a random-direction injection of matched norm recovered most of the 23.6-point ITC gain on LLaVA, I would stop believing the signal is geometric. Conversely, a per-relation breakdown showing gains concentrated on left/right and on/under, with none on front/behind, would strongly support the paper's story.

## What I would build with this

These are my extrapolations, not the paper's claims.

1. **A spatial-honesty monitor.** The probe-versus-output gap is itself a signal. Flag answers where a mid-layer probe and the final token disagree, and route those to a slower path.
2. **Depth-aware counterfactuals.** For front/behind, rotate in a predicted depth coordinate rather than the image plane.
3. **Head-level localization.** Rank attention heads by how much their output changes under the coordinate flip, as [SteerVAD](/blog/paper-reading/ai-interpretability/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll) does for anomaly heads, and steer only those.

## References

- Yan, Zhang, Zhao, Li, Luo. "GRASP: Awakening Latent Spatial Reasoning in LVLMs via Training-free Geometric Rectification." ICML 2026, PMLR 306. [Proceedings page](https://proceedings.mlr.press/v306/yan26w.html), [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/yan26w/yan26w.pdf), [ICML poster](https://icml.cc/virtual/2026/poster/63744). This post was written from the PMLR camera-ready PDF.
- Related on this site: [The Geometry of Representational Failures in Vision Language Models](/blog/paper-reading/ai-interpretability/the-geometry-of-representational-failures-in-vision-language-models), [Mechanisms of Object Localization in Vision-Language Models](/blog/paper-reading/computer-vision/mechanisms-of-object-localization-in-vision-language-models), [Same Attention, Different Truths: logit lens over visual attention](/blog/paper-reading/computer-vision/same-attention-different-truths-put-logit-lens-over-visual-attention-to-detect-and), [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).
