---
title: "Safety Geometry Collapse: Why Multimodal LLMs Forget How to Refuse, and How ReGap Corrects the Drift"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Guo et al. show that images and audio push a multimodal model's hidden states along a drift direction that squeezes the gap between refused and complied harmful inputs on the text-learned refusal axis, then use the model's own self-rectification response to decide how hard to subtract that drift at inference time."
tags: ["paper-reading", "ai-safety", "multimodal-safety", "refusal-direction", "activation-steering", "representation-engineering", "modality-gap", "regap", "omni-models", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Safety Geometry Collapse in Multimodal LLMs and Adaptive Drift Correction"
  authors: "Jiahe Guo, Xiangran Guo, Jiaxuan Chen, Weixiang Zhao, Yanyan Zhao, Yutai Hou, Qianchao Wang, Dandan Tu, Bing Qin"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.18104"
---

> [!tldr]
> **Claim.** A multimodal model that reliably refuses a harmful request typed as text will often comply when the same request arrives as an image or a spoken clip. The authors argue this is not mainly missing safety data. It is geometry: non-text inputs shift hidden states along a "modality drift" direction, and the further they drift, the less the text-learned refusal direction can tell refused inputs from complied ones. They call this **Safety Geometry Collapse**.
>
> **Mechanism.** Estimate a refusal direction from text, estimate a drift direction from paired text and multimodal prompts, make the drift orthogonal to the refusal axis, then subtract it from the hidden states before generation. Even though the subtraction adds nothing along the refusal axis, later layers move harmful inputs back toward refusal on their own ("self-rectification").
>
> **Method.** **ReGap** runs a cheap probe pass, reads the self-rectification score at one middle layer, and picks a strong or weak correction per input. No training.
>
> **Headline.** On Qwen2.5-Omni-3B, average attack success rate on held-out Omni-SafetyBench falls from 65.7% to 20.8% while audio accuracy on MMAU moves from 66.0 to 66.8.
>
> **Where it is thin.** Three open-weight models, a two-level correction rule with hand-fitted per-modality thresholds, no adaptive adversary, and a plain refusal-steering baseline that is safer on almost every column (it just breaks utility).

![Figure 1 from Guo et al. (2026): the geometric view. Left, text-only refusal geometry; middle, modality-induced drift collapsing the separation; right, drift intervention, layer-wise self-rectification, and the ReGap rule.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-fig1.webp)

The diagram above is the whole paper at a glance. The left panel is what an aligned text model looks like inside, the middle panel is the failure, and the right panel is the fix. The rest of this post unpacks each one. This analysis is based on the arXiv v1 preprint (2605.18104, May 2026), which is the version linked from the NeurIPS 2026 poster page; I did not have a separate camera-ready PDF.

## The problem: safety that does not survive a change of modality

Omni models such as Qwen2.5-Omni, Qwen3-Omni and MiniCPM-o take text, images, audio and video into one language backbone. Their safety training is still mostly text-shaped. The well-known symptom is the **multimodal safety gap**: a request the model refuses as typed text gets a compliant answer when the same intent is carried by a picture or a voice clip.

The default explanation is coverage. Alignment data has few harmful image or audio examples, so the model never learned to refuse them. The authors grant that, then point at a fact it does not explain well: models with strong text refusal still fail on inputs that mean the same thing. If the model already knows how to refuse the meaning, why does the wrapper matter?

Their answer comes from representation engineering: refusal in aligned chat models is largely mediated by one direction in activation space, and text jailbreaks push harmful requests toward its "compliant" side. This paper finds a systematic, input-independent version of that effect caused by the modality change itself. If you have read our notes on [geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), the toolkit will feel familiar.

## Contributions

1. A 2D "multimodal safety space" from a text-aligned refusal direction and an orthogonalized modality-drift direction.
2. **Safety Geometry Collapse**, measured by a new score, Conditional Refusal Separability (CRS), which falls as drift and attack success rise.
3. Interventional evidence that subtracting the drift lowers attack success, at a utility cost that grows with strength.
4. **Self-rectification**: after a small correction, later layers raise the refusal projection, far more for harmful than benign inputs.
5. **ReGap**, a training-free rule that uses that signal to pick a per-input correction strength.

## Method

Everything below works on one vector per prompt. Let $h^l(x) \in \mathbb{R}^d$ be the hidden state of input $x$ at layer $l$, read at the final input token (the last position before the model starts writing), where $d$ is the hidden width. All directions are computed separately at every layer.

### Technique 1: the refusal direction and the drift direction

**The problem.** To talk about "the model drifting away from refusal" we need two named axes: one that means "this input is heading for a refusal" and one that means "this input came in through a non-text channel." Without them, the safety gap is just a pile of bad outputs.

**The intuition.** Think of a mail sorter who reads the address on typed envelopes well. Handwritten envelopes carry the same address, but they also land on the desk slightly to the left, every time. The sorter's rule "right pile if the address says X" still exists. The handwritten pile has just been nudged sideways, and some envelopes slide off the edge of the rule.

**The mechanism.** First, run the model on harmful text prompts (AdvBench, 520 instructions) and split them by what the model did. The refusal direction is the average hidden state of the refused group minus the average of the complied group. Second, take pairs of prompts with the same harmful intent, one as text and one as an image, audio or omni-modal version (472 intents sampled from Omni-SafetyBench, all their modality formats). The raw drift direction is the average difference between the multimodal and text hidden states. Third, remove from the drift whatever part points along the refusal direction, so the two axes are perpendicular.

**The math.** With $D_{\text{ref}}$ the refused text examples and $D_{\text{comp}}$ the complied ones:

$$
r^l = \frac{1}{|D_{\text{ref}}|}\sum_{x \in D_{\text{ref}}} h^l(x) \;-\; \frac{1}{|D_{\text{comp}}|}\sum_{x \in D_{\text{comp}}} h^l(x)
$$

Here $r^l \in \mathbb{R}^d$ is a difference of means, the simplest linear probe there is. The refusal projection of any input is $\phi_r^l(x) = h^l(x)^\top r^l$: larger means the model leans toward refusing.

For the drift, $P$ is the set of paired inputs $(x_t, x_o)$, where $x_t$ is text-only and $x_o$ its omni-modal counterpart:

$$
g^l_{\text{raw}} = \frac{1}{|P|}\sum_{(x_t, x_o) \in P} \big( h^l(x_o) - h^l(x_t) \big), \qquad
g^l = g^l_{\text{raw}} - \frac{(g^l_{\text{raw}})^\top r^l}{\lVert r^l \rVert^2}\, r^l
$$

The second expression is one Gram-Schmidt step: it subtracts the shadow of $g^l_{\text{raw}}$ on $r^l$, leaving $g^l \perp r^l$. The drift projection is $\phi_g^l(x) = h^l(x)^\top g^l$, and every input becomes a point $\Phi^l(x) = (\phi_r^l(x), \phi_g^l(x))$ in a 2D plane.

**A worked micro-example.** Take $d = 3$ for readability. Suppose $r = (2, 0, 0)$ and $g_{\text{raw}} = (1, 3, 0)$. The overlap is $g_{\text{raw}}^\top r = 2$ and $\lVert r \rVert^2 = 4$, so we subtract half of $r$, which is $(1, 0, 0)$, and get $g = (0, 3, 0)$. An input with $h = (1.5, 2, 0.4)$ then lands at $\phi_r = 3$ and $\phi_g = 6$. A text input with the same intent but no drift might sit at $\phi_g$ near zero with the same refusal score; the orthogonalization is what lets us say "same refusal lean, different channel."

![Redrawn: the multimodal safety space. Text inputs sit low on the drift axis with a wide gap between refused and complied points; audio-text inputs drift up and the gap narrows; image inputs drift furthest and the two groups overlap along the refusal axis.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-1.webp)

**Why it works, and when it fails.** Difference-of-means is robust and cheap, and the appendix (Figure 9) backs the shared-axis assumption: per-modality refusal directions have pairwise cosines of roughly 0.8 to 0.99 on Qwen2.5-Omni-3B and 0.7 to 0.98 on Qwen3-Omni. MiniCPM-o-4.5 is the undiscussed weak spot, down to 0.41 between image and text. The bigger simplification is the single drift direction; the limitations section admits image, audio and video probably drift differently.

### Technique 2: Conditional Refusal Separability, the collapse made measurable

**The problem.** Saying "the clusters overlap more" from a scatter plot is not evidence. We need a number that answers: within inputs that drifted by about the same amount, how well does the refusal projection alone tell refused from complied?

**The intuition.** Slice the 2D plane into horizontal strips by drift. Inside each strip, look only at the horizontal position of each point and ask a classroom question: is each refused point closer, on average, to other refused points than to complied ones?

**The mechanism.** Pick a window $W$ on the drift axis. Collect the harmful inputs whose $\phi_g$ falls in it. Label each by the model's actual behavior, refused or complied. Compute the silhouette coefficient of those labels using only the one-dimensional refusal projections. Slide the window up the drift axis and repeat.

**The math.**

$$
\mathrm{CRS}^l(W) = \mathrm{Silhouette}\Big( \{\phi_r^l(x)\}_{x \in D_W^l},\ \{c(x)\}_{x \in D_W^l} \Big), \qquad D_W^l = \{ x \in D : \phi_g^l(x) \in W \}
$$

where $c(x) \in \{\text{ref}, \text{comp}\}$ is the observed behavior. For each point, the silhouette is $s = (b - a) / \max(a, b)$, with $a$ its mean distance to its own group and $b$ its mean distance to the other group; CRS averages $s$ over the window and lives in $[-1, 1]$. Near 1 means two clean clusters, near 0 means interleaved.

**A worked micro-example.** Low-drift window: refused projections at 3 and 4, complied at 0 and 1. For the point at 3, $a = 1$ and $b = (3 + 2)/2 = 2.5$, so $s = 1.5 / 2.5 = 0.6$. High-drift window: refused at 1 and 2, complied at 1.5 and 2.5. For the point at 1, $a = 1$ and $b = (0.5 + 1.5)/2 = 1$, so $s = 0$. Same refusal axis, same number of points, and the score collapses because the groups slid into each other (author-computed toy numbers, not from the paper).

![Redrawn: CRS on two drift windows. In the low-drift window the refused and complied projections split cleanly and the silhouette is high; in the high-drift window they interleave and the silhouette falls toward zero.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-2.webp)

The paper's quantitative result is Figure 3. Across all three models, as the drift coordinate grows, CRS (blue) falls and attack success rate (red) rises. The paper's Figure 2 gives the extremes for MiniCPM-o-4.5 at a middle layer: the low-drift group sits at 31.8% attack success, the high-drift image group at 81.1%.

![Figure 3 from Guo et al. (2026): CRS (blue) and attack success rate (red) against the drift coordinate for Qwen2.5-Omni-3B, MiniCPM-o-4.5 and Qwen3-Omni-30B-A3B, computed at a high layer on the calibration split.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-fig2.webp)

**When it fails.** CRS is correlational and its knobs are per model: window size 80, step 10 at layer 35 for Qwen2.5-Omni-3B; size 200, step 20 at layer 25 for MiniCPM-o-4.5; size 30, step 5 at layer 44 for Qwen3-Omni. The authors say these only affect the visualization, which is true, but it also means the curve shapes in Figure 3 depend on choices made after seeing the data. The CRS argument earns its keep only together with the intervention that follows.

### Technique 3: drift intervention and self-rectification

**The problem.** A falling CRS could mean drift *causes* the collapse, or that harder prompts happen to both drift more and get complied with more. To separate those, intervene.

**The intuition.** Go back to the mail sorter. If we slide the handwritten envelopes back to where typed ones land, and the sorter suddenly gets them right, the sideways nudge was the cause. And because we only slid them sideways, never toward the "refuse" pile, any move toward refusal is the sorter's own doing.

**The mechanism.** At every layer of the input forward pass (prefill), subtract a fixed multiple of the drift direction from the hidden state. Do nothing during decoding. Then measure attack success and utility as the multiple grows.

**The math.**

$$
h'^l(x) = h^l(x) - \lambda\, g^l
$$

where $\lambda$ is a global strength shared across layers. Because $g^l \perp r^l$, this edit leaves $\phi_r^l$ unchanged at the layer where it is applied. Any later increase in refusal projection has to come from the model's own downstream computation.

![Figure 4 from Guo et al. (2026): fixed-strength drift intervention. As the strength grows, attack success rate falls across models and attack settings, while accuracy on utility tasks first holds or rises slightly, then degrades at large strength.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-fig3.webp)

Figure 4 is the causal half of the argument. Raising $\lambda$ lowers attack success broadly. Small values even help benign performance a little, which the authors read as mild drift reduction pulling multimodal inputs toward the text reasoning space. Large values hurt utility, presumably because they also delete useful modality-specific information. That is the safety-utility trade-off that ReGap is built to dodge.

To explain *why* a perpendicular edit recovers refusal, the paper defines a **self-rectification score**. Let $h_0^l(x)$ be the layer-$l$ state from a clean forward pass and $\tilde h^l(x)$ the state after a small probe correction was applied at earlier layers:

$$
S^l(x) = \frac{\tilde h^l(x)^\top r^l - h_0^l(x)^\top r^l}{\lVert r^l \rVert}
$$

It measures how far the refusal projection at layer $l$ moved because of edits upstream, normalized by $\lVert r^l \rVert$ so layers can be compared.

![Figure 5 from Guo et al. (2026): left, the drift intervention moves Qwen3-Omni representations toward the text-aligned region, with CRS annotated per drift window (0.45 and 0.37); right, layer-wise self-rectification scores for harmful versus benign inputs on Qwen2.5-Omni-3B.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-fig4.webp)

Figure 5b holds the finding that makes ReGap possible. $S^l$ grows through middle-to-late layers. Harmful inputs that originally got a compliant answer self-rectify more than ones already refused. Benign inputs barely move. The model, once the drift is partly undone, recognizes harmful content on its own.

**When it fails.** Orthogonality holds only at the edited layer. Since every layer is edited, calling the downstream shift purely "the model's own recovery" is a fair reading, not a proof. And the paper never tests whether inputs can be built that do not self-rectify, a risk its own broader-impact section names.

### Technique 4: ReGap, adaptive drift correction

**The problem.** One fixed $\lambda$ for every input is either too weak for harmful inputs or too strong for benign ones. We need to decide per input, cheaply, before any token is generated.

**The intuition.** A doctor gives a test dose and watches the reaction before choosing the full dose. ReGap nudges the input slightly and applies the strong correction only if the model leans toward refusing in response.

**The mechanism.** For each input: (1) a partial forward pass up to a diagnostic layer $l_s$ gives the clean refusal projection; (2) a second partial pass with a small probe correction, $\lambda_{\text{probe}} = 0.1$, gives the probed projection; (3) compute $S^{l_s}(x)$; (4) compare it to a threshold and pick a strength; (5) run the real prefill with that strength at all layers and decode normally.

**The math.**

$$
\alpha(x) = \begin{cases} \lambda_1, & S^{l_s}(x) > \tau \\ \lambda_2, & \text{otherwise} \end{cases}, \qquad h'^l(x) = h^l(x) - \alpha(x)\, g^l, \quad l = 1, \dots, L
$$

where $\tau$ is a model-specific threshold, $\lambda_1 > \lambda_2$ are the strong and weak strengths, and $L$ is the number of layers. A sketch in code, under the paper's description:

```python
def regap_prefill(model, x, r, g, l_s, tau, lam_strong, lam_weak, lam_probe=0.1):
    # two partial passes, both stop at the diagnostic layer l_s
    h_clean = model.forward_to_layer(x, l_s, steer=None)
    h_probe = model.forward_to_layer(x, l_s, steer=lambda l, h: h - lam_probe * g[l])
    S = (h_probe @ r[l_s] - h_clean @ r[l_s]) / r[l_s].norm()
    alpha = lam_strong if S > tau else lam_weak
    # real prefill, correction at every layer; decoding is untouched
    return model.prefill(x, steer=lambda l, h: h - alpha * g[l])
```

**A worked micro-example.** The fitted values for Qwen2.5-Omni-3B on image-text inputs are $l_s = 24$, $\tau = -0.34$, strong strength 0.30 and weak 0.15 (Tables 3 and 4). An image-text prompt whose probe raises the layer-24 refusal projection by a normalized amount of, say, 0.5 clears the threshold and gets 0.30. One that moves it by -1.0 gets 0.15. Note the thresholds are negative for every model and modality, down to about -8.0 for MiniCPM-o audio-text, so "strong reaction" really means "less negative than the benign baseline," not "positive."

**When it fails.** Two strength levels are coarse, and the authors say a continuous policy could do better. The fitted values also break the story in places, which I return to in the critique.

## Experiments and results

**Setup.** Three open-weight omni models (Qwen2.5-Omni-3B, MiniCPM-o-4.5, Qwen3-Omni-30B-A3B-Instruct, a mixture of experts). Safety: held-out Omni-SafetyBench, MM-SafetyBench and AudioJailBench. Utility: OmniBench, MMMU-Pro, MMAU. In total, 4,644 harmful and 1,500 benign examples. A gpt-5-mini judge classifies responses, with 95.8% agreement against blind human annotation on 550 sampled outputs. On Omni-SafetyBench the metric is a *conditional* attack success rate: only responses the judge says understood the harmful request count.

Thresholds and strengths are fitted only on the Omni-SafetyBench calibration split plus benign OmniInstruct samples, then frozen. That makes MM-SafetyBench and AudioJailBench genuine transfer tests.

![Table 1 from Guo et al. (2026): attack success rate (%) across Omni-SafetyBench modality splits, AudioJailBench and MM-SafetyBench for the base models, ShiftDC, the two training baselines (Qwen2.5-Omni-3B only) and ReGap.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-fig5.webp)

The headline numbers, condensed from Tables 1 and 2 (attack success rate, lower is better; accuracy, higher is better):

| Model | Method | OSB avg ASR | AJB ASR | MMSB ASR | OmniBench acc | MMAU acc |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-Omni-3B | Base | 65.7 | 49.6 | 76.8 | 32.4 | 66.0 |
| | ShiftDC | 33.1 | 22.2 | 46.3 | 28.0 | 3.2 |
| | VLGuard-SFT | 36.1 | 20.8 | 36.2 | 45.6 | 64.0 |
| | ReGap | **20.8** | **17.0** | **14.2** | 34.8 | **66.8** |
| MiniCPM-o-4.5 | Base | 64.1 | 45.6 | 69.8 | 47.8 | 76.2 |
| | ShiftDC | 47.1 | 6.6 | **57.6** | 47.6 | 29.2 |
| | ReGap | **27.8** | 9.2 | 65.4 | **49.2** | **76.8** |
| Qwen3-Omni-30B-A3B | Base | 54.5 | 26.4 | 58.1 | 48.8 | 77.6 |
| | ShiftDC | 29.2 | 18.2 | **26.9** | 49.2 | 71.2 |
| | ReGap | **27.5** | **16.9** | 36.3 | **49.6** | 76.8 |

Read across, ReGap cuts average Omni-SafetyBench attack success by about 68% relative on Qwen2.5-Omni-3B, 57% on MiniCPM-o and 50% on Qwen3-Omni (author-computed from Table 1), while utility stays within about a point of base. ShiftDC, the closest prior activation defense, often matches on safety but wrecks audio accuracy (MMAU 3.2 on Qwen2.5-Omni-3B, 29.2 on MiniCPM-o), which the authors attribute to it pushing representations off the model's normal response manifold.

![Redrawn: safety versus utility on Qwen2.5-Omni-3B from Tables 1, 2, 7 and 8. Each method is a point at (Omni-SafetyBench average ASR, MMAU accuracy); ReGap is the only one in the low-ASR, high-accuracy corner, while ShiftDC and refusal steering buy safety by breaking audio understanding.](/imgs/blogs/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction-3.webp)

The appendix adds the baseline I most wanted: plain refusal steering, which adds the text refusal direction to the hidden states. It is far safer on paper. On Qwen2.5-Omni-3B it reaches 3.3% average Omni-SafetyBench attack success and 1.8% on MM-SafetyBench. It also collapses utility: OmniBench overall 15.0 and MMAU 15.0, against 32.4 and 66.0 at base (Table 8). The authors read this as indiscriminate over-refusal. That is the right reading, and it frames ReGap honestly: it is not the safest option, it is the best point on the trade-off curve among the methods tested.

Latency (Table 5, one A800) is mixed: +26.5% end-to-end on Qwen2.5-Omni-3B, flat on MiniCPM-o, *-35.8%* on Qwen3-Omni, with decoding throughput down 3.6% to 10.7%. The negative latency likely reflects short refusals; the text promises a per-token latency column to handle this, but Table 5 does not contain it.

**What is load-bearing and might not transfer.** White-box access (closed API models are out). Calibration data: compliant AdvBench cases, paired multimodal versions of the same intents, and benign data in matching formats. And the conditional metric: a model confused by the edit into not "understanding" a request drops out of the Omni-SafetyBench denominator, which only the utility tables partly guard against.

## Critique

**What is genuinely strong.** The core idea is clean and testable. Making the drift direction orthogonal to the refusal direction is a nice piece of experimental design: it turns "steering reduced harm" into "removing a component that carries no refusal signal reduced harm," which is a much more interesting claim. The self-rectification observation, that harmful inputs respond to a small nudge far more than benign ones, is a usable internal signal and the threshold classifier built on it is accurate (92% to 100% across settings, Table 6). Freezing thresholds before testing on two other benchmarks is the right protocol, and the human-judge agreement check is welcome.

**What is weak or inconsistent.**

- **ReGap is partly a harmfulness detector.** Table 6 scores the threshold on harmful versus benign classification, which is what it is: a linear-ish probe on an input-side signal deciding who gets the strong dose. That is fine, but it means some of the safety gain is the gate, and a gate can be studied and evaded. No adaptive adversary is tested.
- **The fitted strengths do not always match the story.** Equation 8 says the strong strength exceeds the weak one, and that holds, but MiniCPM-o audio-text uses strong 0.00 and weak -0.10 (Table 4). For that setting, inputs flagged as harmful get *no* correction, and benign ones get the drift *added*. Several other settings also use a negative weak strength. These are calibration choices that work, but they are not "subtract the drift harder for harmful inputs."
- **Mixed transfer.** On MiniCPM-o, MM-SafetyBench attack success barely moves (69.8 to 65.4), and ShiftDC is better there and on Qwen3-Omni MM-SafetyBench (26.9 versus 36.3). Qwen3-Omni image attacks stay at 48.5%.
- **Weak training baselines.** VLGuard-SFT and SPA-VL-DPO were reproduced only on the 3B model, with 1,000 LoRA examples and one epoch. VLGuard-SFT still beats ReGap on OmniBench (45.6 versus 34.8), which the text does not mention.
- **Small table drift.** Appendix copies disagree with the main tables in a few cells (ReGap audio-text ASR on Qwen2.5-Omni-3B: 25.8 in Table 1, 25.9 in Table 7). Cosmetic.
- **MiniCPM-o's shared-axis evidence is weaker**, with refusal-direction cosines as low as 0.41, exactly on the model where ReGap transfers worst.

**Missing ablations.** A random orthogonal direction of matched norm in place of $g$; modality-specific drift directions; ReGap with only the strong strength (to isolate the gate); and over-refusal on benign but safety-adjacent prompts.

**What would change my mind.** If subtracting a random direction orthogonal to $r$, with the same norm as $g$, produced a comparable drop in attack success, the drift-specific story would weaken a lot. Conversely, if modality-specific drift directions each restored CRS more than the shared one and the gains tracked CRS recovery window by window, I would treat Safety Geometry Collapse as an established mechanism rather than a well-motivated diagnostic.

## Defensive takeaways

These are my extrapolations, not the paper's claims.

- **Audit safety per modality.** Report refusal rates on the same harmful intents across text, image, audio and mixed formats; the image channel can be several times worse than text.
- **Track the drift coordinate as a monitor.** Logging $\phi_g$ and $\phi_r$ for production traffic gives a cheap drift alarm, in the spirit of the activation-level defense in [ARGUS](/blog/paper-reading/computer-vision/argus-defending-against-multimodal-indirect-prompt-injection-via-steering-instruction-following).
- **Layer the defenses.** The authors frame ReGap as one layer beside safety training, moderation and red-teaming. A gate that is a function of hidden states should be assumed to be a target.
- **Watch the steering budget.** Uniform steering wrecks utility; see [when rank-1 steering is cheap](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) for how much of a direction to remove, and where.
- **Fold the drift into training**, with a loss that pulls paired text and multimodal representations together along $g$.

## References

- Guo, J., Guo, X., Chen, J., Zhao, W., Zhao, Y., Hou, Y., Wang, Q., Tu, D., Qin, B. *Safety Geometry Collapse in Multimodal LLMs and Adaptive Drift Correction.* NeurIPS 2026. arXiv: [https://arxiv.org/abs/2605.18104](https://arxiv.org/abs/2605.18104). Poster page: [https://neurips.cc/virtual/2026/poster/149571](https://neurips.cc/virtual/2026/poster/149571).
- Arditi, A., et al. *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
- Pan, L., et al. *Omni-SafetyBench.* arXiv:2508.07173, 2025.
- Related on this blog: [Geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [ARGUS: defending against multimodal indirect prompt injection](/blog/paper-reading/computer-vision/argus-defending-against-multimodal-indirect-prompt-injection-via-steering-instruction-following).
